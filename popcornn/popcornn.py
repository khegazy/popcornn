from __future__ import annotations

import os

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = (
    "expandable_segments:True"  # TODO: move this to the integrator
)
import contextlib
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

import torch
from ase import Atoms

from popcornn.optimization import PathOptimizer, initialize_path
from popcornn.paths import get_path
from popcornn.potentials import get_potential
from popcornn.tools import PathIntegrator, output_to_atoms, process_images

logger = logging.getLogger(__name__)


class _StageLogger:
    """Per-stage sparse-table logger + wall-time tracker.

    Logs a header at stage start, sparse per-iter rows, a
    convergence-trigger announcement, and a stage-end summary at INFO
    on the ``popcornn.popcornn`` logger. When ``log_path`` is provided, also writes one
    JSONL row per iteration with the full scalar metric set —
    flushed each row so a killed run leaves a partial-but-valid
    file.
    """

    def __init__(
        self, stage_idx, integrand_terms, lr, threshold, n_iter, n_params, log_path=None
    ):
        self.stage_idx = stage_idx
        self.n_iter = n_iter
        terms_str = (
            " + ".join(f"{t.name}×{t.scale:g}" for t in integrand_terms) or "<none>"
        )
        thr = "—" if threshold is None else f"{threshold:.1e}"
        logger.info(
            f"── stage {stage_idx} ──  integrand: {terms_str}   "
            f"lr={lr:.1e}   threshold={thr}   "
            f"n_iter={n_iter}   n_params={n_params}"
        )
        header = (
            f"  {'iter':>6s}    {'step_s':>8s}  "
            f"  {'loss':>12s}    {'grad':>12s}  "
            f"  {'ts_loss':>12s}    {'ts_grad':>12s}  "
            f"  {'tsr_loss':>12s}    {'tsr_grad':>12s}  "
            f"  {'tsr_t_i':>8s}    {'tsr_t_f':>8s}  "
            f"  {'barrier':>8s}    {'force':>8s}  "
            f"  {'ts_time':>8s}    {'peaks':>8s}  "
        )
        logger.info(header)
        self._t_start = time.perf_counter()

        self._metrics_fh = None
        if log_path is not None:
            Path(log_path).parent.mkdir(parents=True, exist_ok=True)
            self._metrics_fh = Path(log_path).open("w")  # noqa: SIM115  (held open for the run; closed by the owner)

    def row(
        self,
        it,
        loss,
        grad_norm,
        step_s,
        ts_loss=None,
        ts_grad_norm=None,
        tsr_loss=None,
        tsr_grad_norm=None,
        tsr_t_i=None,
        tsr_t_f=None,
        barrier=None,
        ts_force=None,
        ts_time=None,
        n_peaks=None,
    ):
        loss_str = "—" if loss is None else f"{loss:12.4e}"
        ts_loss_str = "—" if ts_loss is None else f"{ts_loss:12.4e}"
        ts_grad_str = "—" if ts_grad_norm is None else f"{ts_grad_norm:12.4e}"
        tsr_loss_str = "—" if tsr_loss is None else f"{tsr_loss:12.4e}"
        tsr_grad_str = "—" if tsr_grad_norm is None else f"{tsr_grad_norm:12.4e}"
        tsr_t_i_str = "—" if tsr_t_i is None else f"{tsr_t_i:8.4f}"
        tsr_t_f_str = "—" if tsr_t_f is None else f"{tsr_t_f:8.4f}"
        barrier_str = "—" if barrier is None else f"{barrier:8.4f}"
        force_str = "—" if ts_force is None else f"{float(ts_force.norm().item()):8.4f}"
        ts_time_str = "—" if ts_time is None else f"{ts_time:8.2f}"
        peaks_str = "—" if n_peaks is None else f"{n_peaks:>8d}"
        line = (
            f"  {it:>6d}    {step_s:8.4f}  "
            f"  {loss_str:>12s}    {grad_norm:12.4e}  "
            f"  {ts_loss_str:>12s}    {ts_grad_str:>12s}  "
            f"  {tsr_loss_str:>12s}    {tsr_grad_str:>12s}  "
            f"  {tsr_t_i_str:>8s}    {tsr_t_f_str:>8s}  "
            f"  {barrier_str:>8s}    {force_str:>8s}  "
            f"  {ts_time_str:>8s}    {peaks_str:>8s}  "
        )
        logger.info(line)

    def metrics(self, **fields):
        """Append one JSONL row with scalar metrics. No-op when no
        ``log_path`` was configured."""
        if self._metrics_fh is None:
            return
        self._metrics_fh.write(json.dumps(fields) + "\n")
        self._metrics_fh.flush()

    def wall_s(self):
        return time.perf_counter() - self._t_start

    def converged(self, it, g_2, threshold, patience):
        logger.info(
            f"converged at iter {it}  "
            f"(loss_grad_norm={g_2:.4e} < threshold={threshold:.4e} "
            f"for patience={patience})"
        )

    def end(self, it, barrier, ts_force):
        """Log the stage-end summary line.

        Reports per-stage wall, per-iter wall, the post-convergence
        barrier (``E_TS - E_reactant``), and ``|F| = ‖ts_force‖`` at the
        predicted TS. The caller (``Popcornn._optimize``) runs one final
        ``integrator.integrate_path`` and ``ts_search`` right before this
        call when the stage's ``track_ts`` is on; ``barrier`` and
        ``ts_force`` are ``None`` when the path has no TS or ``track_ts``
        is off, and print as "—".
        """
        wall = self.wall_s()
        # it = -1 after a stage with num_optimizer_iterations=0 (no iteration ran).
        s_iter = wall / (it + 1) if it >= 0 else float("nan")
        barrier_str = "—" if barrier is None else f"{float(barrier):.4f}"
        force_str = "—" if ts_force is None else f"{float(ts_force.norm().item()):.4f}"
        line = (
            f"stage {self.stage_idx} done  iters={it + 1}  "
            f"time={wall:.1f}s  time/iter={s_iter:.4f}s  "
            f"barrier={barrier_str}  "
            f"ts_force_norm={force_str}"
        )
        logger.info(line)

    def close(self):
        if self._metrics_fh is not None:
            self._metrics_fh.close()
            self._metrics_fh = None


class Popcornn:
    """
    High-level driver for popcornn reaction-path optimization.

    Wraps the path representation, image processing, and
    multi-stage optimization loop. The typical lifecycle is

    1. Construct with the reactant/product/intermediate images and a
       ``path_params`` dict that picks the path representation.
    2. Call ``optimize_path`` with one or more stage-config dicts.
    3. Receive the optimized path frames and (when TS extraction is
       active) a single predicted transition-state frame.
    """

    def __init__(
        self,
        images: list[Atoms],
        unwrap_positions: bool = True,
        path_params: dict[str, Any] | None = None,
        track_loss: bool = False,
        track_ts: bool = True,
        num_record_points: int = 101,
        device: str | None = None,
        dtype: str = "float32",
        seed: int | None = 0,
        log_path: str | None = None,
        log_file: str | os.PathLike | None = None,
        quiet: bool = False,
    ):
        """
        Initialize the Popcornn class.

        Args:
            images (list[Atoms]): List of ASE Atoms objects representing the images.
            unwrap_positions (bool): Whether to unwrap the positions of the images. Default is True.
            path_params (dict[str, Any]): Parameters for the path prediction method.
            track_loss (bool): Whether to track the loss during optimization, which requires additional forward passes and may slow down optimization. Default is False.
            track_ts (bool): Whether each stage runs the transition-state (TS) search: every iteration, and once at the end of the stage. It also lets a stage use a TS loss. Each stage dict passed to ``optimize_path`` may set its own ``track_ts``, which overrides this value for that stage. It records the integrand values and adds one batched forward pass per iteration. Default is True.
            num_record_points (int): Number of points to record along the optimized path when calling get_discrete_path. Default is 101.
            device (str | None): Device to use for optimization. If None, will use 'cuda' if available, otherwise 'cpu'.
            dtype (str): Data type to use for optimization. Can be 'float32' or 'float64'.
            seed (int | None): Random seed for reproducibility. If None, no seed is set.
            log_path (str | None): Directory for the per-stage metrics files ``stage_<i>_metrics.jsonl`` (one JSON row per iteration). Default is None (no metrics files).
            log_file (str | os.PathLike | None): Text file that also receives the progress log (the per-iteration table and path-initialization messages). Appended to; its folder is created if missing. Default is None.
            quiet (bool): If True, the progress log is not printed to the screen. With ``log_file`` set it then goes only to that file; without it, popcornn leaves the output to the user's own logging configuration. Default is False.
        """
        # Set device
        if device is None:
            device = (
                torch.device("cuda")
                if torch.cuda.is_available()
                else torch.device("cpu")
            )
        if isinstance(device, str):
            device = torch.device(device)
        if device.type == "cuda":
            torch.cuda.empty_cache()
        self.device = device

        # Set dtype
        if dtype == "float32":
            self.dtype = torch.float32
        elif dtype == "float64":
            self.dtype = torch.float64
        else:
            raise ValueError(f"Invalid dtype: {dtype}. Use 'float32' or 'float64'.")

        # Set random seed
        if seed is not None:
            torch.manual_seed(seed)

        # Output settings: metrics directory, progress-log file, screen on/off
        self.log_path = log_path
        self.log_file = (
            log_file if log_file is None else Path(log_file).absolute()
        )  # fixed now, so a later chdir cannot move it
        self.quiet = quiet
        if log_file is not None:
            self.log_file.parent.mkdir(parents=True, exist_ok=True)

        with self._log_outputs():
            # Process images
            self.images = process_images(
                images,
                unwrap_positions=unwrap_positions,
                device=self.device,
                dtype=self.dtype,
            )

            # Get path prediction method
            self.path = get_path(
                images=self.images,
                **(path_params or {}),
                device=self.device,
                dtype=self.dtype,
            )

            # Fit the path to the intermediate images, otherwise a straight line
            if (
                len(self.images) > 2
            ):  # TODO: make this spline or bezier instead of fitting
                self.path = initialize_path(
                    path=self.path,
                    times=torch.linspace(
                        self.path.t_init.item(),
                        self.path.t_final.item(),
                        len(self.images),
                        device=self.device,
                        dtype=self.dtype,
                    ),
                    init_points=self.images.positions,
                )

        # Track the loss and the TS during optimization. track_ts is the value
        # used by every stage that does not set its own.
        self.track_loss = track_loss
        self.track_ts = track_ts

        # Number of points to record along the optimized path
        self.num_record_points = num_record_points

        # Per-stage convergence flags, populated by optimize_path
        self.converged = None

    @contextlib.contextmanager
    def _log_outputs(self):
        """Send popcornn's log records to the screen and/or ``self.log_file`` while the block runs.

        Attaches a stdout handler (unless ``self.quiet``) and a file handler (when
        ``self.log_file`` is set) to the ``popcornn`` package logger, and turns its
        propagation off so a handler on the root logger (fairchem attaches one when UMA is
        imported) cannot print each line a second time. Lowers the logger to INFO if no
        level was set on it, so the progress table shows by default while a level the user
        set is respected. All of this is undone on exit. With ``quiet=True`` and no
        ``log_file`` nothing is attached and standard logging configuration applies.
        """
        package_logger = logging.getLogger("popcornn")
        if self.quiet and self.log_file is None:
            yield
            return
        handlers = (
            [] if self.quiet else [logging.StreamHandler(sys.stdout)]
        )  # sys.stdout looked up now, so redirect_stdout/capsys work
        if self.log_file is not None:
            handlers.append(
                logging.FileHandler(self.log_file, encoding="utf-8")
            )  # default mode "a": every window of a run writes to one file
        level, propagate = package_logger.level, package_logger.propagate
        if level == logging.NOTSET:
            package_logger.setLevel(
                min(package_logger.getEffectiveLevel(), logging.INFO)
            )
        package_logger.propagate = False
        for handler in handlers:
            package_logger.addHandler(handler)
        try:
            yield
        finally:
            # Restore the logger before closing, so a failing close cannot leave it altered
            for handler in handlers:
                package_logger.removeHandler(handler)
            package_logger.setLevel(level)
            package_logger.propagate = propagate
            for handler in handlers:
                handler.close()  # closes the file; StreamHandler.close leaves stdout open

    def optimize_path(
        self,
        *optimization_params: list[dict],
    ):
        """
        Run a chain of optimization stages on ``self.path`` in place.

        Each entry of ``optimization_params`` is one stage. The path's
        trainable parameters persist across stages, so a typical pattern
        is a cheap ``repel`` + ``geodesic`` clash-resolution stage
        followed by an MLIP-driven stage targeting the transition state.
        After all stages finish, retrieve the path via
        ``get_discrete_path()`` and the TS via ``get_ts()``.

        Parameters
        ----------
        *optimization_params : dict
            One dict per stage. Recognized keys:

            ``potential_params``
                Forwarded to ``get_potential``.
            ``integrator_params``
                Forwarded to ``PathIntegrator``.
            ``optimizer_params``
                Forwarded to ``PathOptimizer``.
            ``num_optimizer_iterations``
                Hard cap on Adam steps for this stage.
            ``track_ts``
                Whether this stage runs the TS search (each iteration
                and at the stage end) and may use a TS loss. Overrides the
                constructor's ``track_ts`` for this stage only.

        Returns
        -------
        list[bool]
            One flag per stage: True if that stage's convergence
            trigger fired, False if it exhausted its iteration cap
            (always False for stages with ``threshold=None``). Also
            stored as ``self.converged``.
        """
        self.converged = []
        with self._log_outputs():
            for i, params in enumerate(optimization_params):
                self.converged.append(self._optimize(**params, stage_idx=i))
        return self.converged

    def get_discrete_path(self, num_record_points=None, output_ase_atoms=True):
        """
        Get a discrete path of points along the optimized path.

        ``num_record_points`` defaults to ``self.num_record_points``
        (set by the constructor).

        The points carry positions only. The path is not evaluated on a
        potential here, so the returned ``Atoms`` have no energies or
        forces and ``get_potential_energy()`` raises
        ``PropertyNotImplementedError``. ``get_ts()`` returns the
        transition state with its energy and forces.
        """
        if num_record_points is None:
            num_record_points = self.num_record_points
        # Evaluate points along the optimized path and return
        time = torch.linspace(
            self.path.t_init.item(),
            self.path.t_final.item(),
            num_record_points,
            device=self.device,
            dtype=self.dtype,
        )
        path_output = self.path(time)
        if issubclass(self.images.image_type, Atoms) and output_ase_atoms:
            return output_to_atoms(path_output, self.images)
        else:
            return path_output.positions.tolist()

    def get_ts(self, output_ase_atoms=True):
        """
        Get the predicted transition state frame.

        The TS is the one the last ``ts_search`` found, which runs at the end
        of every stage of ``optimize_path`` whose ``track_ts`` is on. Raises
        ``ValueError`` when there is none: the path has no peak between its
        endpoints that is higher than both endpoints, ``track_ts`` was off in
        the last stage (which clears the TS), or ``optimize_path`` has not run.
        """
        if self.path.ts_time is None:
            raise ValueError(
                "No transition state: the path has no peak between its endpoints "
                "that is higher than both endpoints, track_ts was off in the last "
                "stage of optimize_path, or optimize_path has not run."
            )
        time = torch.tensor([self.path.ts_time], device=self.device, dtype=self.dtype)
        path_output = self.path(
            time, return_velocities=True, return_energies=True, return_forces=True
        )
        if issubclass(self.images.image_type, Atoms) and output_ase_atoms:
            return output_to_atoms(path_output, self.images)[0]
        else:
            return {
                "ts_time": time.tolist(),
                "ts_positions": path_output.positions.tolist(),
                "ts_energies": path_output.energies.tolist(),
                "ts_velocities": path_output.velocities.tolist(),
                "ts_forces": path_output.forces.tolist(),
            }

    def _optimize(
        self,
        potential_params: dict[str, Any] | None = None,
        integrator_params: dict[str, Any] | None = None,
        optimizer_params: dict[str, Any] | None = None,
        num_optimizer_iterations: int = 1000,
        track_ts: bool | None = None,
        # output_dir: str | None = None,
        # output_ase_atoms: bool = True,
        stage_idx: int = 0,
    ):
        """
        Run a single optimization stage.

        Builds the potential, integrator, and optimizer for this stage,
        then steps Adam until either the convergence trigger fires or
        ``num_optimizer_iterations`` is reached. After the loop, with
        ``track_ts`` on, runs one diagnostic ``integrate_path`` and
        ``ts_search`` so the stage-end log line carries barrier and
        ``|F|`` at the predicted TS; with it off, clears the path's TS
        fields instead.

        Parameters
        ----------
        potential_params : dict
            Forwarded to ``get_potential``. ``name`` is required.
        integrator_params : dict
            Forwarded to ``PathIntegrator``.
        optimizer_params : dict
            Forwarded to ``PathOptimizer``. ``threshold`` controls the
            convergence trigger.
        num_optimizer_iterations : int, default=1000
            Iteration cap.
        track_ts : bool, optional
            Whether this stage runs the TS search and may use a TS loss.
            ``None`` (the key absent from the stage dict) uses the
            constructor's ``self.track_ts``.
        stage_idx : int, default=0
            Index of this stage in the parent ``optimize_path`` chain;
            used only in the progress-table header and the metrics file name.

        Returns
        -------
        bool
            True if the convergence trigger fired before the iteration
            cap; False otherwise (including ``threshold=None`` stages,
            which never trigger).

        Raises
        ------
        TypeError
            If the stage's ``track_ts`` (or, without one, the constructor's)
            is not a bool.
        """
        # The stage's track_ts wins; without one, the constructor's applies.
        if track_ts is None:
            track_ts = self.track_ts
        if not isinstance(track_ts, bool):
            raise TypeError(
                f"track_ts must be True or False, got {track_ts!r} "
                f"({type(track_ts).__name__}) in stage {stage_idx}."
            )

        # Create output directories
        # if output_dir is not None:
        #     os.makedirs(output_dir, exist_ok=True)

        # Get potential energy function
        potential = get_potential(
            images=self.images,
            **(potential_params or {}),
            device=self.device,
            dtype=self.dtype,
        )
        self.path.set_potential(potential)

        # Path optimization tools
        integrator = PathIntegrator(
            **(integrator_params or {}),
            track_loss=self.track_loss,
            track_ts=track_ts,
            device=self.device,
            dtype=self.dtype,
        )

        # Gradient descent path optimizer
        optimizer = PathOptimizer(
            path=self.path,
            **(optimizer_params or {}),
            track_ts=track_ts,
            device=self.device,
            dtype=self.dtype,
        )

        # The per-iter big JSON dump (gated on output_dir) reads the quadrature
        # nodes/values off the returned result (padaquad: .nodes / .y).
        # if output_dir is not None:
        #     integrator.full_output = True

        # Create output directories
        # if output_dir is not None:
        #     os.makedirs(output_dir, exist_ok=True)
        #     log_dir = os.path.join(output_dir, "logs")
        #     os.makedirs(log_dir, exist_ok=True)

        # Per-stage progress table: header now, sparse rows during the loop,
        # convergence/stage-end summary on exit. When log_path is set, the same
        # object writes one JSONL row per iteration to
        # {log_path}/stage_{stage_idx}_metrics.jsonl.
        stage_log = _StageLogger(
            stage_idx=stage_idx,
            integrand_terms=integrator._terms,
            lr=optimizer.optimizer.param_groups[0]["lr"],
            threshold=optimizer.threshold,
            n_iter=num_optimizer_iterations,
            n_params=sum(p.numel() for p in self.path.parameters() if p.requires_grad),
            log_path=f"{self.log_path}/stage_{stage_idx}_metrics.jsonl"
            if self.log_path is not None
            else None,
        )

        # Safe default for the degenerate num_optimizer_iterations=0 case
        # — the loop body never runs, but the stage-end line still
        # references optim_idx.
        optim_idx = -1

        # Optimize the path
        for optim_idx in range(num_optimizer_iterations):
            lr = optimizer.optimizer.param_groups[0]["lr"]
            t_step = time.perf_counter()
            losses = optimizer.optimization_step(self.path, integrator)
            step_s = time.perf_counter() - t_step

            loss_v = losses.path.item() if losses.path is not None else None
            grad_norm = losses.path_grad_norm.item()
            ts_loss = losses.ts.item() if losses.ts is not None else None
            ts_grad_norm = (
                losses.ts_grad_norm.item() if losses.ts_grad_norm is not None else None
            )
            # The TS region loss's value (when track_loss is on), gradient norm
            # and window bounds, all read from its integration result.
            tsr = losses.ts_region
            tsr_loss = (
                float(tsr.loss[0].item())
                if tsr is not None and tsr.loss is not None
                else None
            )
            tsr_grad_norm = tsr.grad_norm.item() if tsr is not None else None
            tsr_t_i = tsr.mesh_init.item() if tsr is not None else None
            tsr_t_f = tsr.mesh_final.item() if tsr is not None else None

            # Per-iter TS diagnostics (only when track_ts triggered path.ts_search,
            # which sets path.barrier alongside path.ts_force).
            barrier = None
            ts_force = None
            ts_time = None
            n_peaks = None
            if track_ts:
                b = self.path.barrier
                barrier = b.item() if b is not None else None
                ts_force = self.path.ts_force
                ts_time = self.path.ts_time
                n_peaks = self.path.n_peaks

            stage_log.row(
                optim_idx,
                loss_v,
                grad_norm,
                step_s,
                ts_loss=ts_loss,
                ts_grad_norm=ts_grad_norm,
                tsr_loss=tsr_loss,
                tsr_grad_norm=tsr_grad_norm,
                tsr_t_i=tsr_t_i,
                tsr_t_f=tsr_t_f,
                barrier=barrier,
                ts_force=ts_force,
                ts_time=ts_time,
                n_peaks=n_peaks,
            )

            stage_log.metrics(
                iter=optim_idx,
                loss=loss_v,
                grad_norm=grad_norm,
                ts_loss=ts_loss,
                ts_grad_norm=ts_grad_norm,
                ts_loss_skips=optimizer.ts_loss_skips,
                tsr_loss=tsr_loss,
                tsr_grad_norm=tsr_grad_norm,
                tsr_t_i=tsr_t_i,
                tsr_t_f=tsr_t_f,
                lr=lr,
                step_s=step_s,
                wall_s=stage_log.wall_s(),
                converged=bool(optimizer.converged),
                barrier=barrier,
                ts_force_norm=(
                    float(ts_force.norm().item()) if ts_force is not None else None
                ),
                n_peaks=n_peaks,
            )

            # Save the path
            # if output_dir is not None:
            #     t_grid = integral_output.t.flatten()
            #     path_output = self.path(t_grid, return_velocities=True, return_energies=True, return_forces=True)
            #     if self.path.ts_time is not None:
            #         ts_time = torch.tensor([self.path.ts_time], device=self.device, dtype=self.dtype)
            #         ts_output = self.path(ts_time, return_velocities=True, return_energies=True, return_forces=True)
            #         ts_record = {
            #             "ts_time": ts_time.tolist(),
            #             "ts_positions": ts_output.positions.tolist(),
            #             "ts_energies": ts_output.energies.tolist(),
            #             "ts_velocities": ts_output.velocities.tolist(),
            #             "ts_forces": ts_output.forces.tolist(),
            #         }
            #     else:
            #         ts_record = {
            #             "ts_time": None,
            #             "ts_positions": None,
            #             "ts_energies": None,
            #             "ts_velocities": None,
            #             "ts_forces": None,
            #         }

            #     record = {
            #         "time": t_grid.tolist(),
            #         "positions": path_output.positions.tolist(),
            #         "energies": path_output.energies.tolist(),
            #         "velocities": path_output.velocities.tolist(),
            #         "forces": path_output.forces.tolist(),
            #         "loss_evals": integral_output.y.tolist(),
            #         "grad_norm": integral_output.grad_norm.item(),
            #         "grad_norm_2": integral_output.grad_norm_2.item(),
            #         **ts_record,
            #     }
            #     loss = getattr(integral_output, 'loss', None)
            #     if loss is not None:
            #         record["loss"] = loss.tolist()
            #     with open(os.path.join(log_dir, f"output_{optim_idx}.json"), 'w') as file:
            #         json.dump(record, file)

            # Check for convergence
            if optimizer.converged:
                stage_log.converged(
                    optim_idx,
                    grad_norm,
                    optimizer.threshold,
                    optimizer.patience,
                )
                break

        # With track_ts on, one diagnostic integration and TS search so the
        # stage-end line carries the barrier and |F| at the TS (cheap: one
        # extra integrate call per stage, no opt step). With it off, no
        # search runs, and no TS of an earlier path may survive.
        if track_ts:
            integrator.track_loss = True
            integral_output = integrator.integrate_path(self.path)
            self.path.ts_search(integral_output.samples)
        else:
            self.path.clear_ts()

        stage_log.end(
            optim_idx,
            barrier=self.path.barrier,
            ts_force=self.path.ts_force,
        )
        stage_log.close()

        return bool(optimizer.converged)
