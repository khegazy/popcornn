"""The ``Popcornn`` class, the entry point for finding a reaction path and its TS."""

from __future__ import annotations

import os

# The integrator calls the potential on batches whose size changes from call
# to call, which fragments the GPU memory of PyTorch's default allocator.
# Expandable segments avoid that, and must be set before CUDA allocates
# memory (see docs/user_guide/memory.md, section 1). A value the user set
# before importing popcornn is kept.
# TODO: move this assignment to the top of the integrator module, which also
# runs at import time. It must not move into PathIntegrator itself: an
# integrator is built per stage, after the path and the potential have
# already allocated CUDA memory, which is too late.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import contextlib
import functools
import json
import logging
import sys
import time
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from ase import Atoms

from popcornn.integrator import PathIntegrator
from popcornn.optimization import PathOptimizer, initialize_path
from popcornn.optimization.optimizer import _check_trainable
from popcornn.path import BUILTIN_PATHS, PATHS, get_path
from popcornn.potential import BUILTIN_POTENTIALS, POTENTIALS, get_potential
from popcornn.potential.calculator import _native_name
from popcornn.tools import output_to_atoms, process_images
from popcornn.tools.registry import _call_with_config, _lookup

if TYPE_CHECKING:
    import numpy as np

logger = logging.getLogger(__name__)


class _StageLogger:
    """Write one stage's progress table and metrics file, and time the stage.

    At INFO on the ``popcornn.popcornn`` logger it logs a header line with the
    stage's settings and the table's column names when it is built, one table
    row per iteration (``row``), a line when the convergence check ends the
    stage (``converged``), and a summary line at the end of the stage
    (``end``). When ``log_path`` is given it also writes one JSON object per
    iteration to that file (``metrics``), the JSON Lines format, flushing
    after each row so that a run that is killed still leaves a valid file.
    The caller must call ``close`` to close that file.
    """

    # The progress table's columns: (metrics key, header, width, format).
    # The header and every row are built from this list; an empty value
    # prints as "—".
    COLUMNS = (
        ("iter", "iter", 6, "d"),
        ("step_s", "step_s", 8, ".4f"),
        ("loss", "loss", 12, ".4e"),
        ("grad_norm", "grad", 12, ".4e"),
        ("ts_loss", "ts_loss", 12, ".4e"),
        ("ts_grad_norm", "ts_grad", 12, ".4e"),
        ("tsr_loss", "tsr_loss", 12, ".4e"),
        ("tsr_grad_norm", "tsr_grad", 12, ".4e"),
        ("tsr_t_i", "tsr_t_i", 8, ".4f"),
        ("tsr_t_f", "tsr_t_f", 8, ".4f"),
        ("barrier", "barrier", 8, ".4f"),
        ("ts_force_norm", "force", 8, ".4f"),
        ("ts_time", "ts_time", 8, ".2f"),
        ("n_peaks", "peaks", 8, "d"),
    )

    def __init__(
        self,
        stage_idx,
        loss_terms,
        lr,
        threshold,
        n_iter,
        n_params,
        log_path=None,
        start_threshold_after=None,
    ):
        """Log the stage's header lines and open the metrics file.

        Parameters
        ----------
        stage_idx : int
            Index of the stage within ``optimize_path``, starting from 0.
        loss_terms : list of LossTerm
            The path integral's terms, shown as ``name×scale`` in the header.
        lr : float
            The learning rate at the start of the stage.
        threshold : float or None
            The convergence threshold; None prints as "—".
        n_iter : int
            The stage's ``num_optimizer_iterations``.
        n_params : int
            The number of trainable parameters of the path.
        log_path : str or None, optional
            File for the per-iteration metrics; its folder is created. None
            writes no file.
        start_threshold_after : int or None, optional
            The iteration from which the convergence check runs, shown after
            the threshold when it is not 0 or None.
        """
        self.stage_idx = stage_idx
        self.n_iter = n_iter
        terms_str = (
            " + ".join(f"{t.name}×{t.scale.value:g}" for t in loss_terms) or "<none>"
        )
        thr = "—" if threshold is None else f"{threshold:.1e}"
        if threshold is not None and start_threshold_after:
            thr += f" from iter {start_threshold_after}"
        logger.info(
            f"── stage {stage_idx} ──  loss: {terms_str}   "
            f"lr={lr:.1e}   threshold={thr}   "
            f"n_iter={n_iter}   n_params={n_params}"
        )
        logger.info(self._line(header for _, header, _, _ in self.COLUMNS))
        self._t_start = time.perf_counter()

        self._metrics_fh = None
        if log_path is not None:
            Path(log_path).parent.mkdir(parents=True, exist_ok=True)
            self._metrics_fh = Path(log_path).open("w")  # noqa: SIM115  (held open for the run; closed by the owner)

    def _line(self, cells):
        """One table line: the cells right-aligned to their column widths."""
        widths = (width for _, _, width, _ in self.COLUMNS)
        return (
            "  "
            + "    ".join(
                f"{cell:>{width}s}" for cell, width in zip(cells, widths, strict=True)
            )
            + "  "
        )

    def row(self, fields):
        """Log one table row from an iteration's metrics dict.

        ``fields`` is the dict that ``metrics`` writes; the row shows the keys
        listed in ``COLUMNS``, and a value of None prints as "—".
        """
        logger.info(
            self._line(
                "—" if fields[key] is None else format(fields[key], fmt)
                for key, _, _, fmt in self.COLUMNS
            )
        )

    def metrics(self, fields):
        """Append ``fields`` as one JSON line to the metrics file and flush it.

        Does nothing when the logger was built without ``log_path``.
        """
        if self._metrics_fh is None:
            return
        self._metrics_fh.write(json.dumps(fields) + "\n")
        self._metrics_fh.flush()

    def wall_s(self):
        """Return the seconds of wall-clock time since the logger was built."""
        return time.perf_counter() - self._t_start

    def converged(self, it, g_2, threshold, patience):
        """Log that the convergence check ended the stage at iteration ``it``.

        ``g_2`` is that iteration's gradient norm of the path integral (the
        ``grad`` column), in the stage's ``norm``: the Euclidean norm by
        default, or the largest absolute entry with ``norm: max``, despite
        the name ``g_2``.
        """
        logger.info(
            f"converged at iter {it}  "
            f"(loss_grad_norm={g_2:.4e} < threshold={threshold:.4e} "
            f"for patience={patience})"
        )

    def end(self, it, ts_metrics):
        """Log the stage's summary line.

        The line gives the number of iterations (``it + 1``), the stage's
        wall-clock time and time per iteration, and, from ``ts_metrics``
        (the dict of ``BasePath.ts_metrics``), the barrier
        ``E_TS - E_reactant`` (eV for most atomistic potentials) and the
        Euclidean norm of the force at the TS over the coordinates of the
        free atoms (atoms fixed by ``FixAtoms`` left out, as in
        ``get_ts().get_forces()``), ``ts_force_norm`` (eV/Å; not fmax). The
        caller (``Popcornn._optimize``) runs one last ``integrate_path`` and
        ``ts_search`` just before this call when the stage's ``track_ts`` is
        on. Both values are None, and print as "—", when the path has no TS
        or ``track_ts`` is off.
        """
        wall = self.wall_s()
        # it is -1 after a stage with num_optimizer_iterations=0, where no
        # iteration ran.
        s_iter = wall / (it + 1) if it >= 0 else float("nan")
        barrier, force = ts_metrics["barrier"], ts_metrics["ts_force_norm"]
        barrier_str = "—" if barrier is None else f"{barrier:.4f}"
        force_str = "—" if force is None else f"{force:.4f}"
        line = (
            f"stage {self.stage_idx} done  iters={it + 1}  "
            f"time={wall:.1f}s  time/iter={s_iter:.4f}s  "
            f"barrier={barrier_str}  "
            f"ts_force_norm={force_str}"
        )
        logger.info(line)

    def close(self):
        """Close the metrics file, if one is open; calling it again does nothing."""
        if self._metrics_fh is not None:
            self._metrics_fh.close()
            self._metrics_fh = None


def _check_potential_params(potential_params, stage_idx):
    """Check a stage's ``potential_params`` before its potential is built.

    It must be a dict with either a ``name`` or a ``calculator`` (a key set to
    None counts as absent), and a calculator must be one popcornn can run
    natively.

    Raises
    ------
    ValueError
        If ``potential_params`` is not such a dict.
    TypeError
        If the calculator is not one popcornn can run (see
        :func:`~popcornn.potential.get_potential`).
    """
    if not isinstance(potential_params, Mapping) or (
        (potential_params.get("name") is None)
        == (potential_params.get("calculator") is None)
    ):
        raise ValueError(
            f"Stage {stage_idx}: potential_params must be a dict with either "
            "the potential's 'name', for example {'name': 'muller_brown'}, or "
            "your ASE calculator, {'calculator': calc}; got "
            f"{potential_params!r}."
        )
    if potential_params.get("calculator") is not None:
        _check_calculator(potential_params["calculator"], stage_idx)


def _check_calculator(calculator, stage_idx):
    """Raise ``TypeError``, noting the stage, if popcornn cannot run ``calculator``."""
    try:
        _native_name(calculator)
    except TypeError as error:
        error.add_note(f"In the potential_params of stage {stage_idx}.")
        raise


def _checked_init(init):
    """Decorate ``Popcornn.__init__`` so that a wrong key of ``initialization_params`` raises the ``TypeError`` of ``_call_with_config``, which names ``initialization_params`` and the valid keys."""

    @functools.wraps(init)
    def wrapper(self, *args, **kwargs):
        return _call_with_config(
            functools.partial(init, self, *args), kwargs, "initialization_params"
        )

    return wrapper


class Popcornn:
    """Find a reaction path and its transition state between a reactant and a product.

    ``Popcornn`` holds the images and the path, a neural network that maps
    the path parameter ``t`` (a number from 0 at the reactant to 1 at the
    product, not physical time) to a configuration. A run has three steps:

    1. Build it from the images and a ``path_params`` dict that picks the
       path representation (see :ref:`Paths <paths>`).
    2. Call ``optimize_path`` with one dict per stage. Each stage picks a
       potential (by name, or your own ASE calculator), the loss and the optimizer settings, and
       moves the path's parameters to lower the loss (see
       :ref:`Configuration <configuration-reference>`).
    3. Read the result: ``get_discrete_path`` returns configurations along
       the path, and ``get_ts`` the transition state (TS) that the last
       stage found, with the stage's ASE calculator attached when it had one.

    The progress table is written through Python's ``logging`` module; see
    :ref:`Logging per-iteration state <logging-per-iteration-state>`.

    Attributes
    ----------
    images : Images
        The processed images: positions as a ``[n_images, D]`` tensor, plus
        the cell, fixed atoms and other settings read from them.
    path : BasePath
        The path being optimized. After a stage with ``track_ts`` on, its
        TS fields (``path.ts_time``, ``path.ts_energy``, ``path.barrier``,
        ...) hold the last TS search; see
        :meth:`BasePath.ts_search <popcornn.path.BasePath.ts_search>`.
    converged : list of bool or None
        None before ``optimize_path`` is called; then one entry per stage,
        True if that stage met its ``threshold``.
    device : torch.device
        The device every tensor of the run is on.
    dtype : torch.dtype
        ``torch.float32`` or ``torch.float64``.
    track_loss, track_ts : bool
        The run-wide defaults given to the constructor; a stage may override
        ``track_ts``.
    num_record_points : int
        The default number of points ``get_discrete_path`` returns.
    log_path, log_file, quiet
        The output settings given to the constructor; ``log_file`` is stored
        as an absolute path.

    Examples
    --------
    A short run on the two-dimensional Müller–Brown potential, on the CPU:

    >>> from popcornn import Popcornn
    >>> reaction_path = Popcornn(
    ...     images=[[-0.558, 1.442], [0.623, 0.028]],
    ...     path_params={"name": "mlp"},
    ...     device="cpu",
    ...     quiet=True,
    ... )
    >>> converged = reaction_path.optimize_path(
    ...     {
    ...         "potential_params": {"name": "muller_brown"},
    ...         # max_batch caps the points per call of the path and potential;
    ...         # on a CPU, set it, since the automatic batch-size search can
    ...         # exhaust memory.
    ...         "integrator_params": {"loss_names": "pvre", "max_batch": 1000},
    ...         "optimizer_params": {"optimizer": {"name": "adam", "lr": 0.01}},
    ...         "num_optimizer_iterations": 20,
    ...     }
    ... )
    >>> converged  # no threshold was set, so the stage ran all 20 iterations
    [False]
    >>> points = reaction_path.get_discrete_path(num_record_points=5)
    >>> len(points), len(points[0])
    (5, 2)
    """

    @_checked_init
    def __init__(
        self,
        images: str | list | np.ndarray | torch.Tensor,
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
        """Process the images and build the path.

        With more than two images, the path is first fitted through the
        intermediate ones (see
        :func:`~popcornn.optimization.initialize_path`);
        otherwise it starts as the path representation's own initial path
        between the reactant and the product.

        Parameters
        ----------
        images : list of ase.Atoms, str, or array-like
            Required. The images: the reactant first, the product last, and
            optional intermediate configurations between them, all with the
            same atoms. One of: a list of ``ase.Atoms`` (positions in Å); the
            name of a file holding them, read from the current directory if
            the name is relative (an ``.xyz`` or ``.traj`` file, read with
            ASE; a ``.json`` file holding a list of coordinate lists; a
            ``.npy`` file holding an array of coordinates; or a ``.pt`` file
            holding a tensor of coordinates); or a nested list, NumPy array
            or tensor of coordinates of shape ``[n_images, D]``, as for the
            two-dimensional analytic potentials. Intermediate images are a
            starting guess, not fixed points of the final path: the path is
            first fitted through them at evenly spaced values of ``t``.
        unwrap_positions : bool, default True
            For periodic ``ase.Atoms`` images, shift each atom of each image
            by whole cell vectors to the periodic copy nearest to the same
            atom in the previous image (the minimum-image convention), so
            that no atom appears to jump across the cell. This is done on
            copies: the given ``Atoms`` objects are not changed. Turn it off if
            an atom really moves more than half a cell between images, and
            pass images you have unwrapped yourself. Not used for other
            images.
        path_params : dict
            Required. Settings of the path representation, passed to
            :func:`~popcornn.path.get_path`: its ``name`` (for example
            ``"mlp"`` or ``"linear"``) and that representation's own keys,
            such as ``width``. Leaving it out, or leaving out its ``name``,
            raises ``ValueError``. See :ref:`path_params` and
            :ref:`Paths <paths>`.
        track_loss : bool, default False
            Also compute the loss (the path integral itself) at every
            iteration, for the ``loss`` column of the progress table and the
            metrics file. The optimizer needs only the loss's gradient, so
            with the default
            :confval:`integrator_params.integrate_gradient` this costs one
            extra integral per iteration, with its own tolerances
            :confval:`integrator_params.loss_rtol` and
            :confval:`integrator_params.loss_atol`. The loss never affects
            the optimization or the convergence check.
        track_ts : bool, default True
            Run the TS search at every iteration and once at the end of each
            stage (see :ref:`How the TS is found <how-the-ts-is-found>`). It
            is needed for ``get_ts``, for the TS losses, and for the
            ``barrier``, ``force``, ``ts_time`` and ``peaks`` columns of the
            progress table. A stage may set its own
            :confval:`optimization_params.track_ts`, which overrides this
            value for that stage. The search itself costs one evaluation of
            the path and potential at a few points per iteration. Turning it
            on also makes every integral compute the energies, forces and
            velocities at all its points, even when the path losses do not
            need them; for a path loss that reads only energies or
            positions, this adds a force evaluation at every point.
        num_record_points : int, default 101
            The number of evenly spaced points from ``t = 0`` to ``t = 1``
            that ``get_discrete_path`` returns when called without an
            argument.
        device : str or torch.device or None, optional
            The device for the path, the potential and the integrals, for
            example ``"cpu"``, ``"cuda"`` or ``"cuda:1"``. None uses
            ``"cuda"`` when a GPU is available and ``"cpu"`` otherwise.
        dtype : {"float32", "float64"}, default "float32"
            The floating-point precision of the path and the integrals.
            Anything else raises ``ValueError``. ``"float64"`` doubles the
            memory of every tensor.
        seed : int or None, default 0
            Seed for torch's global random number generator, which sets the
            path network's starting weights and the integrator's random
            starting mesh (unless :confval:`integrator_params.initial_mesh`
            is set). None leaves the generator as it is, so runs differ. A
            run on a GPU can still differ slightly from run to run, because
            some GPU operations are not deterministic.
        log_path : str or None, optional
            Folder for the per-stage metrics files
            ``stage_<i>_metrics.jsonl``, one JSON line per iteration (see
            :ref:`Logging per-iteration state <logging-per-iteration-state>`).
            An existing file of the same name is overwritten. None writes no
            metrics files.
        log_file : str or os.PathLike or None, optional
            Text file that also receives the progress log: the progress
            table and the messages of the path fit. It is appended to, and
            its folder is created if missing. A relative name is resolved
            now, so changing the working directory later does not move it.
        quiet : bool, default False
            Do not print the progress log to the screen. With ``log_file``
            set the log then goes only to that file; without it, popcornn
            attaches nothing and the user's own ``logging`` configuration
            decides where the log goes.

        Raises
        ------
        ValueError
            If ``dtype`` is neither ``"float32"`` nor ``"float64"``, if
            ``path_params`` is not a dict with a ``name``, if fewer than two
            images are given, if ``images`` names a file of another type, if
            the images differ in their atoms, periodic boundary conditions,
            cell, constraints, tags, charge or spin, if a constraint other
            than ``FixAtoms`` is set, if intermediate images are given for a
            path without trainable parameters (the ``linear`` path), or if
            the fit through intermediate images gives a loss that is NaN or
            infinite.
        """
        if not isinstance(path_params, Mapping) or "name" not in path_params:
            raise ValueError(
                "path_params must be a dict with the path's 'name', for example "
                f"{{'name': 'mlp'}}; got {path_params!r}."
            )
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
        )  # Made absolute now, so that a later chdir cannot move it.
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
            self.path = _call_with_config(
                get_path,
                path_params,
                "path_params",
                keys_from=_lookup(PATHS, BUILTIN_PATHS, path_params["name"], "path"),
                images=self.images,
                device=self.device,
                dtype=self.dtype,
            )

            # With intermediate images, fit the path through all images at
            # evenly spaced values of t; without them the path keeps the
            # shape its representation starts with.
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

        # One convergence flag per stage, set by optimize_path.
        self.converged = None

    @contextlib.contextmanager
    def _log_outputs(self):
        """Send popcornn's log records to the screen, the log file, or both, in the block.

        Attaches a stdout handler (unless ``self.quiet``) and a file handler
        (when ``self.log_file`` is set) to the ``popcornn`` package logger,
        and turns its propagation off so that a handler on the root logger
        (fairchem attaches one when UMA is imported) cannot print each line a
        second time. If no level was set on the logger, it lowers the level
        to INFO so that the progress table shows by default; a level the user
        set is kept. All of this is undone on exit. With ``quiet=True`` and
        no ``log_file`` nothing is attached, and the user's logging
        configuration applies.
        """
        package_logger = logging.getLogger("popcornn")
        if self.quiet and self.log_file is None:
            yield
            return
        handlers = (
            [] if self.quiet else [logging.StreamHandler(sys.stdout)]
        )  # sys.stdout is looked up now, so redirect_stdout and capsys work.
        if self.log_file is not None:
            handlers.append(
                logging.FileHandler(self.log_file, encoding="utf-8")
            )  # Mode "a" (the default): every call appends to the same file.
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
            # Restore the logger before closing, so that a failing close cannot
            # leave it altered.
            for handler in handlers:
                package_logger.removeHandler(handler)
            package_logger.setLevel(level)
            package_logger.propagate = propagate
            for handler in handlers:
                handler.close()  # Closes the file; StreamHandler.close leaves stdout open.

    def optimize_path(
        self,
        *optimization_params: dict,
    ):
        """Run one or more optimization stages on the path, in order.

        Each dict is one stage. The path's parameters carry over from one
        stage to the next, while each stage builds its own potential,
        integrator and optimizer, and restarts its schedules. A common
        pattern is a cheap first stage with the ``repel`` potential and the
        ``geodesic`` loss, which removes atom clashes, followed by a
        stage on a machine-learned interatomic potential (MLIP) that finds
        the TS (see :ref:`Multi-stage optimization <multi-stage-optimization>`).
        Afterwards, ``get_discrete_path`` and ``get_ts`` return the result.

        Parameters
        ----------
        *optimization_params : dict
            One dict per stage. A stage dict holds the stage's
            ``potential_params``, ``integrator_params`` and
            ``optimizer_params`` (each a dict), and optionally
            ``num_optimizer_iterations``, ``track_ts``, ``ts_search_rtol``
            and ``ts_search_atol``; any other key raises ``TypeError``. Each
            key is documented under :ref:`optimization_params`.

        Returns
        -------
        list of bool
            One flag per stage: True if the stage's convergence check ended
            it, False if it ran all its iterations (always False for a stage
            without ``threshold``). The list is also stored as
            ``self.converged``; while the stages run, it holds the flags of
            the stages finished so far.

        Raises
        ------
        TypeError
            If a stage dict has an unknown key, or has a ``track_ts`` that is
            not a bool, or if a stage's ``calculator`` is not one popcornn can
            run (see :ref:`your-own-ase-calculator`).
        ValueError
            If the path has no trainable parameters (the ``linear`` path),
            before any stage runs; or if a stage's settings are rejected (see
            :ref:`optimization_params`), for example a stage without ``optimizer_params.optimizer``, a stage
            whose ``potential_params`` has neither or both of ``name`` and ``calculator``, or, at the stage's
            first iteration, a stage whose ``integrator_params`` has no
            ``loss_names``. A calculator popcornn cannot run raises
            before the first stage runs.
        """
        # A path with nothing to train fails here, before any potential is
        # built.
        if optimization_params:
            _check_trainable(self.path, "optimized")
        # Every stage's calculator is checked before the first stage runs, so
        # that one popcornn cannot run fails at once rather than after the
        # earlier stages. Other mistakes are reported by the stage itself, as
        # before.
        for i, params in enumerate(optimization_params):
            potential_params = (
                params.get("potential_params") if isinstance(params, Mapping) else None
            )
            if (
                isinstance(potential_params, Mapping)
                and potential_params.get("name") is None
                and potential_params.get("calculator") is not None
            ):
                _check_calculator(potential_params["calculator"], i)
        self.converged = []
        with self._log_outputs():
            if not optimization_params:
                logger.warning(
                    "optimize_path was called with no stages, so the path is not "
                    "optimized. Pass one dict per stage (with run.py, a YAML file "
                    "key named optimization_params holding a list)."
                )
            for i, params in enumerate(optimization_params):
                self.converged.append(
                    _call_with_config(
                        self._optimize, params, f"optimization_params[{i}]", stage_idx=i
                    )
                )
        return self.converged

    def get_discrete_path(self, num_record_points=None, output_ase_atoms=True):
        """Return configurations at evenly spaced points along the path.

        Only positions are returned: the path is not evaluated on a
        potential here, so returned ``ase.Atoms`` have no energies or
        forces, and their ``get_potential_energy()`` raises
        ``PropertyNotImplementedError``. ``get_ts`` returns the TS with its
        energy and forces.

        Parameters
        ----------
        num_record_points : int, optional
            The number of points, at evenly spaced values of the path
            parameter ``t`` from 0 to 1, both included. None uses the
            constructor's ``num_record_points``.
        output_ase_atoms : bool, default True
            Return ``ase.Atoms`` when the images were ``ase.Atoms``. If
            False, or if the images were coordinates, return the positions
            as nested lists instead.

        Returns
        -------
        list of ase.Atoms or list of list of float
            One ``ase.Atoms`` per point (positions in Å), or the positions as
            a list of ``num_record_points`` lists of ``D`` floats.
        """
        if num_record_points is None:
            num_record_points = self.num_record_points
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
        """Return the transition state (TS) that the last stage found.

        The TS is the highest peak of the energy along the path, strictly
        between the reactant and the product and higher than both, as found
        by the TS search at the end of the last stage of ``optimize_path``
        (see :ref:`How the TS is found <how-the-ts-is-found>`). The path is
        evaluated there again on the last stage's potential, to return the
        energy and forces with the positions.

        Parameters
        ----------
        output_ase_atoms : bool, default True
            Return an ``ase.Atoms`` when the images were ``ase.Atoms``. If
            False, or if the images were coordinates, return a dict instead.

        Returns
        -------
        ase.Atoms or dict
            An ``ase.Atoms`` whose calculator holds the energy and forces at
            the TS (eV and eV/Å for most atomistic potentials; see
            :ref:`Units <units>`), and whose velocities are ``dx/dt``, the
            derivative of the positions along the path. When the last stage took your ASE calculator (:confval:`potential_params.calculator`), that calculator itself is attached, with its energy and forces computed at the TS, so the TS can go straight to a saddle-point optimizer; otherwise the energy and forces of the last stage's potential are frozen in a ``SinglePointCalculator``. Otherwise a dict of
            nested lists: ``ts_time`` (``[1]``, the path parameter ``t`` of
            the TS), ``ts_positions``, ``ts_velocities`` and ``ts_forces``
            (each ``[1, D]``) and ``ts_energies`` (``[1, 1]``).

        Raises
        ------
        ValueError
            If there is no TS: the path has no peak between its endpoints
            that is higher than both, ``track_ts`` was off in the last
            stage (which clears the TS), or ``optimize_path`` has not run.
        """
        if self.path.ts_time is None:
            raise ValueError(
                "No transition state: the path has no peak between its endpoints "
                "that is higher than both endpoints, track_ts was off in the last "
                "stage of optimize_path, or optimize_path has not run."
            )
        time = torch.tensor([self.path.ts_time], device=self.device, dtype=self.dtype)
        atoms_out = issubclass(self.images.image_type, Atoms) and output_ase_atoms
        calculator = getattr(self.path.potential, "calculator", None)
        if atoms_out and calculator is not None:
            # The user's calculator: the TS is a copy of their first image (its
            # info, arrays and constraints as given) at the TS positions, with
            # the calculator attached. Its results are computed at the TS now,
            # since ASE's writers read calc.results without checking which
            # structure they belong to, and the calculator's last call was some
            # other point of the path.
            path_output = self.path(time, return_velocities=True)
            n_atoms = len(self.images.atomic_numbers)
            ts = self.images.template.copy()
            ts.positions = (
                path_output.positions[0].detach().cpu().numpy().reshape(n_atoms, 3)
            )
            ts.set_velocities(
                path_output.velocities[0].detach().cpu().numpy().reshape(n_atoms, 3)
            )
            ts.calc = calculator
            ts.get_potential_energy()
            ts.get_forces()
            return ts
        path_output = self.path(
            time, return_velocities=True, return_energies=True, return_forces=True
        )
        if atoms_out:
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
        ts_search_rtol: float | None = None,
        ts_search_atol: float | None = None,
        stage_idx: int = 0,
    ):
        """Run one optimization stage and return whether it converged.

        Builds the stage's potential (attached to the path), integrator and
        optimizer, then calls ``optimizer.optimization_step`` until the
        convergence check fires or ``num_optimizer_iterations`` is reached,
        logging one table row and one metrics line per iteration. With
        ``track_ts`` on it then runs one more ``integrate_path`` and
        ``ts_search``, so that the stage-end line and ``get_ts`` use the
        final path. That integral uses the stage's integrator, or, when
        ``ts_search_rtol`` or ``ts_search_atol`` is set, a copy of it with
        those tolerances. A stage with
        ``track_ts`` off instead clears the path's TS fields once the stage
        is built and before its first iteration, so that its rows, its
        stage-end line and ``get_ts`` never show the TS of an earlier stage.

        Parameters
        ----------
        potential_params : dict
            Required. The potential: its ``name`` and that potential's own
            keys, passed to :func:`~popcornn.potential.get_potential`; see
            :ref:`potential_params`. In Python, ``{"calculator": calc}`` takes your own ASE calculator of UMA, MACE or NewtonNet instead of a ``name`` (see :ref:`your-own-ase-calculator`). Leaving it out, or giving both or neither of ``name`` and ``calculator``, raises ``ValueError``; another calculator raises ``TypeError``.
        integrator_params : dict
            Required in practice. The loss and the
            numerical integration, passed to
            :class:`~popcornn.integrator.PathIntegrator` together with the
            constructor's ``track_loss``, device and dtype and the stage's
            ``track_ts``; see :ref:`integrator_params`. Without
            :confval:`integrator_params.loss_names` the stage
            raises ``ValueError`` at its first iteration.
        optimizer_params : dict
            Required. The optimizer, its learning-rate scheduler, the
            convergence check and the TS losses, passed to
            :class:`~popcornn.optimization.PathOptimizer`; see
            :ref:`optimizer_params`. Without
            :confval:`optimizer_params.optimizer` the stage raises
            ``ValueError`` before it runs.
        num_optimizer_iterations : int, default 1000
            The most iterations (optimizer steps) the stage runs. It usually
            ends earlier, when the convergence check
            (:confval:`optimizer_params.threshold`) fires.
        track_ts : bool, optional
            Whether this stage runs the TS search (at every iteration and at
            the end of the stage) and may use a TS loss. If absent, the
            constructor's :confval:`initialization_params.track_ts` applies.
            With it off, the stage clears any TS found by an earlier stage
            (once the stage is built, before its first iteration), its
            stage-end line shows ``barrier=—  ts_force_norm=—``, and
            ``get_ts`` raises ``ValueError`` if this is the last stage. Turn
            it off in a geodesic interpolation stage, whose ``repel``
            potential has no meaningful TS. A value that is not ``True`` or
            ``False`` raises ``TypeError``.
        ts_search_rtol, ts_search_atol : float, optional
            The relative and absolute tolerances of the integral that the TS
            search at the end of the stage reads its points from (see
            :confval:`integrator_params.rtol` and
            :confval:`integrator_params.atol`). Setting either one runs that
            integral on a copy of the stage's integrator, which starts from
            :confval:`integrator_params.initial_mesh` rather than from the
            stage's last mesh; its error test, like the stage's, is on the
            gradient of the loss. The TS search at each iteration reads the
            points of that iteration's gradient integral, so these settings
            do not change it. If absent, the stage integrator's ``rtol`` and
            ``atol`` apply. Used only with ``track_ts`` on.
        stage_idx : int, default 0
            Index of this stage in ``optimize_path``, used in the log lines,
            the error messages and the metrics file name.

        Returns
        -------
        bool
            True if the convergence check ended the stage; False otherwise,
            always so for a stage without ``threshold``.

        Raises
        ------
        ValueError
            If ``potential_params`` is not a dict with either a ``name`` or a ``calculator``.
        TypeError
            If the calculator is not one popcornn can run, or if the stage's
            ``track_ts`` (or, without one, the constructor's) is not a bool.
        """
        # The stage's track_ts wins; without one, the constructor's applies.
        if track_ts is None:
            track_ts = self.track_ts
        if not isinstance(track_ts, bool):
            raise TypeError(
                f"track_ts must be True or False, got {track_ts!r} "
                f"({type(track_ts).__name__}) in stage {stage_idx}."
            )

        if not track_ts and (ts_search_rtol is not None or ts_search_atol is not None):
            logger.warning(
                f"Stage {stage_idx}: ts_search_rtol and ts_search_atol are ignored, "
                "because track_ts is off in this stage. Turn track_ts on, or "
                "remove them."
            )

        # The stage's potential, attached to the path.
        _check_potential_params(potential_params, stage_idx)
        potential = _call_with_config(
            get_potential,
            potential_params,
            "potential_params",
            keys_from=(
                None
                if potential_params.get("name") is None
                else _lookup(
                    POTENTIALS,
                    BUILTIN_POTENTIALS,
                    potential_params["name"],
                    "potential",
                )
            ),
            images=self.images,
            device=self.device,
            dtype=self.dtype,
        )
        self.path.set_potential(potential)

        # The integrator of the stage's path integral.
        integrator = _call_with_config(
            PathIntegrator,
            integrator_params or {},
            PathIntegrator.KEY,
            track_loss=self.track_loss,
            track_ts=track_ts,
            device=self.device,
            dtype=self.dtype,
        )

        # The integrator of the TS search at the end of the stage: the stage's
        # own, or, with ts_search_rtol or ts_search_atol set, a copy with those
        # tolerances that shares the stage's loss and envelope objects, so
        # that their scheduled values at the end of the stage apply. The copy
        # starts from initial_mesh (not from the stage's last mesh) and from the
        # stage integrator's batch size. It is built here so that its settings
        # are checked before the stage runs.
        search_integrator = integrator
        if track_ts and (ts_search_rtol is not None or ts_search_atol is not None):
            search_integrator = PathIntegrator(
                **{
                    **(integrator_params or {}),
                    "rtol": integrator.rtol
                    if ts_search_rtol is None
                    else ts_search_rtol,
                    "atol": integrator.atol
                    if ts_search_atol is None
                    else ts_search_atol,
                },
                track_ts=True,
                device=self.device,
                dtype=self.dtype,
            )
            search_integrator.terms = integrator.terms
            search_integrator.integration_envelope = integrator.integration_envelope

        # The optimizer, its schedules, the convergence check and the TS losses.
        optimizer = _call_with_config(
            PathOptimizer,
            optimizer_params or {},
            "optimizer_params",
            path=self.path,
            integrator=integrator,
            track_ts=track_ts,
        )
        # A convergence check that starts after the stage's last iteration can
        # never end it early. Warn, since the start may come from the schedules
        # rather than from a value the user set.
        if (
            optimizer.threshold is not None
            and optimizer.start_threshold_after >= num_optimizer_iterations
        ):
            logger.warning(
                f"Stage {stage_idx}: the convergence check starts at iteration "
                f"{optimizer.start_threshold_after} (start_threshold_after, or the "
                "step at which the schedules stop changing), but the stage runs "
                f"only {num_optimizer_iterations} iterations, so threshold="
                f"{optimizer.threshold:g} can never end it early. Lower "
                "start_threshold_after, shorten the schedules, or raise "
                "num_optimizer_iterations."
            )

        # A stage with track_ts off runs no TS search, so no TS of an earlier
        # stage may survive into its rows, its stage-end line or get_ts. It is
        # cleared once the stage is built, so a stage whose settings raise
        # leaves the earlier TS in place.
        if not track_ts:
            self.path.clear_ts()

        # The stage's progress table: the header now, one row per iteration,
        # and the convergence and stage-end lines at the end. When log_path is
        # set, the same object writes one JSON line per iteration to
        # {log_path}/stage_{stage_idx}_metrics.jsonl.
        stage_log = _StageLogger(
            stage_idx=stage_idx,
            loss_terms=integrator.terms,
            lr=optimizer.optimizer.param_groups[0]["lr"],
            threshold=optimizer.threshold,
            start_threshold_after=optimizer.start_threshold_after,
            n_iter=num_optimizer_iterations,
            n_params=sum(p.numel() for p in self.path.parameters() if p.requires_grad),
            log_path=f"{self.log_path}/stage_{stage_idx}_metrics.jsonl"
            if self.log_path is not None
            else None,
        )

        # Close the metrics file even if a step raises.
        try:
            # With num_optimizer_iterations=0 the loop never runs, but the stage-end
            # line still reads optim_idx.
            optim_idx = -1

            for optim_idx in range(num_optimizer_iterations):
                # The learning rate and the scheduled values this step uses, read
                # before the step advances them.
                lr = optimizer.optimizer.param_groups[0]["lr"]
                scheduled = {
                    name: value.value
                    for name, value in optimizer.scheduled_values.items()
                }
                t_step = time.perf_counter()
                losses = optimizer.optimization_step()
                step_s = time.perf_counter() - t_step

                # One dict for the progress-table row and the metrics file. The
                # path's TS fields are those of this step's ts_search, or None
                # (no TS, or track_ts off, whose stage cleared them at its start).
                fields = {
                    "iter": optim_idx,
                    **losses.metrics(),
                    "ts_loss_skips": optimizer.ts_loss_skips,
                    "lr": lr,
                    **scheduled,
                    "step_s": step_s,
                    "wall_s": stage_log.wall_s(),
                    "converged": bool(optimizer.converged),
                    **self.path.ts_metrics(),
                }
                stage_log.row(fields)
                stage_log.metrics(fields)

                if optimizer.converged:
                    stage_log.converged(
                        optim_idx,
                        fields["grad_norm"],
                        optimizer.threshold,
                        optimizer.patience,
                    )
                    break

            # With track_ts on, integrate once more and search for the TS on the
            # final path (the last iteration's step changed it, unless the stage
            # converged), so that the stage-end line and get_ts describe it. This
            # takes no optimizer step. With track_ts off, the TS fields stay as
            # the start of the stage cleared them.
            if track_ts:
                integral_output = search_integrator.integrate_path(
                    self.path,
                    settings_from=None
                    if search_integrator is integrator
                    else integrator,
                )
                self.path.ts_search(
                    integral_output.samples,
                    max_batch=search_integrator._state.max_batch,
                )

            stage_log.end(optim_idx, self.path.ts_metrics())
        finally:
            stage_log.close()

        return bool(optimizer.converged)
