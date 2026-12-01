from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import torch
from torch import optim
from torch.optim import lr_scheduler

from popcornn.tools.integrand import build_integrand_terms, evaluate_integrand_sum
from popcornn.tools.integrator import PathIntegrator

logger = logging.getLogger(__name__)

# Window definitions of the TS region loss (``ts_region_loss_window`` of
# PathOptimizer): name -> (its one parameter, the values that parameter takes).
TS_REGION_WINDOWS = {
    "fixed": ("half_width", "a number > 0"),
    "samples": ("n_samples", "an integer >= 1"),
    "energy": ("delta_energy", "a number > 0"),
    "barrier_fraction": ("fraction", "a number in (0, 1]"),
}


def _update_term_scales(terms, scales: dict) -> None:
    """In-place: set each term's scale from `scales[term.name]` if present."""
    for name, scale in scales.items():
        for term in terms:
            if term.name == name:
                term.scale = float(scale)
                break


@dataclass(frozen=True)
class StepLosses:
    """Losses of one ``PathOptimizer.optimization_step``, as detached 0-d tensors.

    Adam steps on the gradient of ``total``, but only ``path_grad_norm`` decides
    convergence. Each ``*_grad_norm`` is the norm, taken with the integrator's
    ``norm``, of the gradient that its loss added to ``param.grad``.

    Attributes
    ----------
    path : torch.Tensor or None
        The path integral of the loss, ``∫L dt``. None unless the integrator's
        ``track_loss`` is on.
    path_grad_norm : torch.Tensor
        The norm of the path integral's gradient: the convergence signal.
    ts : torch.Tensor or None
        The TS loss ``L_TS = sum_j w_j l_j(x(t_TS))`` with its weights
        applied (Hegazy et al., arXiv:2611.22272 (2026), Supplementary Note
        B.5, Eq. B47). None when no TS loss is set, when all its weights are
        0, or when the path has no TS.
    ts_grad_norm : torch.Tensor or None
        The norm of the TS loss's gradient. None whenever ``ts`` is None.
    ts_region : torch.Tensor or None
        The TS region loss ``L_TSR``, the integral of the weighted integrands
        over the window ``[t_i, t_f]`` around the TS (Eq. B48 of the same
        paper). None unless ``track_loss`` is on, and None whenever
        ``ts_region_grad_norm`` is None.
    ts_region_grad_norm : torch.Tensor or None
        The norm of the TS region loss's gradient. None when no region loss
        is set, when all its weights are 0, or when the path has no TS.
    ts_region_bounds : tuple of torch.Tensor or None
        The window's bounds ``(t_i, t_f)``. None whenever
        ``ts_region_grad_norm`` is None.
    """

    path: torch.Tensor | None
    path_grad_norm: torch.Tensor
    ts: torch.Tensor | None = None
    ts_grad_norm: torch.Tensor | None = None
    ts_region: torch.Tensor | None = None
    ts_region_grad_norm: torch.Tensor | None = None
    ts_region_bounds: tuple[torch.Tensor, torch.Tensor] | None = None

    @property
    def total(self) -> torch.Tensor | None:
        """The sum of the losses that are on, which Adam steps on; None when
        ``path`` is None (``track_loss`` off)."""
        if self.path is None:
            return None
        # Left to right: ((path + ts) + ts_region).
        others = (loss for loss in (self.ts, self.ts_region) if loss is not None)
        return sum(others, self.path)


class PathOptimizer:
    """
    Single-stage path optimizer.

    Owns the underlying ``torch.optim`` optimizer, the (optional) LR
    scheduler, the convergence-trigger state, and the optional
    transition-state (TS) loss and TS region loss, with the integrator of
    the latter. One instance per ``Popcornn._optimize`` stage.
    """

    def __init__(
        self,
        path,
        optimizer=None,
        track_ts=False,
        lr_scheduler=None,
        # path_integrand_schedulers=None,
        threshold=None,
        patience=1,
        device="cpu",
        dtype=None,
        ts_time_loss_names=None,
        ts_time_loss_scales=None,
        ts_region_loss_names=None,
        ts_region_loss_scales=None,
        ts_region_loss_window=None,
        ts_region_loss_rtol=1e-2,
        ts_region_loss_atol=0.0,
    ):
        """
        Parameters
        ----------
        path : BasePath
            The path whose parameters this optimizer steps.
        optimizer : dict
            ``{"name": <torch.optim class>, ...kwargs}``. Required.
        track_ts : bool, default=False
            Run ``path.ts_search`` every step on the integrator's samples
            (the integrator must be built with ``track_ts=True`` too).
            Required by the TS losses.
        lr_scheduler : dict, optional
            ``{"name": <torch.optim.lr_scheduler class>, ...kwargs}``.
        path_integrand_schedulers : dict, optional
            Schedules for per-integrand-term scales.
        threshold : float, optional
            Convergence trigger on the path integral's gradient norm
            (``grad_norm``, with the integrator's ``norm``). The TS losses are
            optimized but never enter this check. ``None`` disables.
        patience : int, default=1
            Number of consecutive iterations the trigger must hold.
        device : str
        dtype : torch.dtype
        ts_time_loss_names : str or list of str, optional
            Integrands (names in ``PATH_INTEGRANDS``, for example ``"E"`` or
            ``"F_mag"``) evaluated at the TS time of each step's
            ``ts_search``; their weighted sum is the TS loss of Eq. B47 of
            Hegazy et al., arXiv:2611.22272 (2026). ``None`` (default) sets no
            TS loss.
        ts_time_loss_scales : float or list of float, optional
            Constant weights of ``ts_time_loss_names``; default all ones.
        ts_region_loss_names : str or list of str, optional
            Integrands (names in ``PATH_INTEGRANDS``) integrated over a window
            ``[t_i, t_f]`` around the TS time of each step's ``ts_search``;
            their weighted integral is the TS region loss of Eq. B48 of the
            same paper. ``None`` (default) sets no region loss.
        ts_region_loss_scales : float or list of float, optional
            Constant weights of ``ts_region_loss_names``; default all ones.
        ts_region_loss_window : dict, optional
            The window, required with ``ts_region_loss_names``:
            ``{"name": <definition>, <parameter>: <value>}`` with one of

            - ``{"name": "fixed", "half_width": h}``: ``[t_TS - h, t_TS + h]``,
              clipped to the path's endpoints;
            - ``{"name": "samples", "n_samples": k}``: from the k-th sample
              time of the step's integral below ``t_TS`` to the k-th above it
              (an endpoint when a side has fewer than k samples);
            - ``{"name": "energy", "delta_energy": dE}``: the connected stretch
              around ``t_TS`` where ``E >= E_TS - dE``, found at the samples
              and linearly interpolated (an endpoint when no sample on a side
              is below ``E_TS - dE``);
            - ``{"name": "barrier_fraction", "fraction": a}``: as ``energy``,
              with ``dE = a * (E_TS - max(E_R, E_P))`` and ``0 < a <= 1``.
        ts_region_loss_rtol, ts_region_loss_atol : float, default 1e-2 and 0.0
            Tolerances of the region integral. Every other setting of the
            region integrator comes from the main integrator (see
            ``optimization_step``). Ignored without ``ts_region_loss_names``.

        Raises
        ------
        ValueError
            If a TS loss is set while ``track_ts`` is False, if a TS loss's
            scales (or the region's window) are given without its names, if
            ``build_integrand_terms`` rejects the names or scales, if
            ``ts_region_loss_window`` is missing or not one of the forms above,
            or if a region tolerance is not a finite number >= 0.
        """
        super().__init__()

        self.track_ts = track_ts
        self.device = device
        self.dtype = dtype
        self.iteration = 0
        self.threshold = threshold
        self.patience = patience
        self._below_threshold_count = 0

        #####  Initialize the transition-state losses  #####
        # Every TS loss is evaluated at this stage's ts_search, so each needs
        # track_ts. The check runs over all of them, keyed by config key.
        ts_losses = {
            "ts_time_loss_names": ts_time_loss_names,
            "ts_region_loss_names": ts_region_loss_names,
        }
        set_keys = [key for key, names in ts_losses.items() if names is not None]
        if set_keys and not track_ts:
            raise ValueError(
                f"{' and '.join(set_keys)} {'needs' if len(set_keys) == 1 else 'need'} "
                "the TS search, but track_ts is off in this stage. Turn track_ts "
                "on for the stage, or remove the TS loss."
            )
        if ts_time_loss_names is None and ts_time_loss_scales is not None:
            raise ValueError(
                "ts_time_loss_scales was given without ts_time_loss_names."
            )
        self._ts_time_terms = (
            None
            if ts_time_loss_names is None
            else build_integrand_terms(ts_time_loss_names, ts_time_loss_scales)
        )

        if ts_region_loss_names is None and (
            ts_region_loss_scales is not None or ts_region_loss_window is not None
        ):
            raise ValueError(
                "ts_region_loss_scales or ts_region_loss_window was given without "
                "ts_region_loss_names."
            )
        self._ts_region_terms = None
        self._ts_region_window = ts_region_loss_window
        self._ts_region_rtol = ts_region_loss_rtol
        self._ts_region_atol = ts_region_loss_atol
        # Built at the first step that evaluates the region loss, from the
        # integrator that step receives (see optimization_step).
        self._ts_region_integrator = None
        if ts_region_loss_names is not None:
            self._ts_region_terms = build_integrand_terms(
                ts_region_loss_names, ts_region_loss_scales
            )
            window = ts_region_loss_window
            forms = ", ".join(
                f"{{'name': {name!r}, {parameter!r}: {values}}}"
                for name, (parameter, values) in TS_REGION_WINDOWS.items()
            )
            if (
                not isinstance(window, dict)
                or not isinstance(window.get("name"), str)
                or window["name"] not in TS_REGION_WINDOWS
                or set(window) != {"name", TS_REGION_WINDOWS[window["name"]][0]}
            ):
                raise ValueError(
                    f"ts_region_loss_window must be one of {forms}; got {window!r}."
                )
            parameter, values = TS_REGION_WINDOWS[window["name"]]
            value = window[parameter]
            if isinstance(value, bool):  # a bool is an int to Python
                valid = False
            elif parameter == "n_samples":
                valid = isinstance(value, int) and value >= 1
            else:
                valid = (
                    isinstance(value, int | float)
                    and math.isfinite(value)
                    and value > 0
                    and (parameter != "fraction" or value <= 1)
                )
            if not valid:
                raise ValueError(
                    f"The {window['name']!r} TS region window needs {parameter} "
                    f"to be {values}; got {value!r}."
                )
            # padaquad makes the same check, but only when the region
            # integrator is built, at the first step with a TS.
            for key, tol in (
                ("ts_region_loss_rtol", ts_region_loss_rtol),
                ("ts_region_loss_atol", ts_region_loss_atol),
            ):
                if isinstance(tol, bool) or not (
                    isinstance(tol, int | float) and math.isfinite(tol) and tol >= 0
                ):
                    raise ValueError(
                        f"{key} must be a finite number >= 0; got {tol!r}."
                    )

        # Steps of this stage on which the TS losses were skipped because the
        # path had no TS.
        self.ts_loss_skips = 0

        #####  Initialize schedulers  #####
        # self.integrand_schedulers = get_schedulers(path_integrand_schedulers)

        #####  Initialize optimizer  #####
        self.path = path
        if optimizer is not None:
            self.set_optimizer(**optimizer)
        else:
            raise ValueError(
                "Must specify optimizer parameters (dict) with key 'optimizer'"
            )

        #####  Initialize learning rate scheduler  #####
        if lr_scheduler is not None:
            self.set_lr_scheduler(**lr_scheduler)
        else:
            self.lr_scheduler = None
        self.converged = False

    def set_optimizer(self, name, **config):
        """
        Build and attach a ``torch.optim`` optimizer by class name.

        ``name`` matches against ``dir(torch.optim)`` case-insensitively
        — i.e. ``"adam"`` finds ``torch.optim.Adam``, ``"lbfgs"`` finds
        ``torch.optim.LBFGS``. Extra kwargs forward to the constructor.
        """
        optimizer_dict = {
            key.lower(): key for key in dir(optim) if not key.startswith("_")
        }
        name = optimizer_dict[name.lower()]
        optimizer_class = getattr(optim, name)
        self.optimizer = optimizer_class(self.path.parameters(), **config)

    def set_lr_scheduler(self, name, **config):
        """
        Attach a ``torch.optim.lr_scheduler`` by class name. Same
        case-insensitive name resolution as ``set_optimizer``.
        """
        scheduler_dict = {
            key.lower(): key for key in dir(lr_scheduler) if not key.startswith("_")
        }
        assert name.lower() in scheduler_dict, (
            f"Scheduler class does not support '{name}', either add this functionality or select from {list(scheduler_dict.keys())}"
        )
        name = scheduler_dict[name.lower()]
        scheduler_class = getattr(lr_scheduler, name)
        self.lr_scheduler = scheduler_class(self.optimizer, **config)

    def optimization_step(
        self, path, integrator, t_init=0.0, t_final=1.0, update_path=True
    ):
        """
        Run one optimizer step.

        Steps:

        1. Zero the gradients, then hand the path to
           ``integrator.integrate_path``, which writes ``∫∂L/∂θ dt`` into
           ``param.grad``.
        2. With ``track_ts``, run ``path.ts_search`` on the integrator's
           samples.
        3. With a TS loss or a TS region loss: if the path has no TS, skip
           both, count one skip in ``ts_loss_skips``, and warn on the first
           skip of the stage. Otherwise:

           - the TS loss adds its gradient at that search's TS time into
             ``param.grad`` (the TS time is held fixed);
           - the TS region loss computes its window around that TS time
             (held fixed too) and integrates its gradient over the window
             into ``param.grad``, with the region integrator.
        4. Update the convergence trigger from the path integral's gradient
           norm alone.
        5. Step the optimizer (unless converged or ``update_path`` is False)
           and the LR scheduler.

        The region integrator is built at the first step that needs it. Its
        integrands and tolerances are the ``ts_region_loss_*`` settings, its
        ``max_batch`` the batch size ``integrator`` settled on in this step's
        call, ``track_ts`` False, and ``device`` and ``dtype`` this
        optimizer's; every other setting is read from ``integrator``.

        Returns
        -------
        StepLosses
            Every loss of the step and the norm of its gradient. The full
            path integration result stays in ``integrator.integral_output``.

        Raises
        ------
        ValueError
            If a TS loss is set but the integrator returned no samples (it was
            built with ``track_ts=False``), so this step ran no TS search; if
            this optimizer's device or dtype is not the integrator's when the
            region integrator is built; or if the region window's bounds are
            not increasing.
        """
        self.optimizer.zero_grad()
        # integrand_scales = {
        #     name : schd.get_value() for name, schd in self.integrand_schedulers.items()
        # }

        integral_output = integrator.integrate_path(
            path,
            # integrand_scales=integrand_scales,
            t_init=t_init,
            t_final=t_final,
        )
        # integrate_path scatters dL/dθ into path.parameters().grad directly;
        # no .backward() call here.

        #####  Transition State  #####
        # ts_search reads the per-quadrature-point (t, E, dE/dt) cache the
        # integrator collected during the gradient pass, brackets the peaks
        # of E between the endpoints, linearly interpolates t at each, and
        # does one batched fresh path.forward to keep the highest peak that
        # is above both endpoints (or no TS).
        if self.track_ts and integral_output.samples is not None:
            path.ts_search(integral_output.samples)

        # The TS losses: the TS loss (Eq. B47 of arXiv:2611.22272) and the TS
        # region loss (Eq. B48). Each is on when it is set and some weight is
        # not 0. Both read the TS of the search above, which is held fixed (no
        # gradient flows through ts_search); so both need this step's search,
        # and on a step whose path has no TS both are skipped, as one skip.
        ts_time_on = self._ts_time_terms is not None and any(
            term.scale != 0 for term in self._ts_time_terms
        )
        ts_region_on = self._ts_region_terms is not None and any(
            term.scale != 0 for term in self._ts_region_terms
        )
        if ts_time_on or ts_region_on:
            if integral_output.samples is None:
                raise ValueError(
                    "The TS losses need this step's ts_search, but the integrator "
                    "returned no samples: build it with track_ts=True."
                )
            if path.ts_time is None:
                ts_time_on = ts_region_on = False
                self.ts_loss_skips += 1
                if self.ts_loss_skips == 1:
                    logger.warning(
                        f"Iteration {self.iteration}: the path has no transition "
                        "state, so the TS losses are skipped on this step. Later "
                        "skips in this stage are counted in the metrics field "
                        "ts_loss_skips, not logged."
                    )

        # TS loss: the weighted integrands at the TS time.
        ts_loss = None
        ts_grad_norm = None
        if ts_time_on:
            value, _ = evaluate_integrand_sum(
                self._ts_time_terms, path.ts_time.detach().reshape(1, 1), path
            )
            # The same parameters the integrator differentiates.
            params = [p for p in path.parameters() if p.requires_grad]
            grads = torch.autograd.grad(value.sum(), params)
            for p, g in zip(params, grads, strict=True):
                # Out of place: with integrate_gradient=True, p.grad is a
                # view of integral_output.grad_integral.
                p.grad = g if p.grad is None else p.grad + g
            ts_loss = value.detach().reshape(())
            ts_grad_norm = integrator.vector_norm(
                torch.cat([g.reshape(-1) for g in grads])
            )

        # TS region loss: the weighted integrands integrated over a window
        # around the TS time. The region integrator adds its gradient to
        # param.grad out of place, and reports its own gradient norm.
        region = None
        if ts_region_on:
            if self._ts_region_integrator is None:
                # Built with this optimizer's device and dtype, which must be
                # the main integrator's (the path's).
                if (str(self.device), self.dtype) != (
                    str(integrator.device),
                    integrator.dtype,
                ):
                    raise ValueError(
                        "The TS region loss needs PathOptimizer's device and "
                        f"dtype ({self.device}, {self.dtype}) to be those of the "
                        f"integrator ({integrator.device}, {integrator.dtype})."
                    )
                self._ts_region_integrator = PathIntegrator(
                    method=integrator.method,
                    integrate_gradient=integrator.integrate_gradient,
                    path_integrand_names=[term.name for term in self._ts_region_terms],
                    path_integrand_scales=[
                        term.scale for term in self._ts_region_terms
                    ],
                    rtol=self._ts_region_rtol,
                    atol=self._ts_region_atol,
                    norm=integrator.norm,
                    # The batch size the main integrator settled on in this
                    # step's call, so this one runs no memory search mid-run.
                    max_batch=integrator._state.max_batch,
                    trade_speed_for_memory=integrator.trade_speed_for_memory,
                    evaluation_buffer=integrator.evaluation_buffer,
                    result_device=integrator.result_device,
                    record_evaluations=integrator.record_evaluations,
                    runtime_checks=integrator.runtime_checks,
                    max_iter=integrator.max_iter,
                    track_loss=integrator.track_loss,
                    loss_rtol=integrator.loss_rtol,
                    loss_atol=integrator.loss_atol,
                    track_ts=False,
                    device=self.device,
                    dtype=self.dtype,
                    initial_mesh=integrator.initial_mesh,
                )
            t_i, t_f = self._ts_region_bounds(path, integral_output.samples)
            if not bool(t_i < t_f):
                raise ValueError(
                    f"The TS region window {self._ts_region_window!r} gave the "
                    f"bounds [{float(t_i)}, {float(t_f)}], which are not increasing."
                )
            region = self._ts_region_integrator.integrate_path(
                path, t_init=t_i, t_final=t_f
            )

        path_loss = integral_output.loss
        region_loss = None if region is None else region.loss
        losses = StepLosses(
            path=None if path_loss is None else path_loss.reshape(()),
            path_grad_norm=integral_output.grad_norm,
            ts=ts_loss,
            ts_grad_norm=ts_grad_norm,
            ts_region=None if region_loss is None else region_loss.reshape(()),
            ts_region_grad_norm=None if region is None else region.grad_norm,
            ts_region_bounds=None if region is None else (t_i, t_f),
        )

        # Convergence: the path integral's gradient norm alone (never a TS
        # loss's) below threshold for `patience` consecutive iterations.
        # Patience guards against single-step dips driven by
        # adaptive-quadrature error wiggling around the threshold.
        if self.threshold is not None:
            if losses.path_grad_norm.item() < self.threshold:
                self._below_threshold_count += 1
                if self._below_threshold_count >= self.patience:
                    self.converged = True
            else:
                self._below_threshold_count = 0

        #####  Update Optimization  #####
        # Path update step
        if not self.converged and update_path:
            self.optimizer.step()
        # Update schedulers
        # for name, sched in self.integrand_schedulers.items():
        #     sched.step()
        if self.lr_scheduler is not None:
            self.lr_scheduler.step()

        self.iteration = self.iteration + 1

        return losses

    def _ts_region_bounds(self, path, samples) -> tuple[torch.Tensor, torch.Tensor]:
        """Bounds ``(t_i, t_f)`` of the TS region window around ``path.ts_time``.

        Implements the definitions of ``ts_region_loss_window`` (see
        ``__init__``). It reads this step's TS fields (set by the one
        ``ts_search`` of the step) and samples, and never searches for a TS
        itself. Every definition gives ``t_init <= t_i < ts_time < t_f <=
        t_final``, with ``t_init`` and ``t_final`` the path's endpoints, which
        ``ts_search`` uses too.

        Parameters
        ----------
        path : BasePath
            The path, with a TS (``path.ts_time`` is not None).
        samples : SamplesCache
            This step's samples, sorted by time.

        Returns
        -------
        tuple of torch.Tensor
            ``t_i`` and ``t_f``, detached 0-d tensors.
        """
        window = self._ts_region_window
        ts_time = path.ts_time.detach()
        ends = (path.t_init.reshape(()), path.t_final.reshape(()))
        if window["name"] == "fixed":
            h = window["half_width"]
            return (
                torch.maximum(ts_time - h, ends[0]),
                torch.minimum(ts_time + h, ends[1]),
            )

        # The sample times on each side of the TS, ordered outward from it.
        below, above = samples.time < ts_time, samples.time > ts_time
        times = (samples.time[below].flip(0), samples.time[above])
        if window["name"] == "samples":
            k = window["n_samples"]
            return tuple(
                side[k - 1] if side.numel() >= k else end
                for side, end in zip(times, ends, strict=True)
            )

        # "energy" and "barrier_fraction": the connected stretch around the TS
        # where E >= E* = E_TS - dE, resolved at the samples.
        energy = samples.energies[:, 0]
        energies = (energy[below].flip(0), energy[above])
        ts_energy = path.ts_energy.to(energy)
        if window["name"] == "energy":
            delta = window["delta_energy"]
        else:
            # The smaller of the two barriers, from the energies ts_search
            # compared the TS with; positive since the TS is above both.
            gap = path.ts_energy - path.endpoint_energies.max()
            delta = window["fraction"] * gap.to(energy)
        threshold = ts_energy - delta
        bounds = []
        for side_times, side_energies, end in zip(times, energies, ends, strict=True):
            # Points ordered outward: the TS first, then this side's samples.
            t = torch.cat([ts_time.reshape(1), side_times])
            e = torch.cat([ts_energy, side_energies])
            low = (e < threshold).nonzero().flatten()
            if low.numel() == 0:
                bounds.append(end)
                continue
            # The first point below E* is j; point j - 1 (the TS when j = 1)
            # is at or above it. Interpolate t linearly to E* between them.
            j = int(low[0])
            fraction = (threshold - e[j - 1]) / (e[j] - e[j - 1])
            bounds.append((t[j - 1] + fraction * (t[j] - t[j - 1])).reshape(()))
        return bounds[0], bounds[1]
