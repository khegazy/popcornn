from __future__ import annotations

import logging
from dataclasses import dataclass

import torch
from torch import optim

from popcornn.optimization.ts_losses import TSLossResult, TSRegionLoss, TSTimeLoss
from popcornn.tools.scheduler import build_scheduler

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class StepLosses:
    """Losses of one ``PathOptimizer.optimization_step``.

    Adam steps on the gradient of ``total``, but only ``path_grad_norm`` decides
    convergence.

    Attributes
    ----------
    path : torch.Tensor or None
        The path integral of the loss, ``∫L dt``, a detached 0-d tensor. None
        unless the integrator's ``track_loss`` is on.
    path_grad_norm : torch.Tensor
        The norm, taken with the integrator's ``norm``, of the path integral's
        gradient: the convergence signal.
    ts_time_loss : TSLossResult or None
        The TS loss ``L_TS = sum_j w_j l_j(x(t_TS))`` and the norm of its
        gradient (Hegazy et al., arXiv:2611.22272 (2026), Supplementary Note
        B.5, Eq. B47). None when no TS loss is set, when all its weights are
        0, or when the path has no TS.
    ts_region_loss : TSLossResult or None
        The TS region loss ``L_TSR``, the integral of the weighted integrands
        over the window ``[t_i, t_f]`` around the TS (Eq. B48 of the same
        paper), the norm of its gradient, and the window's bounds. None in
        the same cases as ``ts_time_loss``; its ``value`` is also None unless
        ``track_loss`` is on.
    """

    path: torch.Tensor | None
    path_grad_norm: torch.Tensor
    ts_time_loss: TSLossResult | None = None
    ts_region_loss: TSLossResult | None = None

    @property
    def total(self) -> torch.Tensor | None:
        """The sum of the losses that are on, which Adam steps on; None when
        ``path`` is None (``track_loss`` off)."""
        if self.path is None:
            return None
        # Left to right: ((path + ts_time_loss) + ts_region_loss).
        others = (
            result.value
            for result in (self.ts_time_loss, self.ts_region_loss)
            if result is not None and result.value is not None
        )
        return sum(others, self.path)

    def metrics(self) -> dict[str, float | None]:
        """The losses as Python floats, under their names in the progress
        table and the metrics file; None for a loss, or a value, that is None."""
        return {
            "loss": None if self.path is None else self.path.item(),
            "grad_norm": self.path_grad_norm.item(),
            "ts_loss": (
                None if self.ts_time_loss is None else self.ts_time_loss.value.item()
            ),
            "ts_grad_norm": (
                None
                if self.ts_time_loss is None
                else self.ts_time_loss.grad_norm.item()
            ),
            "tsr_loss": (
                None
                if self.ts_region_loss is None or self.ts_region_loss.value is None
                else self.ts_region_loss.value.item()
            ),
            "tsr_grad_norm": (
                None
                if self.ts_region_loss is None
                else self.ts_region_loss.grad_norm.item()
            ),
            "tsr_t_i": (
                None
                if self.ts_region_loss is None
                else self.ts_region_loss.bounds[0].item()
            ),
            "tsr_t_f": (
                None
                if self.ts_region_loss is None
                else self.ts_region_loss.bounds[1].item()
            ),
        }


class PathOptimizer:
    """
    Single-stage path optimizer.

    Owns the underlying ``torch.optim`` optimizer, the (optional) LR
    scheduler, the convergence-trigger state, and the optional
    transition-state (TS) losses (see ``popcornn.optimization.ts_losses``).
    It steps every scheduled value of the stage (see
    ``popcornn.tools.scheduler``) once per optimizer step. One instance per
    ``Popcornn._optimize`` stage, so every schedule restarts with each stage.
    """

    def __init__(
        self,
        path,
        integrator,
        optimizer=None,
        track_ts=False,
        lr_scheduler=None,
        threshold=None,
        patience=1,
        start_threshold_after=None,
        ts_time_loss=None,
        ts_region_loss=None,
    ):
        """
        Parameters
        ----------
        path : BasePath
            The path whose parameters this optimizer steps.
        integrator : PathIntegrator
            The stage's integrator: every step integrates the path with it,
            and the TS region loss builds its own integrator from its
            settings.
        optimizer : dict
            ``{"name": <torch.optim class>, ...kwargs}``. Required.
        track_ts : bool, default=False
            Run ``path.ts_search`` every step on the integrator's samples
            (the integrator must be built with ``track_ts=True`` too).
            Required by the TS losses.
        lr_scheduler : dict, optional
            ``{"name": <scheduler class>, ...kwargs}``: settings of
            ``popcornn.tools.scheduler.build_scheduler``, for example
            ``{"name": "cosineannealinglr", "T_max": 1000}``.
        threshold : float, optional
            Convergence trigger on the path integral's gradient norm
            (``grad_norm``, with the integrator's ``norm``): the stage stops
            once the norm is below ``threshold`` for ``patience`` consecutive
            iterations, counted from iteration ``start_threshold_after``. The
            TS losses are optimized but never enter this check. ``None``
            disables it.
        patience : int, default=1
            Number of consecutive iterations the trigger must hold.
        start_threshold_after : int, optional
            The iteration (counting from 0) from which the ``threshold`` check
            runs; earlier iterations never count toward convergence. ``None``
            (default) starts it once every scheduled loss weight and
            integration-envelope parameter has stopped changing: the latest
            ``finish_step`` of ``scheduled_values`` (0 without schedules),
            since until then the loss the stage minimizes is still changing
            (the TS losses' weights count too: they are not in the gradient
            the check reads, but they steer the path). A schedule with no
            finish step (for example ``cosineannealinglr``, which is periodic)
            needs it given. The learning-rate scheduler does not count: it
            changes the step size, not the loss. Not used when ``threshold``
            is None.
        ts_time_loss : dict, optional
            The TS loss: the arguments of ``TSTimeLoss``, for example
            ``{"names": ["F_mag"], "scales": [1.0]}``, with optional
            ``schedulers`` of the scales. ``None`` (default) sets no TS loss.
        ts_region_loss : dict, optional
            The TS region loss: the arguments of ``TSRegionLoss``, for example
            ``{"names": ["E"], "window": {"name": "fixed", "half_width":
            0.02}}``. ``None`` (default) sets no region loss.

        Raises
        ------
        TypeError
            If ``ts_time_loss`` or ``ts_region_loss`` is not a dict, or holds
            a key that is not an argument of its class, or lacks a required
            one (``names``; ``window`` for the region loss).
        ValueError
            If a TS loss is set while ``track_ts`` is False, or if its class
            rejects its settings; if ``start_threshold_after`` is not an
            integer >= 0; or if ``threshold`` is set, ``start_threshold_after``
            is None and a scheduled value has no finish step.
        """
        super().__init__()

        self.integrator = integrator
        self.track_ts = track_ts
        self.iteration = 0
        self.threshold = threshold
        self.patience = patience
        self._below_threshold_count = 0

        #####  Initialize the transition-state losses  #####
        # Each loss is built from its settings dict, plus the arguments the
        # stage supplies (the region loss builds its integrator from the
        # stage's); every one is evaluated at this stage's ts_search, so each
        # needs track_ts.
        losses = {}
        for key, loss_class, settings, arguments in (
            ("ts_time_loss", TSTimeLoss, ts_time_loss, {}),
            (
                "ts_region_loss",
                TSRegionLoss,
                ts_region_loss,
                {"integrator": integrator},
            ),
        ):
            if settings is None:
                continue
            if not isinstance(settings, dict):
                raise TypeError(
                    f"{key} must be a dict of its settings, such as "
                    f"{{'names': ['E']}}; got {settings!r}."
                )
            losses[key] = loss_class(**settings, **arguments)
        self.ts_time_loss = losses.get("ts_time_loss")
        self.ts_region_loss = losses.get("ts_region_loss")
        if losses and not track_ts:
            raise ValueError(
                f"{' and '.join(losses)} {'needs' if len(losses) == 1 else 'need'} "
                "the TS search, but track_ts is off in this stage. Turn track_ts "
                "on for the stage, or remove the TS loss."
            )
        # Steps of this stage on which the TS losses were skipped because the
        # path had no TS.
        self.ts_loss_skips = 0

        #####  Initialize schedulers  #####
        # Every scheduled value of the stage, under its name in the metrics
        # file: the scales of the path integral's terms and of each TS loss's
        # terms (the region integrator's terms are the region loss's), and the
        # integration envelope's parameters. Constant ones step as no-ops.
        prefixes = {"ts_time_loss": "ts_scale", "ts_region_loss": "tsr_scale"}
        self.scheduled_values = {
            f"{prefix}_{term.name}": term.scale
            for prefix, terms in (
                ("path_scale", integrator.terms),
                *((prefixes[key], loss.terms) for key, loss in losses.items()),
            )
            for term in terms
        }
        if integrator.integration_envelope is not None:
            self.scheduled_values.update(
                (f"integration_envelope_{name}", value)
                for name, value in integrator.integration_envelope.settings.items()
            )

        #####  When the convergence check starts  #####
        if start_threshold_after is not None and (
            isinstance(start_threshold_after, bool)
            or not isinstance(start_threshold_after, int)
            or start_threshold_after < 0
        ):
            raise ValueError(
                "start_threshold_after must be an integer >= 0; got "
                f"{start_threshold_after!r}."
            )
        if threshold is not None and start_threshold_after is None:
            unsettled = sorted(
                name
                for name, value in self.scheduled_values.items()
                if value.finish_step is None
            )
            if unsettled:
                raise ValueError(
                    f"The schedules of {unsettled} have no step after which they "
                    "stop changing (or popcornn cannot tell it), so the iteration "
                    "from which to check the threshold is unknown: set "
                    "optimizer_params.start_threshold_after."
                )
            start_threshold_after = max(
                (value.finish_step for value in self.scheduled_values.values()),
                default=0,
            )
        self.start_threshold_after = start_threshold_after

        #####  Initialize optimizer  #####
        self.path = path
        if optimizer is not None:
            self.set_optimizer(**optimizer)
        else:
            raise ValueError(
                "Must specify optimizer parameters (dict) with key 'optimizer'"
            )

        #####  Initialize learning rate scheduler  #####
        self.lr_scheduler = (
            None
            if lr_scheduler is None
            else build_scheduler(self.optimizer, lr_scheduler)
        )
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

    def optimization_step(self, path, t_init=0.0, t_final=1.0, update_path=True):
        """
        Run one optimizer step.

        Steps:

        1. Zero the gradients, then hand the path to the stage integrator's
           ``integrate_path``, which writes ``∫∂L/∂θ dt`` into
           ``param.grad``.
        2. With ``track_ts``, run ``path.ts_search`` on the integrator's
           samples.
        3. With a TS loss or a TS region loss in use: if the path has no TS,
           skip both, count one skip in ``ts_loss_skips``, and warn on the
           first skip of the stage. Otherwise the TS loss, then the TS region
           loss, adds its gradient into ``param.grad`` (see
           ``popcornn.optimization.ts_losses``).
        4. Update the convergence trigger from the path integral's gradient
           norm alone, from iteration ``start_threshold_after`` on.
        5. Step the optimizer (unless converged or ``update_path`` is False),
           then the LR scheduler and every scheduled value, so step ``k``
           uses each schedule's value at ``k``, starting from ``k = 0``.

        Returns
        -------
        StepLosses
            Every loss of the step and the norm of its gradient. The full
            path integration result stays in ``self.integrator.integral_output``.

        Raises
        ------
        ValueError
            If a TS loss is in use but the integrator returned no samples (it
            was built with ``track_ts=False``), so this step ran no TS search;
            or if a TS loss raises.
        """
        self.optimizer.zero_grad()

        # 1. The path integral. integrate_path scatters dL/dθ into
        # path.parameters().grad directly; no .backward() call here.
        integral_output = self.integrator.integrate_path(
            path,
            t_init=t_init,
            t_final=t_final,
        )
        samples = integral_output.samples

        # 2. The TS search. It reads the per-quadrature-point (t, E, dE/dt)
        # cache the integrator collected during the gradient pass, brackets
        # the peaks of E between the endpoints, linearly interpolates t at
        # each, and does one batched fresh path.forward to keep the highest
        # peak that is above both endpoints (or no TS).
        if self.track_ts and samples is not None:
            path.ts_search(samples)

        # 3. The TS losses (Eqs. B47 and B48 of arXiv:2611.22272). Both read
        # the TS of the search above, which is held fixed (no gradient flows
        # through ts_search); so both need this step's search, and on a step
        # whose path has no TS both are skipped, as one skip.
        use_ts_time_loss = self.ts_time_loss is not None and self.ts_time_loss.is_used
        use_ts_region_loss = (
            self.ts_region_loss is not None and self.ts_region_loss.is_used
        )
        ts_time_loss_result = ts_region_loss_result = None
        if use_ts_time_loss or use_ts_region_loss:
            if samples is None:
                raise ValueError(
                    "The TS losses need this step's ts_search, but the integrator "
                    "returned no samples: build it with track_ts=True."
                )
            if path.ts_time is None:
                self.ts_loss_skips += 1
                if self.ts_loss_skips == 1:
                    logger.warning(
                        f"Iteration {self.iteration}: the path has no transition "
                        "state, so the TS losses are skipped on this step. Later "
                        "skips in this stage are counted in the metrics field "
                        "ts_loss_skips, not logged."
                    )
            else:
                if use_ts_time_loss:
                    ts_time_loss_result = self.ts_time_loss.add_gradient(
                        path, self.integrator, samples
                    )
                if use_ts_region_loss:
                    ts_region_loss_result = self.ts_region_loss.add_gradient(
                        path, self.integrator, samples
                    )

        path_loss = integral_output.loss
        losses = StepLosses(
            path=None if path_loss is None else path_loss.reshape(()),
            path_grad_norm=integral_output.grad_norm,
            ts_time_loss=ts_time_loss_result,
            ts_region_loss=ts_region_loss_result,
        )

        # 4. Convergence: the path integral's gradient norm alone (never a TS
        # loss's) below threshold for `patience` consecutive iterations, from
        # iteration start_threshold_after on, once the schedules have settled.
        # Patience guards against single-step dips driven by
        # adaptive-quadrature error wiggling around the threshold.
        if self.threshold is not None and self.iteration >= self.start_threshold_after:
            if losses.path_grad_norm.item() < self.threshold:
                self._below_threshold_count += 1
                if self._below_threshold_count >= self.patience:
                    self.converged = True
            else:
                self._below_threshold_count = 0

        # 5. Path update step
        if not self.converged and update_path:
            self.optimizer.step()
        # Update schedulers
        if self.lr_scheduler is not None:
            self.lr_scheduler.step()
        for value in self.scheduled_values.values():
            value.step()

        self.iteration = self.iteration + 1

        return losses
