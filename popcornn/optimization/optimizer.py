"""The optimizer of one stage, ``PathOptimizer``, and the losses of one step."""

from __future__ import annotations

import logging
import math
import numbers
from dataclasses import dataclass

import torch
from torch import optim

import popcornn.loss
from popcornn.optimization.scheduler import build_scheduler
from popcornn.path import PATHS
from popcornn.tools.registry import _call_with_config

logger = logging.getLogger(__name__)


def _check_trainable(path, purpose):
    """Raise ``ValueError``, naming the path, if ``path`` has no parameters to train.

    ``torch.optim`` would otherwise fail with "optimizer got an empty
    parameter list", which does not say which path or why. ``purpose`` ends
    the sentence "so it cannot be ...", for example ``"optimized"``.
    """
    if any(True for _ in path.parameters()):
        return
    names = [name for name, cls in PATHS.items() if type(path) is cls]
    label = (
        f"The '{names[0]}' path ({type(path).__name__})"
        if names
        else f"The path {type(path).__name__}"
    )
    raise ValueError(
        f"{label} has no trainable parameters, so it cannot be {purpose}. Use a "
        "path with parameters, such as path_params {'name': 'mlp'}; the 'linear' "
        "path is the fixed straight line, for evaluating that line on a potential."
    )


@dataclass(frozen=True)
class StepLosses:
    r"""The losses of one optimizer step, and the norms of their gradients.

    ``PathOptimizer.optimization_step`` returns one. The optimizer steps on
    the sum of the gradients of all the losses that are on, but only
    ``path_grad_norm`` decides convergence. All tensors are detached.

    Parameters
    ----------
    path : torch.Tensor or None
        The path integral :math:`\int_0^1 L\,dt` (the loss), a 0-d tensor in the
        units of the path losses, since ``t`` is unitless. None unless the
        integrator's ``track_loss`` is on.
    path_grad_norm : torch.Tensor
        The norm of the path integral's gradient with respect to the path's
        parameters, a 0-d tensor, taken with the integrator's ``norm``. This
        is the number the convergence check compares with ``threshold``.
    ts_time_loss : TSLossResult or None, optional
        The TS loss :math:`L_\mathrm{TS} = \sum_j w_j\, \ell_j(x(t_\mathrm{TS}))`
        and the norm of its gradient (Hegazy et al., 2026,
        `arXiv:2611.22272 <https://arxiv.org/abs/2611.22272>`__, Supplementary
        Note B.5, Eq. B47, which has a single :math:`\ell`). None when no TS loss
        is set, when all its weights are 0 at this step, or when the path
        has no TS.
    ts_region_loss : TSLossResult or None, optional
        The TS region loss :math:`L_\mathrm{TSR}`, the weighted path losses
        integrated over a window :math:`[t_i, t_f]` around the TS (Eq. B48 of the
        same paper), the norm of its gradient, and the window's bounds. None
        in the same cases as ``ts_time_loss``; its ``value`` is also None
        unless ``track_loss`` is on.
    """

    path: torch.Tensor | None
    path_grad_norm: torch.Tensor
    ts_time_loss: popcornn.loss.TSLossResult | None = None
    ts_region_loss: popcornn.loss.TSLossResult | None = None

    @property
    def total(self) -> torch.Tensor | None:
        """The sum of the losses that are on, whose gradient the optimizer steps on.

        None when ``path`` is None (``track_loss`` off). A TS region loss
        whose ``value`` is None is left out.
        """
        if self.path is None:
            return None
        # Summed left to right, ((path + ts_time_loss) + ts_region_loss), so
        # that the rounding is the same on every step.
        others = (
            result.value
            for result in (self.ts_time_loss, self.ts_region_loss)
            if result is not None and result.value is not None
        )
        return sum(others, self.path)

    def metrics(self) -> dict[str, float | None]:
        """Return the losses as Python floats, keyed by their names in the metrics file.

        The keys are ``loss``, ``grad_norm``, ``ts_loss``, ``ts_grad_norm``,
        ``tsr_loss``, ``tsr_grad_norm``, ``tsr_t_i`` and ``tsr_t_f``. A loss,
        or a value, that is None gives None.
        """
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
    """Take the optimizer steps of one stage on the path's parameters.

    It holds the ``torch.optim`` optimizer (for example Adam), the optional
    learning-rate scheduler, the convergence check and the optional
    transition-state (TS) losses (see
    :ref:`Transition-state losses <transition-state-losses>`). Each call of
    ``optimization_step`` integrates the path, adds the gradients of the TS
    losses, takes one optimizer step and advances every scheduled value of
    the stage by one step (see :ref:`Schedulers <schedulers>`). Its settings are
    the stage's ``optimizer_params`` (see
    :ref:`optimizer_params <optimizer_params>`).

    ``Popcornn`` builds a new ``PathOptimizer`` and a new ``PathIntegrator``
    for each stage, so every schedule restarts with each stage. When you
    build them yourself, build a new ``PathIntegrator`` for each
    ``PathOptimizer`` too: the schedules of the loss weights and of the
    integration envelope belong to the integrator, so an integrator reused
    in a second ``PathOptimizer`` continues them from where they stopped,
    together with its mesh and batch size.

    The TS that each step's search finds is stored on the path, not here:
    after a step with ``track_ts`` on, read ``path.ts_time``,
    ``path.barrier`` and the other attributes that
    :meth:`~popcornn.path.BasePath.ts_search` sets (None
    when the path has no TS).

    Attributes
    ----------
    path : BasePath
        The path whose parameters ``optimizer`` steps.
    integrator : PathIntegrator
        The stage's integrator; its last result is
        ``integrator.integral_output``.
    optimizer : torch.optim.Optimizer
        The ``torch.optim`` optimizer. Its current learning rate is
        ``optimizer.param_groups[0]["lr"]``.
    lr_scheduler : torch.optim.lr_scheduler.LRScheduler or None
        The learning-rate scheduler, or None for a constant learning rate.
    scheduled_values : dict of str to ScheduledValue
        Every loss weight and integration-envelope parameter of the stage,
        scheduled or constant, under its name in the metrics file:
        ``path_scale_<name>`` for each path loss, ``ts_scale_<name>``
        and ``tsr_scale_<name>`` for each path loss of the TS loss and the
        TS region loss, and ``integration_envelope_<parameter>`` (for
        example ``integration_envelope_strength``). Read the value at the
        current step as ``scheduled_values[key].value``.
    iteration : int
        The number of ``optimization_step`` calls so far; the next call is
        step ``iteration``, counting from 0.
    start_threshold_after : int or None
        The step from which the convergence check runs, after the default
        has been resolved (see the parameter of the same name). None when
        ``threshold`` is None and the parameter was not set.
    converged : bool
        Whether the convergence check has fired. Once it is True, later
        steps no longer move the path, so a loop of your own should stop.
    ts_loss_skips : int
        The steps of this stage on which the TS losses were skipped because
        the path had no TS.
    ts_time_loss : TSTimeLoss or None
        The TS loss built from ``ts_time_loss``, or None.
    ts_region_loss : TSRegionLoss or None
        The TS region loss built from ``ts_region_loss``, or None.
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
        """Build the stage's optimizer, schedules and TS losses.

        Parameters
        ----------
        path : BasePath
            The path whose parameters this optimizer steps (a
            :class:`~popcornn.path.BasePath`, for example
            ``Popcornn(...).path``), with its potential set. It must be on
            the integrator's ``device``.
        integrator : PathIntegrator
            The stage's integrator. Every step integrates the path with it,
            the TS region loss builds its own integrator from its settings,
            and its terms' scales and integration envelope are scheduled
            here.
        optimizer : dict
            Required. The optimizer: ``{"name": <torch.optim class>,
            <argument>: <value>, ...}``, for example ``{"name": "adam",
            "lr": 0.01}``. The name is matched case-insensitively against
            the classes of ``torch.optim`` (``"adam"``, ``"sgd"``,
            ``"adamw"``, ...); an unknown name raises ``ValueError``, which
            lists the names. The other keys are passed to the class, for
            example ``lr``, the learning rate, which sets the size of each
            step in the path's parameters. Leaving it out raises
            ``ValueError``.
        track_ts : bool, default False
            Run the TS search (``path.ts_search``) at every step on the
            integrator's samples. Required by the TS losses. The integrator
            must be built with ``track_ts=True`` too: otherwise, and with no
            TS loss set, the search is skipped on every step without an
            error or a warning, and ``path.ts_time`` stays None as if the
            path had no TS.
        lr_scheduler : dict, optional
            A scheduler of the learning rate (a rule that changes it once
            per step), a :ref:`scheduler dict <scheduler-dict>`, for example
            ``{"name": "cosineannealinglr", "T_max": 1000}``; see
            :ref:`Schedulers <schedulers>`. None keeps the learning rate
            constant.
        threshold : float, optional
            The convergence threshold on ``grad_norm``, the norm of the path
            integral's gradient with respect to the path's parameters (taken
            with the integrator's ``norm``; not a force). Once that norm
            is below ``threshold`` on ``patience`` consecutive steps,
            counted from step ``start_threshold_after``, ``converged``
            becomes True. Later calls of ``optimization_step`` still
            integrate and advance the schedules but no longer step the
            path, so a loop of your own should stop once ``converged`` is
            True (``Popcornn`` ends the stage). The TS losses never enter
            this check. None turns the check off, and the stage runs all
            :confval:`optimization_params.num_optimizer_iterations`. Any
            other value that is not a finite number above 0 raises
            ``ValueError``. The example configurations use 0.1: for
            ``pvre`` with ``rtol=1.0`` this corresponds to about 0.05 eV/Å
            for the Euclidean norm of the force over the coordinates of the
            free atoms at the TS, which is stricter than an fmax (the largest force on one
            atom) of 0.05 eV/Å; in a geodesic stage on ``repel`` the same
            0.1 is an empirical value, since that recipe holds for ``pvre``
            only. See :ref:`Convergence <convergence>` for where these
            numbers come from and how approximate they are.
        patience : int, default 1
            The number of consecutive steps the norm must stay below
            ``threshold``. Above 1, a stage is much less likely to stop at
            the default ``rtol`` of 1.0, whose readings are noisy; see
            :ref:`How to pick patience <how-to-pick-patience>`. A value that
            is not an integer of at least 1 raises ``ValueError``.
        start_threshold_after : int, optional
            The step (counting from 0) from which the ``threshold`` check
            runs; earlier steps never count toward convergence. None starts
            it once every scheduled loss weight and integration-envelope
            parameter has stopped changing: the latest finish step of
            ``scheduled_values`` (0 without schedules), since until then the
            loss is still changing. The TS losses' weights count too: they
            are not in the gradient the check reads, but they steer the
            path. The learning-rate scheduler does not count: it changes the
            step size, not the loss. A schedule with no finish step (for
            example ``cosineannealinglr``, which is periodic), or whose end
            popcornn cannot tell (``lambdalr``, ``multiplicativelr``, or a
            class added with :func:`~popcornn.optimization.register_scheduler`),
            needs this set when ``threshold`` is set, otherwise building the
            stage raises ``ValueError``. A start at or after
            :confval:`optimization_params.num_optimizer_iterations` logs a
            warning, since the check can then never end the stage. Not used
            when ``threshold`` is None. See :ref:`Schedulers <schedulers>`.
        ts_time_loss : dict, optional
            The TS loss: the arguments of
            :class:`~popcornn.loss.TSTimeLoss`, for
            example ``{"names": ["F_mag"], "scales": [1.0]}``: ``names``
            (required), ``scales``, ``kwargs`` and ``schedulers``. A
            missing ``names`` or a key not in this list raises
            ``TypeError``. It needs the stage's ``track_ts`` on, otherwise
            ``ValueError``. None sets no TS loss. See
            :ref:`Transition-state losses <transition-state-losses>`.
        ts_region_loss : dict, optional
            The TS region loss: the arguments of
            :class:`~popcornn.loss.TSRegionLoss`
            other than ``integrator``, for example ``{"names": ["E"],
            "window": {"name": "fixed", "half_width": 0.02}}``: ``names``
            and ``window`` (both required), ``scales``, ``kwargs``,
            ``schedulers``, ``rtol`` (default 0.01) and ``atol`` (default
            0.0). A missing ``names`` or ``window``, or a key not in this
            list, raises ``TypeError``. It needs the stage's ``track_ts``
            on, otherwise ``ValueError``. None sets no region loss. See
            :ref:`TS region loss <ts-region-loss>`.

        Raises
        ------
        TypeError
            If ``ts_time_loss`` or ``ts_region_loss`` is not a dict, holds a
            key that is not an argument of its class, or lacks a required
            one (``names``, and ``window`` for the region loss); if
            ``optimizer`` has no ``"name"`` key, or a key that the
            ``torch.optim`` class does not take; or if ``optimizer_params``
            has a key that is not a parameter above.
        ValueError
            If ``path`` has no trainable parameters (the ``linear`` path);
            if a TS loss is set while ``track_ts`` is False, or its class
            rejects its settings; if ``threshold`` is not None or a finite
            number > 0; if ``patience`` is not an integer >= 1; if
            ``start_threshold_after`` is not an integer >= 0; if
            ``threshold`` is set, ``start_threshold_after`` is None and a
            scheduled value has no finish step; if
            ``optimizer`` is None; if ``optimizer["name"]`` is not an
            optimizer of ``torch.optim``; or if a scheduler's settings are
            rejected (see
            :func:`~popcornn.optimization.build_scheduler`,
            which also raises ``TypeError``).
        """
        super().__init__()

        self.integrator = integrator
        self.track_ts = track_ts
        self.iteration = 0
        self.threshold = threshold
        self.patience = patience
        self._below_threshold_count = 0

        #####  Initialize the transition-state losses  #####
        # Each loss is built from its settings dict plus the arguments the
        # stage supplies (the region loss builds its integrator from the
        # stage's). Both are evaluated at the TS of this stage's ts_search, so
        # each needs track_ts.
        losses = {}
        for loss_class, settings, arguments in (
            (popcornn.loss.TSTimeLoss, ts_time_loss, {}),
            (popcornn.loss.TSRegionLoss, ts_region_loss, {"integrator": integrator}),
        ):
            if settings is None:
                continue
            losses[loss_class.KEY] = _call_with_config(
                loss_class, settings, f"optimizer_params.{loss_class.KEY}", **arguments
            )
        self.ts_time_loss = losses.get(popcornn.loss.TSTimeLoss.KEY)
        self.ts_region_loss = losses.get(popcornn.loss.TSRegionLoss.KEY)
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
        # Every value of the stage that a scheduler can change, under its name
        # in the metrics file: the scales of the path integral's terms and of
        # each TS loss's terms (the region integrator's terms are the region
        # loss's own objects), and the integration envelope's parameters.
        # Stepping a constant one does nothing.
        prefixes = {
            popcornn.loss.TSTimeLoss.KEY: "ts_scale",
            popcornn.loss.TSRegionLoss.KEY: "tsr_scale",
        }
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
        if threshold is not None and (
            isinstance(threshold, bool)
            or not isinstance(threshold, numbers.Real)
            or not math.isfinite(threshold)
            or threshold <= 0
        ):
            raise ValueError(
                f"threshold must be None or a finite number > 0; got {threshold!r}."
            )
        if (
            isinstance(patience, bool)
            or not isinstance(patience, numbers.Integral)
            or patience < 1
        ):
            raise ValueError(f"patience must be an integer >= 1; got {patience!r}.")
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
        if threshold is None and start_threshold_after is not None:
            logger.warning(
                "optimizer_params.start_threshold_after is set, but threshold is "
                "None, so there is no convergence check and it is ignored. Set "
                "threshold, or remove start_threshold_after."
            )
        self.start_threshold_after = start_threshold_after

        #####  Initialize optimizer  #####
        _check_trainable(path, "optimized")
        self.path = path
        if optimizer is not None:
            _call_with_config(
                self._set_optimizer, optimizer, "optimizer_params.optimizer"
            )
        else:
            raise ValueError(
                "Must specify optimizer parameters (dict) with key 'optimizer'"
            )

        #####  Initialize learning rate scheduler  #####
        self.lr_scheduler = (
            None
            if lr_scheduler is None
            else build_scheduler(
                self.optimizer, lr_scheduler, "optimizer_params.lr_scheduler"
            )
        )
        self.converged = False

    def _set_optimizer(self, name, **config):
        """Build the ``torch.optim`` optimizer of the path's parameters by class name.

        ``name`` is matched case-insensitively against the names in
        ``torch.optim``: ``"adam"`` gives ``torch.optim.Adam`` and
        ``"lbfgs"`` gives ``torch.optim.LBFGS``. The other keyword arguments
        are passed to the class. The optimizer is stored as
        ``self.optimizer``.

        Raises
        ------
        ValueError
            If ``name`` is not an optimizer class of ``torch.optim``.
        """
        optimizer_dict = {
            key.lower(): cls
            for key, cls in vars(optim).items()
            if isinstance(cls, type)
            and issubclass(cls, optim.Optimizer)
            and cls is not optim.Optimizer
        }
        if name.lower() not in optimizer_dict:
            raise ValueError(
                f"Unknown optimizer {name!r}; choose one of {sorted(optimizer_dict)}."
            )
        self.optimizer = _call_with_config(
            optimizer_dict[name.lower()],
            config,
            "optimizer_params.optimizer",
            f"optimizer {name!r}",
            params=self.path.parameters(),
        )

    def optimization_step(self, t_init=0.0, t_final=1.0, update_path=True):
        r"""Run one optimizer step and return its losses.

        1. Clear the gradients, then integrate the path with the
           stage's integrator, which writes the path integral's gradient
           :math:`\int \partial L/\partial\theta\,dt` (:math:`\theta`: the path's
           parameters) into each parameter's ``.grad``.
        2. With ``track_ts``, run
           :meth:`path.ts_search <popcornn.path.BasePath.ts_search>`
           on the integrator's samples, which stores the TS on the path
           (``path.ts_time``, ``path.barrier``, ...; None when the path has
           no TS). If the integrator was built with ``track_ts=False``, it
           returns no samples and this step is skipped without a warning.
        3. With a TS loss or a TS region loss in use (some weight not 0): if
           the path has no TS, skip both, count one skip in
           ``ts_loss_skips``, and log a warning on the first skip of the
           stage. Otherwise the TS loss, then the TS region loss, adds its
           gradient into ``.grad``.
        4. Update the convergence check from the path integral's gradient
           norm alone, from step ``start_threshold_after`` on.
        5. Take the optimizer step (unless the check has fired, now or on
           an earlier call, or ``update_path`` is False), then advance the
           learning-rate scheduler and every scheduled value, so that step
           ``k`` uses each schedule's value at ``k``, starting from
           ``k = 0``.

        Parameters
        ----------
        t_init, t_final : float, default 0.0 and 1.0
            The bounds of the path integral in the path parameter ``t``.
        update_path : bool, default True
            Take the optimizer step. If False, everything else still runs,
            schedules included.

        Returns
        -------
        StepLosses
            The losses of the step and the norms of their gradients. The
            integrator's full result stays in
            ``self.integrator.integral_output``.

        Raises
        ------
        ValueError
            If a TS loss is in use but the integrator returned no samples
            (it was built with ``track_ts=False``), or if
            ``path.ts_search``, a TS loss or
            :meth:`~popcornn.integrator.PathIntegrator.integrate_path`
            raises it, for example when the path is not on the integrator's
            device.
        """
        self.optimizer.zero_grad()

        # 1. The path integral. integrate_path writes its gradient into the
        # parameters' .grad itself, so there is no .backward() call here.
        integral_output = self.integrator.integrate_path(
            self.path,
            t_init=t_init,
            t_final=t_final,
        )
        samples = integral_output.samples

        # 2. The TS search. It reads the (t, E, dE/dt) samples the integrator
        # recorded at its quadrature points, brackets the peaks of E between
        # the endpoints, interpolates t linearly at each, and evaluates the
        # path at all peaks and both endpoints, in batches no larger than the
        # integrator's padaquad batch size, to keep the highest peak that is
        # above both endpoints (or no TS).
        if self.track_ts and samples is not None:
            self.path.ts_search(samples, max_batch=self.integrator._state.max_batch)

        # 3. The TS losses (Eqs. B47 and B48 of arXiv:2611.22272). Both read
        # the TS of the search above, which is held fixed: no gradient flows
        # through ts_search. So both need this step's search, and on a step
        # whose path has no TS both are skipped, counted as one skip.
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
            if self.path.ts_time is None:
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
                        self.path, self.integrator, samples
                    )
                if use_ts_region_loss:
                    ts_region_loss_result = self.ts_region_loss.add_gradient(
                        self.path, self.integrator, samples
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
        # iteration start_threshold_after on (by default the step at which the
        # schedules settle; a value the user sets wins).
        # Patience guards against a single step that dips below the threshold
        # only because of the integration error of the adaptive quadrature.
        if self.threshold is not None and self.iteration >= self.start_threshold_after:
            if losses.path_grad_norm.item() < self.threshold:
                self._below_threshold_count += 1
                if self._below_threshold_count >= self.patience:
                    self.converged = True
            else:
                self._below_threshold_count = 0

        # 5. The optimizer step, then every schedule advances by one step.
        if not self.converged and update_path:
            self.optimizer.step()
        if self.lr_scheduler is not None:
            self.lr_scheduler.step()
        for value in self.scheduled_values.values():
            value.step()

        self.iteration = self.iteration + 1

        return losses
