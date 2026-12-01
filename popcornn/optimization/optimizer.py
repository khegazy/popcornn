from __future__ import annotations

import logging
from dataclasses import dataclass

import torch
from torch import optim
from torch.optim import lr_scheduler

from popcornn.tools.integrand import build_integrand_terms, evaluate_integrand_sum

logger = logging.getLogger(__name__)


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
    """

    path: torch.Tensor | None
    path_grad_norm: torch.Tensor
    ts: torch.Tensor | None = None
    ts_grad_norm: torch.Tensor | None = None

    @property
    def total(self) -> torch.Tensor | None:
        """The sum of the losses that are on, which Adam steps on; None when
        ``path`` is None (``track_loss`` off)."""
        if self.path is None:
            return None
        return self.path + sum(loss for loss in (self.ts,) if loss is not None)


class PathOptimizer:
    """
    Single-stage path optimizer.

    Owns the underlying ``torch.optim`` optimizer, the (optional) LR
    scheduler, the convergence-trigger state, and the optional
    transition-state (TS) loss. One instance per ``Popcornn._optimize``
    stage.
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
            Required by the TS loss.
        lr_scheduler : dict, optional
            ``{"name": <torch.optim.lr_scheduler class>, ...kwargs}``.
        path_integrand_schedulers : dict, optional
            Schedules for per-integrand-term scales.
        threshold : float, optional
            Convergence trigger on the path integral's gradient norm
            (``grad_norm``, with the integrator's ``norm``). The TS loss is
            optimized but never enters this check. ``None`` disables.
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

        Raises
        ------
        ValueError
            If a TS loss is set while ``track_ts`` is False, if
            ``ts_time_loss_scales`` is given without ``ts_time_loss_names``,
            or if ``build_integrand_terms`` rejects the names or scales.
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
        ts_losses = {"ts_time_loss_names": ts_time_loss_names}
        set_keys = [key for key, names in ts_losses.items() if names is not None]
        if set_keys and not track_ts:
            raise ValueError(
                f"{', '.join(set_keys)} needs the TS search, but track_ts is off "
                "in this stage. Turn track_ts on for the stage, or remove the TS loss."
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
        3. With a TS loss, add its gradient at that search's TS time into
           ``param.grad`` (the TS time is held fixed). Without a TS, skip it,
           count the skip in ``ts_loss_skips``, and warn on the first skip.
        4. Update the convergence trigger from the path integral's gradient
           norm alone.
        5. Step the optimizer (unless converged or ``update_path`` is False)
           and the LR scheduler.

        Returns
        -------
        StepLosses
            Every loss of the step and the norm of its gradient. The full
            path integration result stays in ``integrator.integral_output``.

        Raises
        ------
        ValueError
            If a TS loss is set but the integrator returned no samples (it was
            built with ``track_ts=False``), so this step ran no TS search.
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

        # TS loss (Eq. B47 of arXiv:2611.22272): the weighted integrands at the
        # TS time of the search above, which is held fixed (no gradient flows
        # through ts_search). Skipped when every weight is 0.
        ts_loss = None
        ts_grad_norm = None
        if self._ts_time_terms is not None and any(
            term.scale != 0 for term in self._ts_time_terms
        ):
            if integral_output.samples is None:
                raise ValueError(
                    "The TS loss needs this step's ts_search, but the integrator "
                    "returned no samples: build it with track_ts=True."
                )
            if path.ts_time is None:
                self.ts_loss_skips += 1
                if self.ts_loss_skips == 1:
                    logger.warning(
                        f"Iteration {self.iteration}: the path has no transition "
                        "state, so the TS loss is skipped on this step. Later "
                        "skips in this stage are counted in the metrics field "
                        "ts_loss_skips, not logged."
                    )
            else:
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
        path_loss = integral_output.loss
        losses = StepLosses(
            path=None if path_loss is None else path_loss.reshape(()),
            path_grad_norm=integral_output.grad_norm,
            ts=ts_loss,
            ts_grad_norm=ts_grad_norm,
        )

        # Convergence: the path integral's gradient norm alone (never the TS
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
