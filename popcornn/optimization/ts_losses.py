r"""The transition-state (TS) losses: the TS loss and the TS region loss.

Both are extra losses added to the path integral at the TS that each
optimizer step's TS search (``path.ts_search``) finds. The TS is held fixed
within the step: no gradient flows through the search. Each loss adds its
gradient to the path's parameters' ``.grad`` and returns its value and the
norm of that gradient. They are Eqs. B47 and B48 of Hegazy et al., 2026,
[arXiv:2611.22272](https://arxiv.org/abs/2611.22272), Supplementary Note
B.5, where each is written with a single integrand $\ell_\mathrm{TS}$;
popcornn allows a weighted sum of integrands.

``PathOptimizer`` builds them from the ``optimizer_params`` keys
``ts_time_loss`` and ``ts_region_loss``, decides whether they run on a step,
and calls ``add_gradient``. See
[Transition-state losses][transition-state-losses] for how to set them.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

import torch

from popcornn.tools.integrand import build_integrand_terms, evaluate_integrand_sum
from popcornn.tools.integrator import PathIntegrator

if TYPE_CHECKING:
    from popcornn.paths.base_path import BasePath
    from popcornn.tools.integrator import SamplesCache


@dataclass(frozen=True)
class TSLossResult:
    """The result of one TS loss on one optimizer step, as detached 0-d tensors.

    Parameters
    ----------
    value : torch.Tensor or None
        The loss, with its weights applied. None for the TS region loss when
        the integrator's ``track_loss`` is off.
    grad_norm : torch.Tensor
        The norm, taken with the integrator's ``norm``, of the gradient that
        this loss added to the parameters' ``.grad``.
    bounds : tuple of torch.Tensor or None, optional
        The TS region loss's window ``(t_i, t_f)`` in the path parameter
        ``t``; None for the TS loss.
    """

    value: torch.Tensor | None
    grad_norm: torch.Tensor
    bounds: tuple[torch.Tensor, torch.Tensor] | None = None


class _TSLoss:
    """The part the two TS losses share: a weighted sum of integrands.

    Not used directly: ``PathOptimizer`` builds a ``TSTimeLoss`` or a
    ``TSRegionLoss``.
    """

    # The variables this loss gives its integrands beyond INTEGRAND_VARIABLES.
    EXTRA_VARIABLES: ClassVar[tuple[str, ...]] = ()

    def __init__(self, names, scales=None, kwargs=None, schedulers=None):
        """Build the loss's weighted integrands.

        Parameters
        ----------
        names : str or list of str
            The integrands, by their names in ``PATH_INTEGRANDS``: built-in
            names (for example ``"E"`` or ``"F_mag"``, see
            [Loss functions][loss-functions]) or names added with
            [`register_integrand`][popcornn.tools.integrand.register_integrand].
        scales : float or list of float, optional
            The starting weight of each name; default all 1.
        kwargs : dict, optional
            Constructor arguments per name, as the path integral's
            ``path_integrand_kwargs``, for example
            ``{"pvre_huber": {"delta": 0.5}}``.
        schedulers : dict, optional
            A scheduler of the weight per name, as the path integral's
            ``path_integrand_schedulers``; each starts from the name's
            scale. ``PathOptimizer`` advances them once per optimizer step,
            also on steps where the loss is skipped.

        Raises
        ------
        ValueError
            If ``build_integrand_terms`` rejects the names, scales, kwargs
            or schedulers, or an integrand requires a variable this loss
            does not provide.
        """
        self.terms = build_integrand_terms(
            names,
            scales,
            kwargs,
            extra_variables=self.EXTRA_VARIABLES,
            schedulers=schedulers,
        )

    @property
    def is_used(self) -> bool:
        """Whether some weight is not 0 at the current step.

        A loss whose weights are all 0 is skipped: it adds no gradient and
        reports no result.
        """
        return any(term.scale.value != 0 for term in self.terms)

    def add_gradient(
        self, path: BasePath, integrator: PathIntegrator, samples: SamplesCache
    ) -> TSLossResult:
        """Add this loss's gradient to the parameters' ``.grad`` and return its result.

        Parameters
        ----------
        path : BasePath
            The path, with a TS (``path.ts_time`` is not None) found by this
            step's ``ts_search``.
        integrator : PathIntegrator
            The integrator of this step's path integral.
        samples : SamplesCache
            This step's samples, sorted by ``t``.

        Returns
        -------
        TSLossResult
            The loss's value and the norm of the gradient it added.
        """
        raise NotImplementedError


class TSTimeLoss(_TSLoss):
    r"""The TS loss: weighted integrands evaluated at the TS.

    The loss is

    $$L_\mathrm{TS} = \sum_j w_j\, \ell_j\big(x(t_\mathrm{TS})\big),$$

    where $\ell_j$ are integrands, $w_j$ their weights, and $t_\mathrm{TS}$
    the path parameter ``t`` of the TS that each step's TS search found
    (Hegazy et al., 2026, [arXiv:2611.22272](https://arxiv.org/abs/2611.22272),
    Supplementary Note B.5, Eq. B47, with a single integrand). Set it with the
    ``optimizer_params`` key ``ts_time_loss``, a dict of the parameters
    below, for example ``{"names": ["F_mag"]}``; see
    [Transition-state losses][transition-state-losses].

    Its integrands can read two variables beyond ``INTEGRAND_VARIABLES``:
    ``reactant_energy`` and ``product_energy``, the energies (eV for atomic
    systems) at ``t = 0`` and ``t = 1`` that the step's TS search compared
    the TS with, each of shape ``[1, 1]``. They are constants (no gradient
    flows through them), so for example ``energies - reactant_energy`` is a
    loss on the forward barrier (see [The variables][the-variables]).

    Parameters
    ----------
    names : str or list of str
        The integrands, by their names in ``PATH_INTEGRANDS``: built-in
        names (for example ``"E"`` or ``"F_mag"``) or names added with
        [`register_integrand`][popcornn.tools.integrand.register_integrand].
    scales : float or list of float, optional
        The starting weight of each name; default all 1.
    kwargs : dict, optional
        Constructor arguments per name, for example
        ``{"pvre_huber": {"delta": 0.5}}``.
    schedulers : dict, optional
        A scheduler of the weight per name (see [Schedulers][schedulers]);
        each starts from the name's scale.

    Raises
    ------
    ValueError
        If the names, scales, kwargs or schedulers are rejected, or an
        integrand requires a variable that is not available.
    """

    EXTRA_VARIABLES = ("reactant_energy", "product_energy")

    # samples is unused: both losses share add_gradient's signature.
    def add_gradient(self, path, integrator, samples):  # noqa: ARG002
        """Evaluate the loss at the TS and add its gradient to the parameters' ``.grad``."""
        # ts_search stores the endpoint energies detached and on the CPU:
        # move them to the path's device and dtype, one [1, 1] tensor each.
        endpoint_energies = path.endpoint_energies.to(path.t_init).split(1)
        value, _ = evaluate_integrand_sum(
            self.terms,
            path.ts_time.detach().reshape(1, 1),
            path,
            extra_variables=dict(
                zip(self.EXTRA_VARIABLES, endpoint_energies, strict=True)
            ),
        )
        # The same parameters the integrator differentiates (frozen potential
        # weights excluded).
        params = [p for p in path.parameters() if p.requires_grad]
        grads = torch.autograd.grad(value.sum(), params)
        for p, g in zip(params, grads, strict=True):
            # Out of place: with integrate_gradient=True, p.grad is a view of
            # integral_output.grad_integral, which must keep the path
            # integral's own gradient.
            p.grad = g if p.grad is None else p.grad + g
        return TSLossResult(
            value=value.detach().reshape(()),
            grad_norm=integrator._vector_norm(
                torch.cat([g.reshape(-1) for g in grads])
            ),
        )


class TSRegionLoss(_TSLoss):
    r"""The TS region loss: weighted integrands integrated over a window around the TS.

    The loss is

    $$L_\mathrm{TSR} = \sum_j w_j \int_{t_i}^{t_f} \ell_j\big(x(t)\big)\,dt,
    \qquad t_i < t_\mathrm{TS} < t_f,$$

    where $[t_i, t_f]$ is a window in the path parameter ``t`` around the TS
    that each step's TS search found (Hegazy et al., 2026,
    [arXiv:2611.22272](https://arxiv.org/abs/2611.22272), Supplementary Note
    B.5, Eq. B48, with a single integrand; the paper does not define the
    window, so the four window definitions are popcornn's own). Set it with
    the ``optimizer_params`` key ``ts_region_loss``, a dict of this class's
    arguments other than ``integrator``; see [TS region loss][ts-region-loss].

    A second integrator (the region integrator) integrates the loss's
    gradient over the window with adaptive quadrature (numerical integration
    that places more evaluation points where the integrand changes quickly).
    """

    # The window definitions: name -> (its one parameter, the values that
    # parameter may take, as the error message words them).
    _WINDOWS: ClassVar[dict[str, tuple[str, str]]] = {
        "fixed": ("half_width", "a number > 0"),
        "samples": ("n_samples", "an integer >= 1"),
        "energy": ("delta_energy", "a number > 0"),
        "barrier_fraction": ("fraction", "a number in (0, 1]"),
    }

    def __init__(
        self,
        names,
        window,
        integrator,
        scales=None,
        kwargs=None,
        schedulers=None,
        rtol=1e-2,
        atol=0.0,
    ):
        r"""Check the window and build the region integrator.

        Parameters
        ----------
        names : str or list of str
            The integrands, by their names in ``PATH_INTEGRANDS``: built-in
            names (for example ``"E"`` or ``"F_mag"``) or names added with
            [`register_integrand`][popcornn.tools.integrand.register_integrand].
        window : dict
            The window, required: ``{"name": <definition>, <parameter>:
            <value>}`` with one of

            - ``{"name": "fixed", "half_width": h}``: $[t_\mathrm{TS} - h,
              t_\mathrm{TS} + h]$, cut at the path's ends $t = 0$ and
              $t = 1$; ``h > 0``.
            - ``{"name": "samples", "n_samples": k}``: from the k-th
              quadrature point of the step's path integral below
              $t_\mathrm{TS}$ to the k-th above it, or to the path's end on a
              side with fewer than k points; ``k`` an integer >= 1.
            - ``{"name": "energy", "delta_energy": dE}``: the connected
              stretch around $t_\mathrm{TS}$ where
              $E \geq E_\mathrm{TS} - \Delta E$ (``dE`` in eV for atomic
              systems, > 0). On each side the bound is where the energy,
              interpolated linearly from the TS through the step's
              quadrature points, first drops below $E_\mathrm{TS} - \Delta E$,
              or the path's end if no point on that side does.
            - ``{"name": "barrier_fraction", "fraction": a}``: as ``energy``,
              with $\Delta E = a\,(E_\mathrm{TS} - \max(E_R, E_P))$, a
              fraction of the smaller of the two barriers; $0 < a \leq 1$.
        integrator : PathIntegrator
            The stage's integrator, the one ``PathOptimizer`` holds. The
            region integrator takes every setting from it (device, dtype and
            ``max_batch`` included) except: its integrands, which are this
            loss's own ``terms`` (the same objects, so that a scheduled
            weight reaches both ``is_used`` and the integral); no
            integration envelope, which belongs to the path integral; its
            tolerances ``rtol`` and ``atol``; and ``track_ts``, which is
            False. At each step it also adopts the batch size the stage's
            integral used (see ``add_gradient``).
        scales : float or list of float, optional
            The starting weight of each name; default all 1.
        kwargs : dict, optional
            Constructor arguments per name, for example
            ``{"pvre_huber": {"delta": 0.5}}``.
        schedulers : dict, optional
            A scheduler of the weight per name (see [Schedulers][schedulers]);
            each starts from the name's scale.
        rtol, atol : float, default 1e-2 and 0.0
            The relative and absolute tolerances of the region integral.
            As in the path integral (see ``rtol`` of
            [`PathIntegrator`][popcornn.tools.integrator.PathIntegrator]),
            each panel is accepted on its own once the norm of its error
            estimate is below the larger of ``atol`` and ``rtol`` times the
            norm of the current estimate of the whole integral, so the
            error of the whole integral can be several times that. The
            default ``rtol`` is tighter than the path integral's default of
            1.0; [TS region loss][ts-region-loss] gives the errors measured
            with each.

        Raises
        ------
        ValueError
            If the names, scales, kwargs or schedulers are rejected, if
            ``window`` is not one of the forms above, or if a tolerance is
            not a finite number >= 0.
        """
        super().__init__(names, scales, kwargs, schedulers)
        forms = ", ".join(
            f"{{'name': {name!r}, {parameter!r}: {values}}}"
            for name, (parameter, values) in self._WINDOWS.items()
        )
        if (
            not isinstance(window, dict)
            or not isinstance(window.get("name"), str)
            or window["name"] not in self._WINDOWS
            or set(window) != {"name", self._WINDOWS[window["name"]][0]}
        ):
            raise ValueError(
                f"ts_region_loss.window must be one of {forms}; got {window!r}."
            )
        parameter, values = self._WINDOWS[window["name"]]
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
        # Checked here as well as in padaquad, which accepts a bool or a string.
        for key, tol in (("rtol", rtol), ("atol", atol)):
            if isinstance(tol, bool) or not (
                isinstance(tol, int | float) and math.isfinite(tol) and tol >= 0
            ):
                raise ValueError(
                    f"ts_region_loss.{key} must be a finite number >= 0; got {tol!r}."
                )
        self.window = window
        # The region integrator: the stage integrator's settings, with no
        # integrand names, since its terms are this loss's own (set below).
        self.integrator = PathIntegrator(
            method=integrator.method,
            integrate_gradient=integrator.integrate_gradient,
            rtol=rtol,
            atol=atol,
            norm=integrator.norm,
            max_batch=integrator.max_batch,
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
            device=integrator.device,
            dtype=integrator.dtype,
            initial_mesh=integrator.initial_mesh,
        )
        # This loss's terms themselves, not a second set built from the same
        # names, scales and kwargs: one set of integrand objects, each
        # constructed once.
        self.integrator.terms = self.terms

    def add_gradient(self, path, integrator, samples):
        """Integrate the loss's gradient over the window into the parameters' ``.grad``.

        The region integrator adopts the run-time settings of ``integrator``,
        the stage's integrator, which has just integrated the path: with
        padaquad, the batch size that integral used, after any reduction for
        lack of memory (see ``settings_from`` of
        [`PathIntegrator.integrate_path`][popcornn.tools.integrator.PathIntegrator.integrate_path]).
        It adds its gradient to ``.grad`` out of place, and reports the norm
        of that gradient alone.

        Returns
        -------
        TSLossResult
            The loss (None unless ``track_loss`` is on), the norm of its
            gradient, and the window's bounds.

        Raises
        ------
        ValueError
            If the window's bounds are not increasing.
        """
        t_i, t_f = self._bounds(path, samples)
        if not bool(t_i < t_f):
            raise ValueError(
                f"The TS region window {self.window!r} gave the bounds "
                f"[{float(t_i)}, {float(t_f)}], which are not increasing."
            )
        region_integral = self.integrator.integrate_path(
            path, t_init=t_i, t_final=t_f, settings_from=integrator
        )
        return TSLossResult(
            value=None
            if region_integral.loss is None
            else region_integral.loss.reshape(()),
            grad_norm=region_integral.grad_norm,
            bounds=(t_i, t_f),
        )

    def _bounds(self, path, samples) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the bounds ``(t_i, t_f)`` of the window around ``path.ts_time``.

        Implements the definitions of ``window`` (see ``__init__``). It
        reads this step's TS fields (set by the step's one ``ts_search``)
        and samples, and never searches for a TS itself. Every definition
        gives ``t_init <= t_i < ts_time < t_f <= t_final``, with ``t_init``
        and ``t_final`` the path's ends, which ``ts_search`` uses too.

        Parameters
        ----------
        path : BasePath
            The path, with a TS (``path.ts_time`` is not None).
        samples : SamplesCache
            This step's samples, sorted by ``t``.

        Returns
        -------
        tuple of torch.Tensor
            ``t_i`` and ``t_f``, detached 0-d tensors.
        """
        window = self.window
        ts_time = path.ts_time.detach()
        ends = (path.t_init.reshape(()), path.t_final.reshape(()))
        if window["name"] == "fixed":
            h = window["half_width"]
            return (
                torch.maximum(ts_time - h, ends[0]),
                torch.minimum(ts_time + h, ends[1]),
            )

        # The sample times on each side of the TS, ordered outward from it.
        # Samples exactly at the TS time belong to neither side.
        below, above = samples.time < ts_time, samples.time > ts_time
        times = (samples.time[below].flip(0), samples.time[above])
        if window["name"] == "samples":
            k = window["n_samples"]
            return tuple(
                side[k - 1] if side.numel() >= k else end
                for side, end in zip(times, ends, strict=True)
            )

        # "energy" and "barrier_fraction": the connected stretch around the TS
        # where E >= E* = E_TS - dE, resolved at the samples. The samples'
        # energies have shape [N, 1] (ts_search allows one energy column).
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
