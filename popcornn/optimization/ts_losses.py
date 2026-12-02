"""The transition-state (TS) losses: the TS loss and the TS region loss.

Both run after the path integral of an optimizer step, at the TS that the
step's ``path.ts_search`` found. That TS is held fixed: no gradient flows
through the search. Each loss adds its gradient to ``param.grad`` and returns
its value and the norm of that gradient. See Hegazy et al., "Neural Network
Path Optimization for Finding Transition States on a Machine Learned
Potential", arXiv:2611.22272 (2026), Supplementary Note B.5, Eqs. B47 and B48.

``PathOptimizer`` builds one of each from the stage's ``optimizer_params``
keys ``ts_time_loss`` and ``ts_region_loss``, decides whether they run on a
step, and calls ``add_gradient``.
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
    """One TS loss on one optimizer step, as detached 0-d tensors.

    Attributes
    ----------
    value : torch.Tensor or None
        The loss with its weights applied. None for the TS region loss when
        the integrator's ``track_loss`` is off.
    grad_norm : torch.Tensor
        The norm, taken with the integrator's ``norm``, of the gradient that
        this loss added to ``param.grad``.
    bounds : tuple of torch.Tensor or None
        The TS region loss's window ``(t_i, t_f)``, detached 0-d tensors;
        None for the TS loss.
    """

    value: torch.Tensor | None
    grad_norm: torch.Tensor
    bounds: tuple[torch.Tensor, torch.Tensor] | None = None


class TSLoss:
    """What the two TS losses share: a weighted sum of integrands.

    Parameters
    ----------
    names : str or list of str
        Integrands, by their names in ``PATH_INTEGRANDS``: built-in names
        (for example ``"E"`` or ``"F_mag"``) or names added with
        ``register_integrand`` (see the docs page "Custom integrands").
    scales : float or list of float, optional
        Constant weights of ``names``; default all ones.
    kwargs : dict, optional
        Constructor arguments per name, as the path integral's
        ``path_integrand_kwargs``, for example ``{"pvre_huber": {"delta":
        0.5}}``.
    schedulers : dict, optional
        Schedulers of the weights per name, as the path integral's
        ``path_integrand_schedulers``; each starts from the name's scale.
        ``PathOptimizer`` steps them once per optimizer step, also on steps
        where the loss is skipped.

    Raises
    ------
    ValueError
        If ``build_integrand_terms`` rejects the names, scales, kwargs or
        schedulers, or an integrand requires a variable this loss does not
        provide.
    """

    # Variables this loss gives its integrands beyond INTEGRAND_VARIABLES.
    EXTRA_VARIABLES: ClassVar[tuple[str, ...]] = ()

    def __init__(self, names, scales=None, kwargs=None, schedulers=None):
        self.terms = build_integrand_terms(
            names,
            scales,
            kwargs,
            extra_variables=self.EXTRA_VARIABLES,
            schedulers=schedulers,
        )

    @property
    def is_used(self) -> bool:
        """True when some weight is not 0 at this step. A loss whose weights
        are all 0 is skipped: it adds no gradient and reports no result."""
        return any(term.scale.value != 0 for term in self.terms)

    def add_gradient(
        self, path: BasePath, integrator: PathIntegrator, samples: SamplesCache
    ) -> TSLossResult:
        """Add this loss's gradient to ``param.grad`` and return its result.

        Parameters
        ----------
        path : BasePath
            The path, with a TS (``path.ts_time`` is not None) found by this
            step's ``ts_search``.
        integrator : PathIntegrator
            The integrator of this step's path integral.
        samples : SamplesCache
            This step's samples, sorted by time.
        """
        raise NotImplementedError


class TSTimeLoss(TSLoss):
    """The TS loss, ``L_TS = sum_j w_j l_j(x(t_TS))``.

    The weighted integrands evaluated at the TS time of each step's
    ``ts_search`` (Eq. B47 of Hegazy et al., arXiv:2611.22272 (2026)). Set
    with the ``optimizer_params`` key ``ts_time_loss``, a dict of this
    class's arguments, for example ``{"names": ["F_mag"]}``.

    Its integrands can read two variables beyond ``INTEGRAND_VARIABLES``:
    ``reactant_energy`` and ``product_energy``, the energies at ``t = 0`` and
    ``t = 1`` that the step's ``ts_search`` compared the TS with, each of
    shape ``[1, 1]``. They are constants (no gradient flows through them), so
    for example ``energies - reactant_energy`` is a loss on the forward
    barrier.
    """

    EXTRA_VARIABLES = ("reactant_energy", "product_energy")

    # samples is unused: both losses share add_gradient's signature.
    def add_gradient(self, path, integrator, samples):  # noqa: ARG002
        # Detached by ts_search, on the CPU: moved to the path's device and
        # dtype, one [1, 1] tensor per endpoint.
        endpoint_energies = path.endpoint_energies.to(path.t_init).split(1)
        value, _ = evaluate_integrand_sum(
            self.terms,
            path.ts_time.detach().reshape(1, 1),
            path,
            extra_variables=dict(
                zip(self.EXTRA_VARIABLES, endpoint_energies, strict=True)
            ),
        )
        # The same parameters the integrator differentiates.
        params = [p for p in path.parameters() if p.requires_grad]
        grads = torch.autograd.grad(value.sum(), params)
        for p, g in zip(params, grads, strict=True):
            # Out of place: with integrate_gradient=True, p.grad is a
            # view of integral_output.grad_integral.
            p.grad = g if p.grad is None else p.grad + g
        return TSLossResult(
            value=value.detach().reshape(()),
            grad_norm=integrator.vector_norm(torch.cat([g.reshape(-1) for g in grads])),
        )


class TSRegionLoss(TSLoss):
    """The TS region loss, ``L_TSR = sum_j w_j ∫_{t_i}^{t_f} l_j(x(t)) dt``.

    The weighted integrands integrated over a window ``[t_i, t_f]`` around the
    TS time of each step's ``ts_search`` (Eq. B48 of Hegazy et al.,
    arXiv:2611.22272 (2026)). Set with the ``optimizer_params`` key
    ``ts_region_loss``, a dict of this class's arguments.

    Parameters
    ----------
    names, scales, kwargs, schedulers
        As for ``TSLoss``.
    integrator : PathIntegrator
        The stage's integrator, the one ``PathOptimizer`` holds. The region
        integrator, built here, takes every setting from it (device, dtype
        and ``max_batch`` included) except its integrands, which are this
        loss's own ``terms`` (the same objects, so a scheduled scale reaches
        both ``is_used`` and the integral), no growing-string weight (it
        belongs to the path integral), its tolerances ``rtol``
        and ``atol``, and ``track_ts``, which is False. These are the settings it is built
        with; each ``add_gradient`` call then adopts the settings the step's
        integral learned at run time, such as its batch size (see
        ``add_gradient``).
    window : dict
        The window, required: ``{"name": <definition>, <parameter>: <value>}``
        with one of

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
    rtol, atol : float, default 1e-2 and 0.0
        Tolerances of the region integral. Every other setting of the region
        integrator comes from ``integrator``.

    Raises
    ------
    ValueError
        If ``build_integrand_terms`` rejects the names, scales or kwargs, if
        ``window`` is not one of the forms above, or if a tolerance is not a
        finite number >= 0.
    """

    # Window definitions: name -> (its one parameter, the values that
    # parameter takes).
    WINDOWS: ClassVar[dict[str, tuple[str, str]]] = {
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
        super().__init__(names, scales, kwargs, schedulers)
        forms = ", ".join(
            f"{{'name': {name!r}, {parameter!r}: {values}}}"
            for name, (parameter, values) in self.WINDOWS.items()
        )
        if (
            not isinstance(window, dict)
            or not isinstance(window.get("name"), str)
            or window["name"] not in self.WINDOWS
            or set(window) != {"name", self.WINDOWS[window["name"]][0]}
        ):
            raise ValueError(
                f"ts_region_loss.window must be one of {forms}; got {window!r}."
            )
        parameter, values = self.WINDOWS[window["name"]]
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
        # padaquad checks them too, but accepts a bool or a string.
        for key, tol in (("rtol", rtol), ("atol", atol)):
            if isinstance(tol, bool) or not (
                isinstance(tol, int | float) and math.isfinite(tol) and tol >= 0
            ):
                raise ValueError(
                    f"ts_region_loss.{key} must be a finite number >= 0; got {tol!r}."
                )
        self.window = window
        # The region integrator: integrator's settings, with no integrand
        # names, as its terms are this loss's own (set below).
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
        """Integrate the loss's gradient over the window into ``param.grad``.

        The region integrator adopts the run-time settings of ``integrator``,
        the step's integrator, which has just integrated the path: with
        padaquad, the batch size that integral used, after any out-of-memory
        reduction (see ``PathIntegrator.integrate_path``'s
        ``settings_from``). It adds its gradient to ``param.grad`` out of
        place, and reports its own gradient norm.

        Raises
        ------
        ValueError
            If the window's bounds are not increasing.
        """
        t_i, t_f = self.bounds(path, samples)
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

    def bounds(self, path, samples) -> tuple[torch.Tensor, torch.Tensor]:
        """Bounds ``(t_i, t_f)`` of the window around ``path.ts_time``.

        Implements the definitions of ``window`` (see the class docstring).
        It reads this step's TS fields (set by the one ``ts_search`` of the
        step) and samples, and never searches for a TS itself. Every
        definition gives ``t_init <= t_i < ts_time < t_f <= t_final``, with
        ``t_init`` and ``t_final`` the path's endpoints, which ``ts_search``
        uses too.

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
