"""Path integrand classes and helpers.

One ``PathIntegrand`` ABC plus the built-in subclasses that each compute a
per-time integrand value from a dict of path quantities (the variables of
``INTEGRAND_VARIABLES``). Free functions own registration of user-defined
integrands (``register_integrand``), variable resolution
(``resolve_variables``), term construction (``build_integrand_terms``), and
the weighted-sum loop (``evaluate_integrand_sum``) so that integrand classes
themselves stay pure and never reach into the path object. The docs page
"Custom integrands" explains how to write one.
"""

from __future__ import annotations

import inspect
import logging
import math
from abc import ABC, abstractmethod
from collections.abc import Iterable
from dataclasses import dataclass

import torch

from popcornn.tools.registry import register
from popcornn.tools.scheduler import ScheduledValue

logger = logging.getLogger(__name__)

# The path quantities an integrand can read, each of shape [N, ...] for N
# times: time [N, 1], positions, velocities and forces [N, D], energies
# [N, 1], energies_decomposed [N, K], forces_decomposed [N, K, D].
# resolve_variables returns exactly these keys. The TS loss adds
# reactant_energy and product_energy (see popcornn.optimization.ts_losses).
INTEGRAND_VARIABLES = (
    "time",
    "positions",
    "velocities",
    "energies",
    "energies_decomposed",
    "forces",
    "forces_decomposed",
)


class PathIntegrand(ABC):
    """One per-point integrand value.

    Subclasses declare the variables they read in ``requires`` (names from
    ``INTEGRAND_VARIABLES``, plus ``reactant_energy`` and ``product_energy``
    in the TS loss) and implement ``evaluate(variables)``, which receives
    only those variables and returns shape ``[N, 1]``, each row depending
    only on its own time. Variable resolution is the harness's job
    (``resolve_variables``); integrands never touch the path. Constructor
    arguments come from ``path_integrand_kwargs`` or a TS loss's ``kwargs``.
    """

    requires: tuple[str, ...] = ()

    @abstractmethod
    def evaluate(self, variables: dict) -> torch.Tensor: ...


class Geodesic(PathIntegrand):
    """``‖F_decomposed · v‖₂``. Use with ``repel`` for geodesic interpolation."""

    requires = ("forces_decomposed", "velocities")

    def evaluate(self, variables):
        projection = torch.einsum(
            "bki,bi->bk",
            variables["forces_decomposed"],
            variables["velocities"],
        )
        return torch.linalg.norm(projection, dim=-1, keepdim=True)


class VRE(PathIntegrand):
    """``‖F‖ · ‖v‖`` — magnitudes-only product. Pair with pVRE for angular error."""

    requires = ("forces", "velocities")

    def evaluate(self, variables):
        F = torch.linalg.norm(variables["forces"], dim=-1, keepdim=True)
        V = torch.linalg.norm(variables["velocities"], dim=-1, keepdim=True)
        return F * V


class pVRE(PathIntegrand):
    """``|v · F|``. Drives F⟂path (saddle condition); default TS-search loss.

    The sign-driven gradient keeps pushing as the path converges, so this
    snaps onto the saddle ridge precisely — but its kink at v·F=0 makes the
    integrand expensive to quadrature. Pair with ``pVRESquared`` as a
    warm-up stage when integration cost matters; see
    ``examples/configs/muller_brown.yaml``.
    """

    requires = ("forces", "velocities")

    def evaluate(self, variables):
        overlap = torch.sum(
            variables["velocities"] * variables["forces"],
            dim=-1,
            keepdim=True,
        )
        return torch.abs(overlap)


class pVREMag(PathIntegrand):
    """``‖v ⊙ F‖₂`` — per-component product, then norm."""

    requires = ("forces", "velocities")

    def evaluate(self, variables):
        return torch.linalg.norm(
            variables["velocities"] * variables["forces"],
            dim=-1,
            keepdim=True,
        )


class pVRESquared(PathIntegrand):
    """``(v · F)²`` — smooth pVRE; C^∞ gradient for cleaner adaptive quadrature.

    Same saddle-condition physics as ``pVRE``
    (zero iff ``v ⊥ F``), but no kink at the zero crossings — ``|s|`` makes
    ``∂L/∂θ ∝ sign(s)`` jump in t at every crossing, while ``s²`` keeps
    ``∂L/∂θ ∝ s`` smooth there. The integrator quadratures ``∂L/∂θ`` along
    the path, so removing those jumps lets adaptive Gauss–Kronrod hit its
    design convergence rate instead of refining indefinitely around the
    discontinuities.
    """

    requires = ("forces", "velocities")

    def evaluate(self, variables):
        overlap = torch.sum(
            variables["velocities"] * variables["forces"],
            dim=-1,
            keepdim=True,
        )
        return overlap**2


class pVREHuber(PathIntegrand):
    """Huber on ``s = v · F``.

    ``½·s²`` for ``|s| ≤ δ``; ``δ·(|s| − ½·δ)`` otherwise. C¹-smooth at
    the seam (gradient ``δ·sign(s)`` on the linear arm matches ``s`` on
    the quadratic side at ``|s|=δ``), so adaptive Gauss–Kronrod doesn't
    refine indefinitely the way ``pvre``'s ``|s|`` kink forces it to,
    while the linear arms keep ``∂L/∂θ`` constant-magnitude far from the
    saddle — unlike ``pvre_squared``, whose ``∂L/∂θ ∝ s`` plateaus once
    the path is close. Sweeps δ to interpolate one-shot between the two:
    δ → ∞ recovers ``½·pvre_squared``; δ → 0 recovers ``δ·pvre``.
    """

    requires = ("forces", "velocities")

    def __init__(self, delta=1.0):
        if delta <= 0:
            raise ValueError(f"pvre_huber delta must be positive, got {delta}.")
        self.delta = float(delta)

    def evaluate(self, variables):
        overlap = torch.sum(
            variables["velocities"] * variables["forces"],
            dim=-1,
            keepdim=True,
        )
        abs_overlap = overlap.abs()
        quadratic = 0.5 * overlap**2
        linear = self.delta * (abs_overlap - 0.5 * self.delta)
        return torch.where(abs_overlap <= self.delta, quadratic, linear)


class pVREPseudoHuber(PathIntegrand):
    """Pseudo-Huber on ``s = v · F``: ``δ²·(√(1 + (s/δ)²) − 1)``.

    Same δ-controlled interpolation between ``pvre_squared`` and ``pvre``
    as ``pvre_huber`` (δ → ∞ ⇒ ``½·s²``; δ → 0 ⇒ ``δ·|s|``), but C^∞
    everywhere — there is no piecewise seam at ``|s|=δ``, just a smooth
    transition. The integrand ``∂L/∂s = s / √(1 + (s/δ)²)`` is bounded
    by ``±δ`` and analytic, so adaptive Gauss–Kronrod converges at its
    design rate without the local subdivision Huber's slope corner at
    ``|s|=δ`` provokes.
    """

    requires = ("forces", "velocities")

    def __init__(self, delta=1.0):
        if delta <= 0:
            raise ValueError(f"pvre_pseudo_huber delta must be positive, got {delta}.")
        self.delta = float(delta)

    def evaluate(self, variables):
        overlap = torch.sum(
            variables["velocities"] * variables["forces"],
            dim=-1,
            keepdim=True,
        )
        return self.delta**2 * (torch.sqrt(1.0 + (overlap / self.delta) ** 2) - 1.0)


class Energy(PathIntegrand):
    """Raw potential energy."""

    requires = ("energies",)

    def evaluate(self, variables):
        return variables["energies"]


class EnergyMean(PathIntegrand):
    """Mean energy across the trailing dim."""

    requires = ("energies",)

    def evaluate(self, variables):
        return torch.mean(variables["energies"], dim=-1, keepdim=True)


class VREError(PathIntegrand):
    """``VRE - pVRE``. Force-velocity angular mismatch; → 0 on a true MEP."""

    requires = ("forces", "velocities")

    def __init__(self):
        self._pvre = pVRE()
        self._vre = VRE()

    def evaluate(self, variables):
        return self._vre.evaluate(variables) - self._pvre.evaluate(variables)


class ForceMagnitude(PathIntegrand):
    """``‖F‖₂``. Useful as a TS-time loss."""

    requires = ("forces",)

    def evaluate(self, variables):
        return torch.linalg.norm(variables["forces"], dim=-1, keepdim=True)


PATH_INTEGRANDS: dict[str, type[PathIntegrand]] = {
    "geodesic": Geodesic,
    "pvre": pVRE,
    "pvre_mag": pVREMag,
    "pvre_squared": pVRESquared,
    "pvre_huber": pVREHuber,
    "pvre_pseudo_huber": pVREPseudoHuber,
    "vre": VRE,
    "vre_error": VREError,
    "E": Energy,
    "E_mean": EnergyMean,
    "F_mag": ForceMagnitude,
}
# The names above, which register_integrand never replaces.
BUILTIN_INTEGRANDS = frozenset(PATH_INTEGRANDS)


def register_integrand(name: str, integrand_class: type[PathIntegrand]) -> None:
    """Make a user-defined integrand usable by name.

    After registration, ``name`` works in ``path_integrand_names`` and in the
    ``names`` of the ``ts_time_loss`` and ``ts_region_loss`` settings. Call
    it before ``Popcornn.optimize_path``. Registering a user name again
    replaces the earlier class and logs a warning, so rerunning a notebook
    cell works.

    Parameters
    ----------
    name : str
        The integrand's name. It cannot be a built-in name.
    integrand_class : type
        A subclass of ``PathIntegrand``.

    Raises
    ------
    TypeError
        If ``name`` is not a str, or ``integrand_class`` is not a subclass of
        ``PathIntegrand``.
    ValueError
        If ``name`` is a built-in integrand's name.
    """
    register(
        PATH_INTEGRANDS,
        BUILTIN_INTEGRANDS,
        name,
        integrand_class,
        valid=isinstance(integrand_class, type)
        and issubclass(integrand_class, PathIntegrand),
        expected="integrand_class must be a subclass of PathIntegrand",
        caller="register_integrand",
        kind="integrand",
        logger=logger,
    )


@dataclass
class IntegrandTerm:
    """One ``(name, integrand, scale)`` entry in an integrand sum.

    ``scale`` is a ``ScheduledValue``: its ``value`` is the weight at the
    current optimizer step, constant unless the term has a scheduler.
    """

    name: str
    integrand: PathIntegrand
    scale: ScheduledValue


def build_integrand_terms(
    names, scales=None, kwargs=None, extra_variables=(), schedulers=None
) -> list[IntegrandTerm]:
    """Look ``names`` up in ``PATH_INTEGRANDS``, instantiate, pair with scales.

    Parameters
    ----------
    names : str or list[str]
        Registry keys: built-in names, or names added with
        ``register_integrand``.
    scales : float, list[float], torch.Tensor, or None
        Per-term weights; defaults to all ones.
    kwargs : dict[str, dict] or None
        Per-term constructor kwargs, keyed by name. ``{}`` or ``None`` falls
        back to a no-arg constructor for every term, which is what every
        unparameterized integrand wants. Only the integrands that take
        ``__init__`` arguments (e.g. ``pvre_huber``'s ``delta``) need an
        entry here; all other names ignore ``kwargs`` even when present.
    extra_variables : tuple of str, default ()
        Variables the caller provides beyond ``INTEGRAND_VARIABLES`` (the TS
        loss's ``reactant_energy`` and ``product_energy``).
    schedulers : dict[str, dict] or None
        Per-term schedulers of the scale, keyed by name: settings of
        ``popcornn.tools.scheduler.build_scheduler``, which start from the
        term's scale. A term without an entry keeps its scale constant.

    Raises
    ------
    ValueError
        On unknown names, duplicate names, scale-length mismatch, ``kwargs``
        or ``schedulers`` keys that don't appear in ``names``, a scheduler
        that ``build_scheduler`` rejects, an integrand whose ``requires``
        is a string instead of a tuple of names, or an integrand that requires
        a variable outside ``INTEGRAND_VARIABLES`` and ``extra_variables``.
    """
    if names is None or (isinstance(names, (list, tuple)) and len(names) == 0):
        raise ValueError("Must supply at least one integrand name.")
    if isinstance(names, str):
        names = [names]

    if scales is None:
        scales = [1.0] * len(names)
    elif isinstance(scales, torch.Tensor):
        scales = scales.tolist()
    elif not isinstance(scales, Iterable):
        scales = [scales]

    if len(names) != len(scales):
        raise ValueError(
            f"Number of integrand names ({len(names)}) does not match "
            f"number of scales ({len(scales)})."
        )

    kwargs = kwargs or {}
    schedulers = schedulers or {}
    for label, per_term in (("kwargs", kwargs), ("schedulers", schedulers)):
        stray = set(per_term) - set(names)
        if stray:
            raise ValueError(
                f"The integrand {label} have keys not in names: {sorted(stray)}; "
                f"names = {names}."
            )

    available = (*INTEGRAND_VARIABLES, *extra_variables)
    seen: set[str] = set()
    terms: list[IntegrandTerm] = []
    for name, scale in zip(names, scales, strict=True):
        if name not in PATH_INTEGRANDS:
            raise ValueError(
                f"Unknown integrand {name!r}; choose from {sorted(PATH_INTEGRANDS)}."
            )
        if name in seen:
            raise ValueError(f"Cannot use the same integrand twice: {name!r}.")
        seen.add(name)
        integrand = PATH_INTEGRANDS[name](**kwargs.get(name, {}))
        # Check the instance's requires, which its constructor may set: it is
        # the one evaluate_integrand_sum reads. A common slip,
        # requires = ("positions"), is a string, not a tuple.
        if isinstance(integrand.requires, str):
            raise ValueError(
                f"Integrand {name!r}: requires must be a tuple of variable names, "
                f"such as ({integrand.requires!r},); got a string."
            )
        for variable in integrand.requires:
            if variable not in available:
                raise ValueError(
                    f"Integrand {name!r} requires {variable!r}, which is not "
                    f"available here. The variables available here are "
                    f"{list(available)}; the docs page 'Custom integrands' "
                    "says where each variable is available."
                )
        terms.append(
            IntegrandTerm(
                name=name,
                integrand=integrand,
                scale=ScheduledValue(scale, schedulers.get(name)),
            )
        )
    return terms


def resolve_variables(
    eval_time,
    path,
    requires,
    *,
    time=None,
    positions=None,
    velocities=None,
    energies=None,
    energies_decomposed=None,
    forces=None,
    forces_decomposed=None,
):
    """Return the cached path quantities the caller's integrands need.

    Reuses prior values when ``time`` matches ``eval_time``; otherwise drops
    them all and re-walks the path once at ``eval_time``. Quantities not
    asked for are still threaded through if they are cached at ``eval_time``.
    """
    requires = set(requires)

    time_match = (
        time is not None
        and time.shape == eval_time.shape
        and torch.allclose(time, eval_time, atol=1e-10)
    )
    if not time_match:
        # Values cached at other times are stale: every variable comes from
        # the path at eval_time.
        positions = velocities = energies = None
        energies_decomposed = forces = forces_decomposed = None

    needs_positions = "positions" in requires and positions is None
    needs_velocities = "velocities" in requires
    needs_energies = "energies" in requires and energies is None
    needs_energies_dec = (
        "energies_decomposed" in requires and energies_decomposed is None
    )
    needs_forces = "forces" in requires and forces is None
    needs_forces_dec = "forces_decomposed" in requires and forces_decomposed is None

    missing_any_energy = needs_energies or needs_energies_dec
    missing_any_force = needs_forces or needs_forces_dec

    if not time_match or needs_positions or missing_any_energy or missing_any_force:
        path_output = path(
            eval_time,
            return_velocities=needs_velocities,
            return_energies=needs_energies,
            return_energies_decomposed=needs_energies_dec,
            return_forces=needs_forces,
            return_forces_decomposed=needs_forces_dec,
        )
        time = eval_time
        positions = path_output.positions
        if path_output.velocities is not None:
            velocities = path_output.velocities
        if path_output.energies is not None:
            energies = path_output.energies
        if path_output.energies_decomposed is not None:
            energies_decomposed = path_output.energies_decomposed
        if path_output.forces is not None:
            forces = path_output.forces
        if path_output.forces_decomposed is not None:
            forces_decomposed = path_output.forces_decomposed
    elif needs_velocities and velocities is None:
        velocities = path.calculate_velocities(time)

    return {
        "time": time,
        "positions": positions,
        "velocities": velocities,
        "energies": energies,
        "energies_decomposed": energies_decomposed,
        "forces": forces,
        "forces_decomposed": forces_decomposed,
    }


def sine_envelope(s):
    """``(1 - cos(pi s))/2``. Smooth at the midpoint (zero slope at s = 1)."""
    return (1 - torch.cos(torch.pi * s)) / 2


def poly_envelope(s, order=1.0):
    """``s ** order``, ``order > 0``. A corner at the midpoint (its slope at
    s = 1 is ``order``), which costs the adaptive quadrature refinement."""
    if order <= 0:
        raise ValueError(f"growing_string.order must be > 0; it is {order}.")
    return s**order


def gauss_envelope(s, variance):
    """``exp(-16 (1 - s)^2 / variance) - (1 - s) exp(-16 / variance)``,
    ``variance > 0``: a Gaussian about the midpoint, minus the linear term
    that makes it 0 at s = 0 (the form of popcornn before 0.2.0). The linear
    term leaves a corner of size ``exp(-16 / variance)`` at the midpoint."""
    if variance <= 0:
        raise ValueError(f"growing_string.variance must be > 0; it is {variance}.")
    return torch.exp(-16 * (1 - s) ** 2 / variance) - (1 - s) * math.exp(-16 / variance)


def sine_gauss_envelope(s, variance):
    """The product of ``sine_envelope`` and ``gauss_envelope``."""
    return sine_envelope(s) * gauss_envelope(s, variance)


# The growing-string envelopes by name: functions e(s, **parameters) of
# s in [0, 1], with e(0) = 0 and e(1) = 1. Their arguments after s are their
# parameters, which can be scheduled; an argument without a default is required.
GROWING_STRING_ENVELOPES = {
    "sine": sine_envelope,
    "poly": poly_envelope,
    "gauss": gauss_envelope,
    "sine_gauss": sine_gauss_envelope,
}
# The names above, which register_envelope never replaces.
BUILTIN_ENVELOPES = frozenset(GROWING_STRING_ENVELOPES)
# Names an envelope parameter cannot have: GrowingStringWeight's own arguments.
_RESERVED_PARAMETERS = frozenset({"envelope", "strength", "schedulers"})


def register_envelope(name: str, envelope) -> None:
    """Make a user-defined growing-string envelope usable by name.

    After registration, ``name`` works as ``growing_string.envelope``. Call it
    before ``Popcornn.optimize_path``. Registering a user name again replaces
    the earlier function and logs a warning.

    Parameters
    ----------
    name : str
        The envelope's name. It cannot be a built-in name
        (``BUILTIN_ENVELOPES``).
    envelope : function
        ``e(s, <parameter>=<default>, ...)``: a Python function of the tensor
        ``s`` in [0, 1], with ``e(0) = 0`` and ``e(1) = 1``, returning a
        tensor of the shape of ``s``. Its arguments after ``s`` are its
        parameters: each is set in ``growing_string`` by name, can be
        scheduled, and is required unless it has a default. A parameter
        cannot be named ``envelope``, ``strength`` or ``schedulers``, and
        there can be no ``*args`` or ``**kwargs``. To reject a parameter
        value, raise ``ValueError``. ``GrowingStringWeight`` checks the shape,
        ``e(0) = 0`` and ``e(1) = 1`` whenever it is built or evaluated.

    Raises
    ------
    TypeError
        If ``name`` is not a str, or ``envelope`` is not such a function.
    ValueError
        If ``name`` is a built-in envelope's name.
    """
    arguments = (
        list(inspect.signature(envelope).parameters.values())
        if inspect.isfunction(envelope)
        else []
    )
    # s is passed by position and the parameters by name, so *args and
    # **kwargs could never be set.
    named = (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    register(
        GROWING_STRING_ENVELOPES,
        BUILTIN_ENVELOPES,
        name,
        envelope,
        valid=bool(arguments)
        and arguments[0].kind
        in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        and all(argument.kind in named for argument in arguments[1:])
        and not _RESERVED_PARAMETERS & {argument.name for argument in arguments[1:]},
        expected="envelope must be a Python function e(s, ...) whose other "
        "arguments are its parameters, named (no *args or **kwargs) and none "
        "named envelope, strength or schedulers",
        caller="register_envelope",
        kind="envelope",
        logger=logger,
    )


class GrowingStringWeight:
    r"""The growing-string weight of the path integral, a function of time.

    A curriculum that first weights the path near its endpoints more than its
    middle, then, as the scheduled ``strength`` goes to 0, weights every point
    evenly (Hegazy et al., arXiv:2611.22272 (2026), Supplementary Note D,
    "Curriculum Optimization and Popcornn GSM"). Like the growing string
    method, the optimization works on the ends of the path first. The path
    integral becomes :math:`\int_{t_0}^{t_1} w(t)\, L(t)\, dt` with

    .. math::
        w(t) = \frac{1}{1 + \lambda\, e(s)}, \qquad
        s = 1 - \frac{|t - t_m|}{(t_1 - t_0)/2}, \qquad
        t_m = \frac{t_0 + t_1}{2},

    where :math:`t_0, t_1` are the integration bounds, :math:`\lambda` is
    ``strength`` and :math:`s` runs from 0 at the bounds to 1 at their
    midpoint :math:`t_m`. The envelope :math:`e` is 0 at :math:`s = 0` and 1
    at :math:`s = 1`, so :math:`w` is 1 at the bounds and
    :math:`1/(1 + \lambda)` at :math:`t_m`. The envelopes are the functions
    of ``GROWING_STRING_ENVELOPES``: ``sine_envelope``, ``poly_envelope``
    (``order``), ``gauss_envelope`` and ``sine_gauss_envelope``
    (``variance``), and any added with ``register_envelope``.

    The weight depends on :math:`t` alone, so the gradient of the weighted
    integral is :math:`\int w(t)\, \partial L/\partial\theta\, dt`.

    Parameters
    ----------
    envelope : str
        The envelope's name in ``GROWING_STRING_ENVELOPES``.
    strength : float
        :math:`\lambda \geq 0`, the starting value; schedule it to 0 to end
        the curriculum with an even weight.
    schedulers : dict[str, dict], optional
        Schedulers of ``strength`` or of the envelope's parameters, keyed by
        parameter: settings of ``popcornn.tools.scheduler.build_scheduler``,
        which start from the parameter's value.
    **parameters
        The envelope's parameters by name, for example ``order`` or
        ``variance``; one with a default in the envelope's function may be
        left out.

    Raises
    ------
    ValueError
        If ``envelope`` is unknown, a parameter is given to an envelope that
        does not use it or a required one is missing, a scheduler names a
        parameter the envelope does not use, ``strength`` is below 0, or the
        envelope rejects its parameters or does not return a tensor of the
        shape of s that is 0 at s = 0 and 1 at s = 1, here or (after
        scheduling) when the weight is evaluated.
    """

    def __init__(self, envelope, strength, schedulers=None, **parameters):
        if envelope not in GROWING_STRING_ENVELOPES:
            raise ValueError(
                f"growing_string.envelope must be one of "
                f"{sorted(GROWING_STRING_ENVELOPES)}; got {envelope!r}."
            )
        self.name = envelope
        self.envelope = GROWING_STRING_ENVELOPES[envelope]
        # The envelope's parameters: its arguments after s, with defaults.
        defaults = {
            argument.name: argument.default
            for argument in list(inspect.signature(self.envelope).parameters.values())[
                1:
            ]
        }
        for name in parameters:
            if name not in defaults:
                raise ValueError(
                    f"The {envelope!r} growing-string envelope does not use {name}."
                )
        values = {
            name: parameters.get(name, default) for name, default in defaults.items()
        }
        for name, value in values.items():
            if value is inspect.Parameter.empty:
                raise ValueError(
                    f"The {envelope!r} growing-string envelope needs {name}."
                )
        schedulers = schedulers or {}
        # The scheduled parameters: strength and the envelope's own.
        self.settings = {
            name: ScheduledValue(value, schedulers.get(name))
            for name, value in {"strength": strength, **values}.items()
        }
        stray = set(schedulers) - set(self.settings)
        if stray:
            raise ValueError(
                f"growing_string.schedulers has keys {sorted(stray)}, which are not "
                f"parameters of the {envelope!r} envelope: {list(self.settings)}."
            )
        self.check_settings()

    def check_settings(self) -> tuple[float, dict[str, float]]:
        """Check the current values and return them: ``strength`` and the
        envelope's parameters.

        Raises
        ------
        ValueError
            If ``strength`` is below 0, or the envelope rejects its parameters,
            does not return a tensor of the shape of ``s``, or is not 0 at
            s = 0 and 1 at s = 1 (to 1e-10).
        """
        parameters = {name: setting.value for name, setting in self.settings.items()}
        strength = parameters.pop("strength")
        if strength < 0:
            raise ValueError(
                f"growing_string.strength must be >= 0; it is {strength} "
                "(scheduled values included)."
            )
        # s = 0 and s = 1, of shape [N, 1] like the s of __call__, where an
        # envelope of another shape would broadcast w(t) L(t) to [N, N].
        s = torch.tensor([[0.0], [1.0]], dtype=torch.float64)
        ends = self.envelope(s, **parameters)
        if not (
            isinstance(ends, torch.Tensor)
            and ends.shape == s.shape
            and torch.allclose(ends.to(s.dtype), s, rtol=0.0, atol=1e-10)
        ):
            raise ValueError(
                f"The {self.name!r} growing-string envelope must return a tensor of "
                f"the shape of s, 0 at s = 0 and 1 at s = 1; at s = {s.tolist()} "
                f"with {parameters} it gives {ends!r}."
            )
        return strength, parameters

    def __call__(self, time, t_init, t_final):
        """The weight ``w(t)``, ``[N, 1]``, at ``time`` (``[N, 1]``) for the
        integration bounds ``t_init`` and ``t_final``."""
        strength, parameters = self.check_settings()
        s = 1 - (time - (t_init + t_final) / 2).abs() / ((t_final - t_init) / 2)
        # Rounding can put s slightly below 0 at a bound (padaquad evaluates
        # panel ends), where s ** order is NaN for a non-integer order.
        s = s.clamp(0.0, 1.0)
        return 1 / (1 + strength * self.envelope(s, **parameters))


# TODO: A sum of integrands could have its own class that handles this logic
# internally. Its callers are PathIntegrator and the TS loss.
def evaluate_integrand_sum(
    terms,
    eval_time,
    path,
    *,
    cache=None,
    also_resolve=(),
    extra_variables=None,
    weight=None,
):
    """Resolve variables once, then return ``w(t) Σ scale_i · integrand_i(variables)``.

    Each term's ``evaluate`` receives only the variables in its ``requires``,
    so reading an undeclared variable raises ``KeyError``.

    Parameters
    ----------
    also_resolve : iterable of str, optional
        Extra cache keys to force-resolve in addition to those declared
        by the terms. Used by ``PathIntegrator`` to capture
        ``('energies', 'forces')`` for transition-state finding even when
        the active integrand only requires forces.
    extra_variables : dict, optional
        Variables beyond ``INTEGRAND_VARIABLES``, added to the resolved ones
        (the TS loss's ``reactant_energy`` and ``product_energy``).
    weight : callable, optional
        ``w(t)``: a function of ``eval_time`` returning ``[N, 1]`` weights that
        multiply the sum (the path integral's ``GrowingStringWeight``). None
        weights every time by 1.

    Returns
    -------
    (loss, variables) : tuple
        ``loss`` is the weighted integrand sum. ``variables`` is the
        resolved cache, suitable for re-passing as ``cache=`` on the next
        call to skip path re-evaluation when ``eval_time`` matches.

    Raises
    ------
    ValueError
        If a term's output is not of shape ``[N, 1]``, with
        ``N = eval_time.shape[0]``.
    """
    requires = {r for term in terms for r in term.integrand.requires}
    requires |= set(also_resolve)
    variables = resolve_variables(eval_time, path, requires, **(cache or {}))
    variables.update(extra_variables or {})

    expected = (eval_time.shape[0], 1)
    total = 0
    for term in terms:
        value = term.integrand.evaluate(
            {name: variables[name] for name in term.integrand.requires}
        )
        if tuple(value.shape) != expected:
            raise ValueError(
                f"Integrand {term.name!r} returned shape {tuple(value.shape)}; "
                f"integrands must return shape {expected} here, one value per time."
            )
        total = total + term.scale.value * value
    if weight is not None:
        total = total * weight(eval_time)

    return total, variables
