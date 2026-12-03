r"""The integrands of the loss, and the integration envelope.

An integrand is the quantity evaluated at each point of the path whose
integral over the path parameter ``t`` is the loss, for example
:math:`|\mathbf{F} \cdot \mathbf{v}|` (``pvre``). Each one is a subclass of
``PathIntegrand`` that computes its value from a dict of path quantities
(the variables of ``INTEGRAND_VARIABLES``), and never reads the path
itself. ``PATH_INTEGRANDS`` holds them by name; ``register_integrand`` adds
a user's own (see :ref:`Custom integrands <custom-integrands>`).

The module also holds the functions that turn names into weighted terms
(``build_integrand_terms``), compute the path quantities
the integrands read, and sum the weighted terms
(``evaluate_integrand_sum``), and the integration envelope, a weight on the
path integral that depends on ``t`` (``IntegrationEnvelope``; see
:ref:`Integration envelope <integration-envelope>`).
"""

from __future__ import annotations

import inspect
import logging
import math
from abc import ABC, abstractmethod
from collections.abc import Iterable
from dataclasses import dataclass

import torch

from popcornn.tools.registry import _register
from popcornn.tools.scheduler import ScheduledValue

logger = logging.getLogger(__name__)

# _resolve_variables returns exactly these keys.
INTEGRAND_VARIABLES = (
    "time",
    "positions",
    "velocities",
    "energies",
    "energies_decomposed",
    "forces",
    "forces_decomposed",
)
"""The names of the path quantities an integrand can list in ``requires``.

For ``N`` values of ``t``, their shapes are: ``time`` ``[N, 1]``;
``positions``, ``velocities`` (``dx/dt``) and ``forces`` ``[N, D]``;
``energies`` ``[N, 1]``; ``energies_decomposed`` ``[N, K]``; and
``forces_decomposed`` ``[N, K, D]``. The TS loss also provides
``reactant_energy`` and ``product_energy``. Units, and where each variable
is available, are in the variables table of
:ref:`Custom integrands <custom-integrands>`.
"""


class PathIntegrand(ABC):
    """The base class of integrands: a quantity evaluated at each point of the path.

    A subclass names the variables it reads in ``requires``, a tuple of
    names from ``INTEGRAND_VARIABLES`` (plus ``reactant_energy`` and
    ``product_energy`` in the TS loss), and implements ``evaluate``.
    popcornn computes those variables from the path and passes only them; an integrand never reads the path itself. The
    constructor's arguments come from ``path_integrand_kwargs``, or from a
    TS loss's ``kwargs``. See :ref:`Custom integrands <custom-integrands>` for how
    to write one, and the variables' shapes and units.
    """

    requires: tuple[str, ...] = ()

    @abstractmethod
    def evaluate(self, variables: dict) -> torch.Tensor:
        """Return the integrand's value at each of the ``N`` points.

        Parameters
        ----------
        variables : dict of str to torch.Tensor
            The variables named in ``requires``, each with ``N`` rows.

        Returns
        -------
        torch.Tensor
            Shape ``[N, 1]``. Each row may depend only on its own row of the
            variables, and the result must keep its autograd graph so that
            its gradient can move the path.
        """
        ...


class Geodesic(PathIntegrand):
    r"""The geodesic integrand, :math:`\lVert \mathbf{F}^{(k)} \cdot \mathbf{v} \rVert_2`.

    For each of the ``K`` energy terms :math:`k` of a decomposed potential, the
    projection of its force :math:`\mathbf{F}^{(k)}` on the velocity
    :math:`\mathbf{v} = dx/dt` is taken, and the Euclidean norm over the ``K``
    projections is returned. With the ``repel`` potential, whose terms are
    pairs of atoms, this is the geodesic interpolation of Zhu, Thompson and
    Martínez, 2019, *J. Chem. Phys.* 150, 164103,
    `doi:10.1063/1.5090303 <https://doi.org/10.1063/1.5090303>`__, in the form
    of Hegazy et al., 2026,
    `arXiv:2611.22272 <https://arxiv.org/abs/2611.22272>`__, Sec. 4.1.3, Eq. 7
    (derived in Supplementary Note B.4). It is used in a first stage to
    remove atom clashes, and needs a potential that provides
    ``forces_decomposed``.
    """

    requires = ("forces_decomposed", "velocities")

    def evaluate(self, variables):
        projection = torch.einsum(
            "bki,bi->bk",
            variables["forces_decomposed"],
            variables["velocities"],
        )
        return torch.linalg.norm(projection, dim=-1, keepdim=True)


class VRE(PathIntegrand):
    r"""The variational reaction energy (VRE) integrand, :math:`\lVert \mathbf{F} \rVert \lVert \mathbf{v} \rVert`.

    The product of the force's and the velocity's Euclidean norms, in eV per
    unit ``t`` for atomic systems. Minimizing its integral gives a
    minimum-energy path (MEP). VRE is due to Crehuet and Bofill, 2005,
    *J. Chem. Phys.* 122, 234105,
    `doi:10.1063/1.1927521 <https://doi.org/10.1063/1.1927521>`__; popcornn
    uses it as a path-integral loss in the form of Hegazy et al., 2026,
    `arXiv:2611.22272 <https://arxiv.org/abs/2611.22272>`__, Sec. 2.1, Eq. 3.
    """

    requires = ("forces", "velocities")

    def evaluate(self, variables):
        F = torch.linalg.norm(variables["forces"], dim=-1, keepdim=True)
        V = torch.linalg.norm(variables["velocities"], dim=-1, keepdim=True)
        return F * V


class pVRE(PathIntegrand):
    r"""The projected VRE (pVRE) integrand, :math:`|\mathbf{v} \cdot \mathbf{F}|`.

    The absolute value of the force's projection on the velocity, which is
    :math:`|dE/dt|`, in eV per unit ``t`` for atomic systems. Its integral is the
    sum of the climbs and descents in energy along the path, so minimizing
    it targets the path over the lowest barrier, and so the TS. pVRE is due
    to Birkholz and Schlegel, 2015, *J. Chem. Phys.* 143, 244101,
    `doi:10.1063/1.4937764 <https://doi.org/10.1063/1.4937764>`__; popcornn
    uses it as a path-integral loss in the form of Hegazy et al., 2026,
    `arXiv:2611.22272 <https://arxiv.org/abs/2611.22272>`__, Sec. 2.1, Eq. 4.

    The slope of :math:`|s|` with respect to :math:`s = \mathbf{v} \cdot \mathbf{F}` is
    :math:`\pm 1`, so, unlike ``pvre_squared``, the integrand's response does not
    fade as :math:`s \to 0`; the total gradient of the loss still goes to zero
    with the force at the TS as the path converges. The slope jumps from
    :math:`-1` to :math:`+1` wherever :math:`s` changes sign, a corner that makes the
    adaptive quadrature refine around those points. See
    :ref:`Loss functions <loss-functions>` for the smooth variants, which are not
    recommended.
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
    r"""The norm of the coordinate-wise product, :math:`\lVert \mathbf{v} \odot \mathbf{F} \rVert_2`.

    Each coordinate of the velocity is multiplied by the same coordinate of
    the force, and the Euclidean norm of the ``D`` products is returned.
    """

    requires = ("forces", "velocities")

    def evaluate(self, variables):
        return torch.linalg.norm(
            variables["velocities"] * variables["forces"],
            dim=-1,
            keepdim=True,
        )


class pVRESquared(PathIntegrand):
    r"""The squared pVRE integrand, :math:`(\mathbf{v} \cdot \mathbf{F})^2`.

    Zero exactly where ``pvre`` is (where the force is perpendicular to the
    path), but without its corner where :math:`s = \mathbf{v} \cdot \mathbf{F}`
    changes sign: the gradient of :math:`|s|` jumps there, while that of :math:`s^2`,
    proportional to :math:`s`, is continuous, so the adaptive quadrature does not
    have to refine around those points. Its slope :math:`2s` fades as :math:`s \to 0`,
    so progress slows near the end.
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
    r"""The Huber loss of :math:`s = \mathbf{v} \cdot \mathbf{F}`.

    .. math::

       \ell = \begin{cases} \tfrac{1}{2} s^2 & |s| \le \delta, \\
       \delta\,\big(|s| - \tfrac{1}{2}\delta\big) & \text{otherwise.} \end{cases}

    The Huber loss is quadratic near zero and linear beyond :math:`\delta`. Its
    slope is continuous at :math:`|s| = \delta`, so the adaptive quadrature does
    not keep refining around sign changes of :math:`s` as with ``pvre``, while beyond
    :math:`\delta` its slope stays at :math:`\pm\delta`, so large values of :math:`|s|` do not
    dominate the gradient as in ``pvre_squared``, whose slope :math:`2s` grows
    with :math:`|s|`. As :math:`\delta \to \infty` it becomes half of
    ``pvre_squared``, and as :math:`\delta \to 0` it becomes :math:`\delta` times
    ``pvre``. Its curvature still jumps at :math:`|s| = \delta`;
    ``pvre_pseudo_huber`` is smooth there.
    """

    requires = ("forces", "velocities")

    def __init__(self, delta=1.0):
        """Store ``delta``.

        Parameters
        ----------
        delta : float, default 1.0
            Where the loss turns from quadratic to linear, in the units of
            :math:`s` (eV per unit ``t`` for atomic systems).

        Raises
        ------
        ValueError
            If ``delta`` is not positive.
        """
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
    r"""The pseudo-Huber loss of :math:`s = \mathbf{v} \cdot \mathbf{F}`.

    .. math::

       \ell = \delta^2\big(\sqrt{1 + (s/\delta)^2} - 1\big)

    A smooth form of ``pvre_huber``, with the same limits: :math:`s^2/2` as
    :math:`\delta \to \infty` and :math:`\delta |s|` as :math:`\delta \to 0`. Its derivative
    :math:`s / \sqrt{1 + (s/\delta)^2}` is smooth and bounded by :math:`\delta`, so the
    adaptive quadrature has no corner to refine around. Not recommended: no
    convergence ``threshold`` for it is validated, and popcornn's own
    estimate of one (Eq. 5 of
    :ref:`A smooth alternative <a-smooth-alternative-pvre_pseudo_huber>`) does not
    hold at the default :math:`\delta`: in the developers' test on a converged
    Müller–Brown path, the gradient was 31 times the size that the estimate
    assumes, and nearly perpendicular to it. No example configuration uses
    it.
    """

    requires = ("forces", "velocities")

    def __init__(self, delta=1.0):
        """Store ``delta``.

        Parameters
        ----------
        delta : float, default 1.0
            The value of :math:`|s|` around which the loss turns from quadratic to
            linear, in the units of :math:`s` (eV per unit ``t`` for atomic
            systems).

        Raises
        ------
        ValueError
            If ``delta`` is not positive.
        """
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
    """The potential energy :math:`E` (eV for atomic systems).

    As a path integrand it lowers the average energy along the path: its
    integral over ``t`` from 0 to 1 is the energy averaged over ``t``. As a
    TS loss or a TS region loss it lowers the energy at or around the TS.
    """

    requires = ("energies",)

    def evaluate(self, variables):
        return variables["energies"]


class VREError(PathIntegrand):
    r"""The variational error, ``vre`` minus ``pvre``.

    .. math::

       \ell = \lVert \mathbf{F} \rVert \lVert \mathbf{v} \rVert - |\mathbf{v} \cdot \mathbf{F}|

    Zero wherever the force is parallel or antiparallel to the path, and
    positive otherwise (Hegazy et al., 2026,
    `arXiv:2611.22272 <https://arxiv.org/abs/2611.22272>`__, Supplementary
    Note B.3, Eq. B40). Every path that follows the force, toward any
    stationary point, makes it zero, so it does not select the right TS on
    its own.
    """

    requires = ("forces", "velocities")

    def __init__(self):
        self._pvre = pVRE()
        self._vre = VRE()

    def evaluate(self, variables):
        return self._vre.evaluate(variables) - self._pvre.evaluate(variables)


class ForceMagnitude(PathIntegrand):
    r"""The Euclidean norm of the force over all coordinates, :math:`\lVert \mathbf{F} \rVert_2`.

    In eV/Å for atomic systems.

    Useful as a TS loss or a TS region loss: it lowers the force at or
    around the TS, which is zero at a saddle point.
    """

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
    "F_mag": ForceMagnitude,
}
"""Every integrand class by its name in a config: the built-in ones and those added with ``register_integrand``."""
BUILTIN_INTEGRANDS = frozenset(PATH_INTEGRANDS)
"""The names of the built-in integrands, which ``register_integrand`` cannot replace."""


def register_integrand(name: str, integrand_class: type[PathIntegrand]) -> None:
    r"""Make a user-defined integrand usable by name.

    After registration, ``name`` works in ``path_integrand_names`` and in the
    ``names`` of the ``ts_time_loss`` and ``ts_region_loss`` settings, with
    constructor arguments in ``path_integrand_kwargs`` or ``kwargs``. Call
    it before building the ``PathIntegrator`` or ``PathOptimizer`` that uses
    the name, since names are looked up then (with ``Popcornn``, before
    ``optimize_path``). Registering a user name again
    replaces the earlier class and logs a warning, so that rerunning a
    notebook cell works. See :ref:`Custom integrands <custom-integrands>`.

    Parameters
    ----------
    name : str
        The integrand's name. It cannot be a built-in name
        (``BUILTIN_INTEGRANDS``).
    integrand_class : type
        A subclass of ``PathIntegrand`` (the class itself, not an
        instance).

    Raises
    ------
    TypeError
        If ``name`` is not a str, or ``integrand_class`` is not a subclass of
        ``PathIntegrand``.
    ValueError
        If ``name`` is a built-in integrand's name.

    Examples
    --------
    An integrand that adds the path's speed :math:`\lVert dx/dt \rVert`, used
    next to ``pvre``:

    >>> import torch
    >>> from popcornn.tools import PathIntegrand, PathIntegrator, register_integrand
    >>> class Speed(PathIntegrand):
    ...     requires = ("velocities",)
    ...     def evaluate(self, variables):
    ...         return torch.linalg.norm(variables["velocities"], dim=-1, keepdim=True)
    >>> register_integrand("speed", Speed)
    >>> integrator = PathIntegrator(
    ...     path_integrand_names=["pvre", "speed"], path_integrand_scales=[1.0, 0.1]
    ... )
    >>> [term.name for term in integrator.terms]
    ['pvre', 'speed']
    """
    _register(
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
    """One weighted integrand of a sum: its name, the integrand and its weight.

    Parameters
    ----------
    name : str
        The integrand's name in ``PATH_INTEGRANDS``.
    integrand : PathIntegrand
        The integrand, built with its constructor arguments.
    scale : ScheduledValue
        The weight; its ``value`` is the weight at the current optimizer
        step, constant unless the term has a scheduler.
    """

    name: str
    integrand: PathIntegrand
    scale: ScheduledValue


def build_integrand_terms(
    names, scales=None, kwargs=None, extra_variables=(), schedulers=None
) -> list[IntegrandTerm]:
    """Build the weighted integrands of a sum from their names.

    Looks each name up in ``PATH_INTEGRANDS``, builds the integrand with its
    constructor arguments, checks the variables it requires, and pairs it
    with its weight.

    Parameters
    ----------
    names : str or list of str
        The integrands' names: built-in names or names added with
        ``register_integrand``. Each name may appear once.
    scales : float, list of float, torch.Tensor, or None, optional
        The starting weight of each name; None gives all 1.
    kwargs : dict or None, optional
        Constructor arguments per name, for example
        ``{"pvre_huber": {"delta": 0.5}}``. A name without an entry is built
        with no arguments.
    extra_variables : tuple of str, default ()
        Variables the caller provides beyond ``INTEGRAND_VARIABLES``, such
        as the TS loss's ``reactant_energy`` and ``product_energy``.
    schedulers : dict or None, optional
        A scheduler of the weight per name (see
        :func:`~popcornn.tools.scheduler.build_scheduler`),
        which starts from the name's scale. A name without an entry keeps
        its weight constant.

    Returns
    -------
    list of IntegrandTerm
        One term per name, in the order of ``names``.

    Raises
    ------
    ValueError
        If ``names`` is empty or None, a name is unknown or repeated, the
        number of scales differs from the number of names, ``kwargs`` or
        ``schedulers`` has a key that is not in ``names``, a scheduler is
        rejected, an integrand's ``requires`` is a string instead of a tuple,
        or an integrand requires a variable outside ``INTEGRAND_VARIABLES``
        and ``extra_variables``.
    TypeError
        If an integrand's constructor does not take an argument given for
        it in ``kwargs`` (for example ``{"pvre": {"delta": 1.0}}``).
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
        # the one evaluate_integrand_sum reads. A common slip is
        # requires = ("positions"), which is a string, not a tuple.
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


def _resolve_variables(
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
    """Return the path quantities that the integrands need at ``eval_time``.

    The keyword arguments are values computed earlier, at ``time``. If
    ``time`` matches ``eval_time`` (to 1e-10), those values are reused and
    only the missing required ones are computed; otherwise all are dropped
    and the path is evaluated again at ``eval_time``. Required velocities
    are recomputed whenever the path is evaluated, even if they were given,
    since they come from the same ``path(...)`` call as the other missing
    values. Values that are not required are still returned if they were
    given for the same times. No caller in popcornn passes earlier values
    at present (``evaluate_integrand_sum``'s ``cache`` is always None).

    Parameters
    ----------
    eval_time : torch.Tensor
        The values of ``t``, shape ``[N, 1]``.
    path : BasePath
        The path, with its potential set.
    requires : iterable of str
        The names of the variables needed. Names outside
        ``INTEGRAND_VARIABLES`` (the TS loss's ``reactant_energy`` and
        ``product_energy``, which ``evaluate_integrand_sum`` adds itself)
        are ignored.
    time : torch.Tensor or None, optional
        The values of ``t`` at which the values below were computed.
    positions, velocities, energies : torch.Tensor or None, optional
        Values computed earlier at ``time``, as an earlier call returns
        them.
    energies_decomposed, forces, forces_decomposed : torch.Tensor or None, optional
        As above.

    Returns
    -------
    dict of str to torch.Tensor or None
        Every name of ``INTEGRAND_VARIABLES``; a variable that was neither
        required nor given is None.
    """
    requires = set(requires)

    time_match = (
        time is not None
        and time.shape == eval_time.shape
        and torch.allclose(time, eval_time, atol=1e-10)
    )
    if not time_match:
        # Values computed at other times do not apply: every variable comes
        # from the path at eval_time.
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
    r"""The ``"sine"`` integration envelope, :math:`e(s) = (1 - \cos \pi s)/2`.

    Smooth at the midpoint of the integral, where its slope is zero at
    :math:`s = 1`.

    Parameters
    ----------
    s : torch.Tensor
        Values in [0, 1].

    Returns
    -------
    torch.Tensor
        :math:`e(s)`, of the shape of ``s``.
    """
    return (1 - torch.cos(torch.pi * s)) / 2


def poly_envelope(s, order=1.0):
    """The ``"poly"`` integration envelope, :math:`e(s) = s^p` with ``order`` :math:`p > 0`.

    It has a corner at the midpoint of the integral (its slope at :math:`s = 1`
    is :math:`p`, and the weight is mirrored there), which costs the adaptive
    quadrature extra refinement.

    Parameters
    ----------
    s : torch.Tensor
        Values in [0, 1].
    order : float, default 1.0
        The power :math:`p`.

    Returns
    -------
    torch.Tensor
        :math:`e(s)`, of the shape of ``s``.

    Raises
    ------
    ValueError
        If ``order`` is not positive.
    """
    if order <= 0:
        raise ValueError(f"integration_envelope.order must be > 0; it is {order}.")
    return s**order


def gauss_envelope(s, variance):
    r"""The ``"gauss"`` integration envelope, a Gaussian about the midpoint that is 0 at :math:`s = 0`.

    .. math::

       e(s) = \exp\!\big(-16 (1 - s)^2/\sigma\big) - (1 - s)\exp(-16/\sigma),

    with :math:`\sigma` the ``variance``. The linear term makes it 0 at :math:`s = 0`,
    and leaves a corner of size :math:`\exp(-16/\sigma)` at the midpoint.

    Parameters
    ----------
    s : torch.Tensor
        Values in [0, 1].
    variance : float
        :math:`\sigma > 0`, a width parameter, not the Gaussian's variance: the
        variance in :math:`s` is :math:`\sigma/32`, since
        :math:`\exp(-16 (1 - s)^2/\sigma) = \exp\!\big(-(1 - s)^2/(2 \sigma/32)\big)`.

    Returns
    -------
    torch.Tensor
        :math:`e(s)`, of the shape of ``s``.

    Raises
    ------
    ValueError
        If ``variance`` is not positive.
    """
    if variance <= 0:
        raise ValueError(
            f"integration_envelope.variance must be > 0; it is {variance}."
        )
    return torch.exp(-16 * (1 - s) ** 2 / variance) - (1 - s) * math.exp(-16 / variance)


def sine_gauss_envelope(s, variance):
    """The ``"sine_gauss"`` integration envelope, ``sine_envelope`` times ``gauss_envelope``.

    Parameters
    ----------
    s : torch.Tensor
        Values in [0, 1].
    variance : float
        The ``variance`` of ``gauss_envelope``, > 0.

    Returns
    -------
    torch.Tensor
        :math:`e(s)`, of the shape of ``s``.

    Raises
    ------
    ValueError
        If ``variance`` is not positive.
    """
    return sine_envelope(s) * gauss_envelope(s, variance)


INTEGRATION_ENVELOPES = {
    "sine": sine_envelope,
    "poly": poly_envelope,
    "gauss": gauss_envelope,
    "sine_gauss": sine_gauss_envelope,
}
"""The integration envelope functions by name, including those added with ``register_integration_envelope``.

Each is a function ``e(s, <parameter>=<default>, ...)`` of ``s`` in [0, 1],
with ``e(0) = 0`` and ``e(1) = 1``. Its arguments after ``s`` are its
parameters, which can be scheduled; one without a default is required.
"""
BUILTIN_INTEGRATION_ENVELOPES = frozenset(INTEGRATION_ENVELOPES)
"""The names of the built-in envelopes, which ``register_integration_envelope`` cannot replace."""
# The names an envelope parameter cannot have: IntegrationEnvelope's own
# arguments.
_RESERVED_PARAMETERS = frozenset({"name", "strength", "schedulers"})


def register_integration_envelope(name: str, envelope) -> None:
    r"""Make a user-defined integration envelope usable by name.

    After registration, ``name`` works as the ``name`` of
    ``integration_envelope`` in ``integrator_params``. Call it before
    building the ``PathIntegrator`` that uses the name, since names are
    looked up then (with ``Popcornn``, before ``optimize_path``).
    Registering a user name again replaces the
    earlier function and logs a warning. See :ref:`Custom envelopes <custom-envelopes>`.

    Parameters
    ----------
    name : str
        The envelope's name. It cannot be a built-in name
        (``BUILTIN_INTEGRATION_ENVELOPES``).
    envelope : function
        ``e(s, <parameter>=<default>, ...)``: a Python function of the tensor
        ``s`` in [0, 1], with ``e(0) = 0`` and ``e(1) = 1``, that returns a
        tensor of the shape of ``s``. Its arguments after ``s`` are its
        parameters: each is set in ``integration_envelope`` by name, can be
        scheduled, and is required unless it has a default. A parameter
        cannot be named ``name``, ``strength`` or ``schedulers``, and there
        can be no ``*args`` or ``**kwargs``. To reject a parameter value,
        raise ``ValueError``. ``IntegrationEnvelope`` checks the shape,
        ``e(0) = 0`` and ``e(1) = 1`` whenever it is built or evaluated.

    Raises
    ------
    TypeError
        If ``name`` is not a str, or ``envelope`` is not such a function.
    ValueError
        If ``name`` is a built-in envelope's name.

    Examples
    --------
    A smoothstep envelope with a ``sharpness`` parameter. The weight is 1 at
    the ends of the integral and :math:`1/(1 + \lambda)` at its midpoint, with
    :math:`\lambda` the ``strength``:

    >>> import torch
    >>> from popcornn.tools import register_integration_envelope
    >>> from popcornn.tools.integrand import IntegrationEnvelope
    >>> def smoothstep(s, sharpness=1.0):
    ...     if sharpness <= 0:
    ...         raise ValueError(f"sharpness must be > 0; it is {sharpness}.")
    ...     return (3 * s**2 - 2 * s**3) ** sharpness
    >>> register_integration_envelope("smoothstep", smoothstep)
    >>> envelope = IntegrationEnvelope(name="smoothstep", strength=100.0, sharpness=2.0)
    >>> w = envelope(torch.tensor([[0.0], [0.5], [1.0]]), t_init=0.0, t_final=1.0)
    >>> [round(value, 4) for value in w.flatten().tolist()]
    [1.0, 0.0099, 1.0]
    """
    arguments = (
        list(inspect.signature(envelope).parameters.values())
        if inspect.isfunction(envelope)
        else []
    )
    # s is passed by position and the parameters by name, so *args and
    # **kwargs could never be set.
    named = (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    _register(
        INTEGRATION_ENVELOPES,
        BUILTIN_INTEGRATION_ENVELOPES,
        name,
        envelope,
        valid=bool(arguments)
        and arguments[0].kind
        in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        and all(argument.kind in named for argument in arguments[1:])
        and not _RESERVED_PARAMETERS & {argument.name for argument in arguments[1:]},
        expected="envelope must be a Python function e(s, ...) whose other "
        "arguments are its parameters, named (no *args or **kwargs) and none "
        "named name, strength or schedulers",
        caller="register_integration_envelope",
        kind="integration envelope",
        logger=logger,
    )


class IntegrationEnvelope:
    r"""An integration envelope: a weight on the path integral that depends on ``t``.

    The path integral becomes :math:`\int_{t_0}^{t_1} w(t)\, L(t)\, dt` with

    .. math::

       w(t) = \frac{1}{1 + \lambda\, e(s)}, \qquad
       s = 1 - \frac{|t - t_m|}{(t_1 - t_0)/2}, \qquad
       t_m = \frac{t_0 + t_1}{2},

    where :math:`t_0, t_1` are the integration bounds, :math:`\lambda` is ``strength``,
    and :math:`s` runs from 0 at the bounds to 1 at their midpoint :math:`t_m`. The
    envelope function :math:`e` is 0 at :math:`s = 0` and 1 at :math:`s = 1`, so :math:`w` is 1 at
    the bounds and :math:`1/(1 + \lambda)` at :math:`t_m`: the path's ends are weighted
    more than its middle, and scheduling ``strength`` to 0 ends with every
    ``t`` weighted evenly. This is the growing-string-like curriculum
    (a schedule that changes what the loss emphasizes during optimization)
    of Hegazy et al., 2026, `arXiv:2611.22272 <https://arxiv.org/abs/2611.22272>`__,
    Supplementary Note D; the formula for :math:`w` is popcornn's own. The
    envelope functions are those of ``INTEGRATION_ENVELOPES``:
    ``sine_envelope``, ``poly_envelope`` (``order``), ``gauss_envelope``
    and ``sine_gauss_envelope`` (``variance``), and any added with
    ``register_integration_envelope``. See
    :ref:`Integration envelope <integration-envelope>`.

    The weight depends on :math:`t` alone, so the gradient of the weighted
    integral is :math:`\int w(t)\, \partial L/\partial\theta\, dt`. It weights
    only the path integral, not the TS losses.
    """

    def __init__(self, name, strength, schedulers=None, **parameters):
        r"""Look up the envelope function and check its settings.

        Parameters
        ----------
        name : str
            The envelope's name in ``INTEGRATION_ENVELOPES``.
        strength : float
            :math:`\lambda \geq 0`, the starting value; schedule it to 0 to end
            with an even weight. Required.
        schedulers : dict, optional
            Schedulers of ``strength`` or of the envelope's parameters,
            keyed by parameter (see :ref:`Schedulers <schedulers>`); each starts
            from the parameter's value.
        **parameters
            The envelope's parameters by name, for example ``order`` or
            ``variance``; one with a default in the envelope's function may
            be left out.

        Raises
        ------
        ValueError
            If ``name`` is unknown, a parameter is given to an envelope that
            does not use it or a required one is missing, a scheduler names
            a parameter the envelope does not use, or the starting values
            are invalid: ``strength`` below 0, or an envelope that rejects its
            parameters, returns a tensor of another shape than ``s``, or is
            not 0 at ``s = 0`` and 1 at ``s = 1``.
        TypeError
            If ``strength`` or ``name`` is missing, or a starting value is
            not a number (see
            :class:`~popcornn.tools.scheduler.ScheduledValue`).
        """
        if name not in INTEGRATION_ENVELOPES:
            raise ValueError(
                f"integration_envelope.name must be one of "
                f"{sorted(INTEGRATION_ENVELOPES)}; got {name!r}."
            )
        self.name = name
        self.function = INTEGRATION_ENVELOPES[name]
        # The envelope's parameters: its arguments after s, with defaults.
        defaults = {
            argument.name: argument.default
            for argument in list(inspect.signature(self.function).parameters.values())[
                1:
            ]
        }
        for parameter in parameters:
            if parameter not in defaults:
                raise ValueError(
                    f"The {name!r} integration envelope does not use {parameter}."
                )
        values = {
            parameter: parameters.get(parameter, default)
            for parameter, default in defaults.items()
        }
        for parameter, value in values.items():
            if value is inspect.Parameter.empty:
                raise ValueError(
                    f"The {name!r} integration envelope needs {parameter}."
                )
        schedulers = schedulers or {}
        # The scheduled parameters: strength and the envelope's own.
        self.settings = {
            parameter: ScheduledValue(value, schedulers.get(parameter))
            for parameter, value in {"strength": strength, **values}.items()
        }
        stray = set(schedulers) - set(self.settings)
        if stray:
            raise ValueError(
                f"integration_envelope.schedulers has keys {sorted(stray)}, which "
                f"are not parameters of the {name!r} envelope: {list(self.settings)}."
            )
        self._check_settings()

    def _check_settings(self) -> tuple[float, dict[str, float]]:
        """Check the current, possibly scheduled, values and return them.

        Returns
        -------
        tuple of (float, dict)
            ``strength`` and the envelope's other parameters by name.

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
                f"integration_envelope.strength must be >= 0; it is {strength} "
                "(scheduled values included)."
            )
        # s = 0 and s = 1, of shape [N, 1] like the s of __call__, where an
        # envelope that returns another shape would broadcast w(t) L(t) to
        # [N, N].
        s = torch.tensor([[0.0], [1.0]], dtype=torch.float64)
        ends = self.function(s, **parameters)
        if not (
            isinstance(ends, torch.Tensor)
            and ends.shape == s.shape
            and torch.allclose(ends.to(s.dtype), s, rtol=0.0, atol=1e-10)
        ):
            raise ValueError(
                f"The {self.name!r} integration envelope must return a tensor of "
                f"the shape of s, 0 at s = 0 and 1 at s = 1; at s = {s.tolist()} "
                f"with {parameters} it gives {ends!r}."
            )
        return strength, parameters

    def __call__(self, time, t_init, t_final):
        """Return the weight :math:`w(t)` at ``time`` for the bounds ``t_init`` and ``t_final``.

        Parameters
        ----------
        time : torch.Tensor
            The values of ``t``, shape ``[N, 1]``.
        t_init, t_final : float or torch.Tensor
            The integration bounds.

        Returns
        -------
        torch.Tensor
            The weights, shape ``[N, 1]``.

        Raises
        ------
        ValueError
            If ``strength`` is below 0, or the envelope rejects its
            parameters, does not return a tensor of the shape of ``s``, or is
            not 0 at ``s = 0`` and 1 at ``s = 1`` (to 1e-10).
        """
        strength, parameters = self._check_settings()
        s = 1 - (time - (t_init + t_final) / 2).abs() / ((t_final - t_init) / 2)
        # Rounding can put s slightly below 0 at a bound (the Clenshaw-Curtis
        # and Runge-Kutta methods evaluate panel ends), where s ** order is
        # NaN for a non-integer order.
        s = s.clamp(0.0, 1.0)
        return 1 / (1 + strength * self.function(s, **parameters))


# TODO: A sum of integrands could be a class that holds the terms and does what
# this function does (resolve the variables once, check each term's shape,
# apply the weights and the envelope). Its callers are PathIntegrator and the
# TS losses.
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
    r"""Return the weighted sum of the terms at ``eval_time``, and the path quantities used.

    The sum is :math:`w(t) \sum_i c_i\, \ell_i(t)`, with :math:`c_i` the current weight
    of term :math:`i` and :math:`w` the optional ``weight``. The path quantities are
    computed once for all terms, and each term's
    ``evaluate`` receives only the variables in its ``requires``, so
    reading an undeclared variable raises ``KeyError``.

    Parameters
    ----------
    terms : list of IntegrandTerm
        The weighted integrands.
    eval_time : torch.Tensor
        The values of ``t``, shape ``[N, 1]``.
    path : BasePath
        The path, with its potential set.
    cache : dict, optional
        Path quantities from an earlier call, reused if they were computed
        at the same ``t``.
    also_resolve : iterable of str, optional
        Variables to compute even if no term requires them.
        ``PathIntegrator`` asks for the energies, forces and velocities for
        the TS search.
    extra_variables : dict, optional
        Variables beyond ``INTEGRAND_VARIABLES``, added to the computed ones
        (the TS loss's ``reactant_energy`` and ``product_energy``).
    weight : callable, optional
        :math:`w(t)`: a function of ``eval_time`` that returns ``[N, 1]`` weights
        (the path integral's ``IntegrationEnvelope``). None weights every
        ``t`` by 1.

    Returns
    -------
    loss : torch.Tensor
        The weighted sum, shape ``[N, 1]``, with its autograd graph.
    variables : dict
        The path quantities used, which can be passed as ``cache`` to a
        later call at the same ``t``.

    Raises
    ------
    ValueError
        If a term's output is not of shape ``[N, 1]``.
    """
    requires = {r for term in terms for r in term.integrand.requires}
    requires |= set(also_resolve)
    variables = _resolve_variables(eval_time, path, requires, **(cache or {}))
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
