r"""Weighted sums of path losses: the terms of a loss, their evaluation, and what the TS losses share.

``build_loss_terms`` turns the names, weights and arguments of a configuration
into weighted ``LossTerm`` objects, and ``evaluate_loss_sum`` computes the path
quantities that the path losses read (``LOSS_VARIABLES``) and sums the
weighted terms. The path integrator and the TS losses call them.

The TS losses, ``TSTimeLoss`` and ``TSRegionLoss``, are extra losses added to
the path integral at the TS that each optimizer step's TS search
(``path.ts_search``) finds. They are Eqs. B47 and B48 of Hegazy et al., 2026,
`arXiv:2611.22272 <https://arxiv.org/abs/2611.22272>`__, Supplementary Note
B.5, where each is written with a single path loss :math:`\ell_\mathrm{TS}`;
popcornn allows a weighted sum of path losses. ``_TSLoss`` and ``TSLossResult``
are what the two share. See
:ref:`Transition-state losses <transition-state-losses>` for how to set them.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

import torch

from popcornn.optimization.scheduler import ScheduledValue
from popcornn.tools.registry import _call_with_config, _lookup

from .base_loss import BUILTIN_LOSSES, LOSSES, BaseLoss

if TYPE_CHECKING:
    from popcornn.integrator import PathIntegrator, SamplesCache
    from popcornn.path.base_path import BasePath

# _resolve_variables returns exactly these keys.
LOSS_VARIABLES = (
    "time",
    "positions",
    "velocities",
    "energies",
    "energies_decomposed",
    "forces",
    "forces_decomposed",
)
"""The names of the path quantities a loss can list in ``requires``.

For ``N`` values of ``t``, their shapes are: ``time`` ``[N, 1]``;
``positions``, ``velocities`` (``dx/dt``) and ``forces`` ``[N, D]``;
``energies`` ``[N, 1]``; ``energies_decomposed`` ``[N, K]``; and
``forces_decomposed`` ``[N, K, D]``. The TS loss also provides
``reactant_energy`` and ``product_energy``. Units, and where each variable
is available, are in the variables table of
:ref:`Custom losses <custom-losses>`.
"""
# The four that come from the potential; evaluate_loss_sum checks that a loss
# that reads one can be differentiated through it.
_POTENTIAL_VARIABLES = LOSS_VARIABLES[3:]


@dataclass
class LossTerm:
    """One weighted loss of a sum: its name, the loss and its weight.

    Parameters
    ----------
    name : str
        The loss's name in ``LOSSES``.
    loss : BaseLoss
        The loss, built with its constructor arguments.
    scale : ScheduledValue
        The weight; its ``value`` is the weight at the current optimizer
        step, constant unless the term has a scheduler.
    """

    name: str
    loss: BaseLoss
    scale: ScheduledValue


def build_loss_terms(
    names,
    scales=None,
    kwargs=None,
    extra_variables=(),
    schedulers=None,
    where=("kwargs", "schedulers"),
) -> list[LossTerm]:
    """Build the weighted losses of a sum from their names.

    Looks each name up in ``LOSSES``, builds the loss with its
    constructor arguments, checks the variables it requires, and pairs it
    with its weight.

    Parameters
    ----------
    names : str or list of str
        The losses' names: built-in names or names added with
        ``register_loss``. Each name may appear once.
    scales : float, list of float, torch.Tensor, or None, optional
        The starting weight of each name; None gives all 1.
    kwargs : dict or None, optional
        Constructor arguments per name, for example
        ``{"pvre_huber": {"delta": 0.5}}``, keyed by name in any case. A name
        without an entry is built with no arguments.
    extra_variables : tuple of str, default ()
        Variables the caller provides beyond ``LOSS_VARIABLES``, such
        as the TS loss's ``reactant_energy`` and ``product_energy``.
    schedulers : dict or None, optional
        A scheduler of the weight per name (see
        :func:`~popcornn.optimization.build_scheduler`),
        which starts from the name's scale. A name without an entry keeps
        its weight constant.
    where : tuple of str, default ("kwargs", "schedulers")
        Where ``kwargs`` and ``schedulers`` sit in the user's configuration,
        for the error messages: ``PathIntegrator`` gives
        ``integrator_params.loss_kwargs`` and
        ``integrator_params.loss_schedulers``.

    Returns
    -------
    list of LossTerm
        One term per name, in the order of ``names``.

    Raises
    ------
    ValueError
        If ``names`` is empty or None, a name is unknown or repeated, the
        number of scales differs from the number of names, ``kwargs`` or
        ``schedulers`` has a key that is not in ``names`` or two keys that
        differ only in case, a scheduler is
        rejected, a loss's ``requires`` is a string instead of a tuple,
        or a loss requires a variable outside ``LOSS_VARIABLES``
        and ``extra_variables``.
    TypeError
        If a loss's constructor does not take an argument given for
        it in ``kwargs`` (for example ``{"pvre": {"delta": 1.0}}``), or lacks
        a required one; the message names its place in ``where``.
    """
    if names is None or (isinstance(names, (list, tuple)) and len(names) == 0):
        raise ValueError("Must supply at least one path loss name.")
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
            f"Number of path loss names ({len(names)}) does not match "
            f"number of scales ({len(scales)})."
        )

    # Names are case-insensitive, so the keys of kwargs and schedulers are
    # matched to the names without regard to case; the terms keep the spelling
    # of ``names``.
    folded = {}
    for label, place, per_term in (
        ("kwargs", where[0], kwargs or {}),
        ("schedulers", where[1], schedulers or {}),
    ):
        folded[label] = {key.lower(): value for key, value in per_term.items()}
        if len(folded[label]) != len(per_term):
            raise ValueError(
                f"{place} has two keys that differ only in case: {sorted(per_term)}."
            )
        stray = set(folded[label]) - {str(name).lower() for name in names}
        if stray:
            raise ValueError(
                f"{place} has keys that are not in the loss names: {sorted(stray)}; "
                f"the names are {list(names)}. Each key must be one of the names."
            )

    available = (*LOSS_VARIABLES, *extra_variables)
    seen: set[str] = set()
    terms: list[LossTerm] = []
    for name, scale in zip(names, scales, strict=True):
        loss_class = _lookup(LOSSES, BUILTIN_LOSSES, name, "loss")
        key = name.lower()
        if key in seen:
            raise ValueError(f"Cannot use the same path loss twice: {name!r}.")
        seen.add(key)
        loss = _call_with_config(
            loss_class,
            folded["kwargs"].get(key, {}),
            f"{where[0]}.{name}",
            f"loss {name!r}",
        )
        # Check the instance's requires, which its constructor may set: it is
        # the one evaluate_loss_sum reads. A common slip is
        # requires = ("positions"), which is a string, not a tuple.
        if isinstance(loss.requires, str):
            raise ValueError(
                f"Path loss {name!r}: requires must be a tuple of variable names, "
                f"such as ({loss.requires!r},); got a string."
            )
        for variable in loss.requires:
            if variable not in available:
                raise ValueError(
                    f"Path loss {name!r} requires {variable!r}, which is not "
                    f"available here. The variables available here are "
                    f"{list(available)}; 'The variables' in the user guide's "
                    "'Extending popcornn' page says where each is available."
                )
        terms.append(
            LossTerm(
                name=name,
                loss=loss,
                scale=ScheduledValue(
                    scale, folded["schedulers"].get(key), f"{where[1]}.{name}"
                ),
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
    """Return the path quantities that the losses need at ``eval_time``.

    The keyword arguments are values computed earlier, at ``time``. If
    ``time`` matches ``eval_time`` (to 1e-10), those values are reused and
    only the missing required ones are computed; otherwise all are dropped
    and the path is evaluated again at ``eval_time``. Required velocities
    are recomputed whenever the path is evaluated, even if they were given,
    since they come from the same ``path(...)`` call as the other missing
    values. Values that are not required are still returned if they were
    given for the same times. No caller in popcornn passes earlier values
    at present (``evaluate_loss_sum``'s ``cache`` is always None).

    Parameters
    ----------
    eval_time : torch.Tensor
        The values of ``t``, shape ``[N, 1]``.
    path : BasePath
        The path, with its potential set.
    requires : iterable of str
        The names of the variables needed. Names outside
        ``LOSS_VARIABLES`` (the TS loss's ``reactant_energy`` and
        ``product_energy``, which ``evaluate_loss_sum`` adds itself)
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
        Every name of ``LOSS_VARIABLES``; a variable that was neither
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


# TODO: A sum of losses could be a class that holds the terms and does what
# this function does (resolve the variables once, check each term's shape,
# apply the weights and the envelope). Its callers are PathIntegrator and the
# TS losses.
def evaluate_loss_sum(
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
    reading an undeclared variable raises ``KeyError``, which names the loss
    and the variable.

    Parameters
    ----------
    terms : list of LossTerm
        The weighted losses.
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
        Variables beyond ``LOSS_VARIABLES``, added to the computed ones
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
        If a term's output is not of shape ``[N, 1]``; or, with autograd
        enabled and a weight that is not 0, a potential output that the term
        requires (``energies``, ``forces``, ...) does not require gradients
        (the potential detached it, or computed the forces with
        ``create_graph=False``), or the term's output is not attached to the
        autograd graph although its variables are (the loss detached it).
    KeyError
        If a term's ``evaluate`` reads a variable that is not in its
        ``requires``.
    """
    requires = {r for term in terms for r in term.loss.requires}
    requires |= set(also_resolve)
    variables = _resolve_variables(eval_time, path, requires, **(cache or {}))
    variables.update(extra_variables or {})

    expected = (eval_time.shape[0], 1)
    positions = variables["positions"]  # None if the values came from elsewhere
    total = 0
    for term in terms:
        loss = term.loss
        scale = term.scale.value
        inputs = {name: variables[name] for name in loss.requires}
        # Both checks below are about the gradient of the loss, which a term with
        # weight 0 (a monitor) does not add.
        differentiated = torch.is_grad_enabled() and scale != 0
        # A potential output that the loss reads must carry the graph to the
        # positions, or the loss would move the path along a wrong gradient. It is
        # checked here, where a loss reads it, and not where the potential returns
        # it, since the forces are also computed for the TS search, which does
        # not differentiate through them.
        for name in loss.requires:
            if (
                not differentiated
                or positions is None
                or not positions.requires_grad
                or name not in _POTENTIAL_VARIABLES
                or variables[name].requires_grad
            ):
                continue
            # Forces of an energy that is linear in the positions are constant,
            # so they carry no graph and are right as they are
            # (forces_decomposed follow energies_decomposed).
            energies = variables.get(name.replace("forces", "energies"))
            if (
                name.startswith("forces")
                and energies is not None
                and energies.requires_grad
            ):
                try:
                    gradient = torch.autograd.grad(
                        energies.sum(), positions, create_graph=True
                    )[0]
                except torch.OutOfMemoryError:
                    raise
                except RuntimeError:
                    pass  # the potential freed the graph (create_graph=False)
                else:
                    if not gradient.requires_grad:
                        continue
            raise ValueError(
                f"Potential {type(path.potential).__name__} returned {name} that do "
                f"not require gradients, but path loss {term.name!r} uses them, so "
                f"the {name} must be differentiable functions of the positions: no "
                ".detach(), .item() or numpy, and calculate_conservative_forces "
                "with create_graph=True (the default). Otherwise the loss would "
                "move the path along a wrong gradient."
            )
        try:
            value = loss.evaluate(inputs)
        except KeyError as error:
            # A variable that popcornn computes but the loss did not ask for.
            key = error.args[0] if error.args else None
            if not isinstance(key, str) or key not in variables or key in loss.requires:
                raise
            raise KeyError(
                f"Path loss {term.name!r} ({type(loss).__name__}) read the variable "
                f"{key!r}, which is not in its requires {tuple(loss.requires)}. "
                f"Add {key!r} to requires; only those variables are passed "
                "to evaluate."
            ) from error
        # Inputs that carry a graph and an output that does not: the loss cut it.
        if (
            differentiated
            and not value.requires_grad
            and any(v.requires_grad for v in inputs.values())
        ):
            raise ValueError(
                f"Path loss {term.name!r} ({type(loss).__name__}) returned a tensor "
                "that is not attached to the autograd graph, so its gradient cannot "
                "move the path. Compute the value from the entries of `variables` "
                "with torch operations only: no .detach(), .item(), torch.no_grad "
                "or numpy."
            )
        if tuple(value.shape) != expected:
            raise ValueError(
                f"Path loss {term.name!r} returned shape {tuple(value.shape)}; "
                f"path losses must return shape {expected} here, one value per time."
            )
        total = total + scale * value
    if weight is not None:
        total = total * weight(eval_time)

    return total, variables


def _path_gradient(path, outputs, params, **kwargs):
    """Return ``torch.autograd.grad(outputs, params, **kwargs)``, or raise ``ValueError`` naming the path's parameters that ``get_positions`` does not use.

    The path integrator and the TS loss both differentiate a loss with respect
    to the path's trainable parameters ``params``. Torch's own error for a
    parameter that the loss does not depend on names none, so the parameters
    are asked for with ``allow_unused=True`` and the missing ones are named
    here.
    """
    grads = torch.autograd.grad(outputs, params, allow_unused=True, **kwargs)
    unused = [g is None for g in grads]
    if any(unused):
        names = {id(p): name for name, p in path.named_parameters()}
        raise ValueError(
            f"Path {type(path).__name__}: the loss does not depend on the "
            f"parameter(s) {[names[id(p)] for p, u in zip(params, unused, strict=True) if u]}, "
            "so they get no gradient. get_positions must use every parameter "
            "the path defines (remove one that it does not use, or set "
            "requires_grad=False)."
        )
    return grads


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
    """The part the two TS losses share: a weighted sum of path losses.

    Not used directly: ``PathOptimizer`` builds a ``TSTimeLoss`` or a
    ``TSRegionLoss``.
    """

    # The variables this loss gives its path losses beyond LOSS_VARIABLES.
    EXTRA_VARIABLES: ClassVar[tuple[str, ...]] = ()
    # The key of optimizer_params that sets this loss, for error messages.
    KEY: ClassVar[str]

    def __init__(self, names, scales=None, kwargs=None, schedulers=None):
        """Build the loss's weighted path losses.

        Parameters
        ----------
        names : str or list of str
            The path losses, by their names in ``LOSSES``: built-in
            names (for example ``"E"`` or ``"F_mag"``, see
            :ref:`Loss functions <loss-functions>`) or names added with
            :func:`~popcornn.loss.register_loss`.
        scales : float or list of float, optional
            The starting weight of each name; default all 1.
        kwargs : dict, optional
            Constructor arguments per name, as the path integral's
            ``loss_kwargs``, for example
            ``{"pvre_huber": {"delta": 0.5}}``.
        schedulers : dict, optional
            A scheduler of the weight per name, as the path integral's
            ``loss_schedulers``; each starts from the name's
            scale. ``PathOptimizer`` advances them once per optimizer step,
            also on steps where the loss is skipped.

        Raises
        ------
        ValueError
            If ``build_loss_terms`` rejects the names, scales, kwargs
            or schedulers, or a path loss requires a variable this loss
            does not provide.
        """
        self.terms = build_loss_terms(
            names,
            scales,
            kwargs,
            extra_variables=self.EXTRA_VARIABLES,
            schedulers=schedulers,
            where=(
                f"optimizer_params.{self.KEY}.kwargs",
                f"optimizer_params.{self.KEY}.schedulers",
            ),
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
