r"""The base class of the path losses, their registry, and the base of the TS losses.

A path loss is a quantity evaluated at each point of the path whose integral
over the path parameter ``t`` is the loss of a stage, for example
:math:`|\mathbf{F} \cdot \mathbf{v}|` (``pvre``). ``PathLoss`` is the base class of
every one: a subclass computes its value from a dict of path quantities (the
variables of ``LOSS_VARIABLES``) and never reads the path itself. ``LOSSES``
holds the path losses by name; ``register_loss`` adds a user's own, and
registers the built-in ones too (see
:ref:`Custom losses <custom-losses>`).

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

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

from popcornn.tools.registry import _register_by_decorator

if TYPE_CHECKING:
    import torch

    from popcornn.integrator import PathIntegrator, SamplesCache
    from popcornn.paths.base_path import BasePath

logger = logging.getLogger(__name__)


class PathLoss(ABC):
    """The base class of path losses: a quantity evaluated at each point of the path.

    A subclass names the variables it reads in ``requires``, a tuple of
    names from ``LOSS_VARIABLES`` (plus ``reactant_energy`` and
    ``product_energy`` in the TS loss), and implements ``evaluate``.
    popcornn computes those variables from the path and passes only them; a
    path loss never reads the path itself. The constructor's arguments come
    from ``loss_kwargs``, or from a TS loss's ``kwargs``. See
    :ref:`Custom losses <custom-losses>` for how to write one, and the
    variables' shapes and units.
    """

    requires: tuple[str, ...] = ()

    @abstractmethod
    def evaluate(self, variables: dict) -> torch.Tensor:
        """Return the loss's value at each of the ``N`` points.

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


LOSSES: dict[str, type[PathLoss]] = {}
"""Every path loss class by its name in a config: the built-in ones, each added when its module is imported, and those added with ``register_loss``."""
BUILTIN_LOSSES = {
    "geodesic": f"{__package__}.geodesic",
    "pvre": f"{__package__}.pvre",
    "pvre_mag": f"{__package__}.pvre",
    "pvre_squared": f"{__package__}.pvre",
    "pvre_huber": f"{__package__}.pvre",
    "pvre_pseudo_huber": f"{__package__}.pvre",
    "vre": f"{__package__}.vre",
    "vre_error": f"{__package__}.vre",
    "E": f"{__package__}.energy",
    "F_mag": f"{__package__}.force",
}
"""The built-in path losses, each name with the module that defines it, which ``register_loss`` cannot replace.

The losses sit several to a file, so unlike the potentials and paths, the file
does not name them: this dict does."""


def register_loss(name: str):
    r"""Make a path loss class usable by name, as a decorator.

    After registration, ``name`` works in ``loss_names`` and in the ``names``
    of the ``ts_time_loss`` and ``ts_region_loss`` settings, with
    constructor arguments in ``loss_kwargs`` or ``kwargs``. Names are
    case-sensitive. Import the file that defines the class before building the
    ``PathIntegrator`` or ``PathOptimizer`` that uses the name, since names are
    looked up then (with ``Popcornn``, before ``optimize_path``). Registering a
    user name again replaces the earlier class and logs a warning, so that
    rerunning a notebook cell works. See :ref:`Custom losses <custom-losses>`.

    Parameters
    ----------
    name : str
        The loss's name. It cannot be a built-in name (``BUILTIN_LOSSES``),
        unless the class is that built-in's own, defined in the module that
        ``BUILTIN_LOSSES`` gives for it, in ``popcornn/loss/``; this is how the
        built-in losses register themselves.

    Returns
    -------
    callable
        A decorator that registers the class it is given under ``name`` and
        returns it unchanged.

    Raises
    ------
    TypeError
        If ``name`` is not a str (also when the decorator is written without
        the name, ``@register_loss``), or the decorated class is not a
        subclass of ``PathLoss``.
    ValueError
        If ``name`` is a built-in loss's name and the class is not that
        built-in's own.

    Examples
    --------
    A loss that adds the path's speed :math:`\lVert dx/dt \rVert`, used next
    to ``pvre``:

    >>> import torch
    >>> from popcornn.loss import PathLoss, build_loss_terms, register_loss
    >>> @register_loss("speed")
    ... class Speed(PathLoss):
    ...     requires = ("velocities",)
    ...     def evaluate(self, variables):
    ...         return torch.linalg.norm(variables["velocities"], dim=-1, keepdim=True)
    >>> terms = build_loss_terms(["pvre", "speed"], scales=[1.0, 0.1])
    >>> [term.name for term in terms]
    ['pvre', 'speed']
    """
    return _register_by_decorator(
        name,
        kind="loss",
        registry=LOSSES,
        builtins=BUILTIN_LOSSES,
        valid=lambda value: isinstance(value, type) and issubclass(value, PathLoss),
        expected="the decorated class must be a subclass of PathLoss",
        logger=logger,
    )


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
        # Imported here: terms.py needs the registry of this module.
        from .terms import build_loss_terms  # noqa: PLC0415

        self.terms = build_loss_terms(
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
