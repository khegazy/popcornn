r"""The base class of the path losses, and their registry.

A path loss is a quantity evaluated at each point of the path whose integral
over the path parameter ``t`` is the loss of a stage, for example
:math:`|\mathbf{F} \cdot \mathbf{v}|` (``pvre``). ``BaseLoss`` is the base class of
every one: a subclass computes its value from a dict of path quantities (the
variables of ``LOSS_VARIABLES``) and never reads the path itself. ``LOSSES``
holds the path losses by name; ``register_loss`` adds a user's own, and
registers the built-in ones too (see
:ref:`Custom losses <custom-losses>`).
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

from popcornn.tools.registry import _register_by_decorator

if TYPE_CHECKING:
    import torch


logger = logging.getLogger(__name__)


class BaseLoss(ABC):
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


LOSSES: dict[str, type[BaseLoss]] = {}
"""Every path loss class by its name in a config: the built-in ones, each added when its module is imported, and those added with ``register_loss``."""
BUILTIN_LOSSES: dict[str, str] = {}
"""The built-in path losses, each name with the module and qualified name of its class, which ``register_loss`` cannot replace.

Empty until ``popcornn.loss`` has imported every loss module: it then fills the
dict from ``LOSSES``, so a new built-in needs no entry here. A built-in
registers itself while its module is imported, which ``register_loss`` accepts
because the dict is still empty then."""


def register_loss(name: str):
    r"""Make a path loss class usable by name, as a decorator.

    After registration, ``name`` works in ``loss_names`` and in the ``names``
    of the ``ts_time_loss`` and ``ts_region_loss`` settings, with
    constructor arguments in ``loss_kwargs`` or ``kwargs``. Import the file that defines the class before building the
    ``PathIntegrator`` or ``PathOptimizer`` that uses the name, since names are
    looked up then (with ``Popcornn``, before ``optimize_path``). Registering a
    user name again replaces the earlier class and logs a warning, so that
    rerunning a notebook cell works. See :ref:`Custom losses <custom-losses>`.

    Parameters
    ----------
    name : str
        The loss's name. It cannot be a built-in name (``BUILTIN_LOSSES``),
        unless the class is that built-in's own, the one that
        ``BUILTIN_LOSSES`` names, in ``popcornn/loss/``; this is how the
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
        the name, ``@register_loss``), the decorated class is not a
        subclass of ``BaseLoss``, or it does not define ``evaluate``.
    ValueError
        If ``name`` is a built-in loss's name and the class is not that
        built-in's own.

    Examples
    --------
    A loss that adds the path's speed :math:`\lVert dx/dt \rVert`, used next
    to ``pvre``:

    >>> import torch
    >>> from popcornn.loss import BaseLoss, build_loss_terms, register_loss
    >>> @register_loss("speed")
    ... class Speed(BaseLoss):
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
        base=BaseLoss,
        logger=logger,
        overrides=("evaluate",),
    )
