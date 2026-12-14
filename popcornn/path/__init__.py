"""Path representations: the differentiable curves from reactant to product that popcornn optimizes.

:func:`~popcornn.path.get_path` builds one by name, and
:func:`~popcornn.path.register_path` adds your own. The
:ref:`paths page <available-representations>` explains the representations and
when to use each. The path classes need no optional packages, so importing
this package imports them all, and they can be imported from it, as in
``from popcornn.path import MLP``. So can the base class
:class:`~popcornn.path.BasePath`, which your own path subclasses, and
:class:`~popcornn.path.PathOutput`, which a path returns. The TS search that
every path inherits is in :class:`~popcornn.path.TSSearch`; it reads a
:class:`~popcornn.path.SamplesCache` and returns a
:class:`~popcornn.path.TSResult`.
"""

from __future__ import annotations

import logging

from popcornn.potential import CONSTRUCTOR_KEYWORDS
from popcornn.tools.registry import _call_with_config, _lookup

from . import checks
from .base_path import BUILTIN_PATHS, PATHS, BasePath, PathOutput, register_path
from .linear import Linear
from .mlp import MLP
from .planted_softmax import PlantedSoftmax
from .soft_one_hot import SoftOneHot
from .ts_search import SamplesCache, TSResult, TSSearch

logger = logging.getLogger(__name__)


def get_path(name, **config):
    """Build a path representation by its name.

    Parameters
    ----------
    name : str
        Required. The representation's name: ``"mlp"``,
        popcornn's standard neural-network path, which the example
        configurations use; ``"linear"``, the straight line from reactant to
        product, which has nothing to optimize; or ``"planted_softmax"`` and
        ``"soft_one_hot"``, experimental variants of the neural-network
        path. A path of your own, added with
        :func:`~popcornn.path.register_path`, is found by the name you gave
        it. Any other name raises ``ValueError``. See
        :ref:`available representations <available-representations>`.
    **config
        Passed to the path's constructor. Every path needs ``images`` (an
        :class:`~popcornn.tools.Images`), ``device`` and
        ``dtype``; the rest are the representation's own arguments, such as
        ``width``, ``depth`` and ``activation`` for ``"mlp"``. Inside
        :class:`~popcornn.Popcornn`, these come from
        ``path_params`` (see :ref:`path_params <path_params>`).

    Returns
    -------
    BasePath
        The path. It has no potential yet; call ``path.set_potential`` before
        asking it for energies or forces.

    Raises
    ------
    ValueError
        If ``name`` is not one of the names above or registered, or the
        path's ``get_positions`` does not return the reactant at ``t = 0`` and
        the product at ``t = 1``.
    TypeError
        If ``config`` has a key the path's constructor does not take or lacks a
        required one; the message names ``path_params``, the path, the valid
        keys and a close match when there is one.

    Examples
    --------
    Build the neural-network path between two points of the Müller-Brown
    surface and evaluate it at five values of the path parameter ``t``
    (a label from 0 at the reactant to 1 at the product, not physical time).
    Whatever the network's random initial weights, the path starts and ends
    exactly at the images.

    >>> import torch
    >>> from popcornn.path import get_path
    >>> from popcornn.potential import get_potential
    >>> from popcornn.tools import process_images
    >>> cpu, dtype = torch.device("cpu"), torch.float64
    >>> images = process_images([[0.62, 0.03], [-0.56, 1.44]], device=cpu, dtype=dtype)
    >>> path = get_path("mlp", images=images, device=cpu, dtype=dtype)
    >>> path.set_potential(
    ...     get_potential("muller_brown", images=images, device=cpu, dtype=dtype)
    ... )
    >>> t = torch.linspace(0, 1, 5, dtype=dtype)
    >>> output = path(t, return_velocities=True, return_energies=True)
    >>> output.positions.shape, output.velocities.shape, output.energies.shape
    (torch.Size([5, 2]), torch.Size([5, 2]), torch.Size([5, 1]))
    >>> torch.allclose(output.positions[[0, -1]], images.positions)
    True
    """
    path = _call_with_config(
        _lookup(PATHS, BUILTIN_PATHS, name, "path"),
        config,
        "path_params",
        f"path {name!r}",
        hidden=CONSTRUCTOR_KEYWORDS,
    )
    checks.endpoints(path)
    logger.debug("Built path:\n%s", path)
    return path
