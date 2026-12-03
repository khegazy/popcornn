"""Path representations: the differentiable curves from reactant to product that popcornn optimizes.

:func:`~popcornn.paths.get_path` builds one by name. The
:ref:`paths page <available-representations>` explains the representations and
when to use each.
"""

from __future__ import annotations

import logging

from .linear import LinearPath
from .mlp import MLPpath
from .planted_softmax import PlantedSoftmaxPath
from .soft_one_hot import SoftOneHotPath

# The names accepted by get_path. To use your own path class, add it here
# (see the "Adding your own path representation" section of the paths page).
path_dict = {
    "mlp": MLPpath,
    "linear": LinearPath,
    "soft_one_hot": SoftOneHotPath,
    "planted_softmax": PlantedSoftmaxPath,
}

logger = logging.getLogger(__name__)


def get_path(name, **config):
    """Build a path representation by its name.

    Parameters
    ----------
    name : str
        Required. The representation's name, case-insensitive: ``"mlp"``,
        popcornn's standard neural-network path, which the example
        configurations use; ``"linear"``, the straight line from reactant to
        product, which has nothing to optimize; or ``"planted_softmax"`` and
        ``"soft_one_hot"``, experimental variants of the neural-network
        path. Any other name raises ``ValueError``. See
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
        If ``name`` is not one of the names above.

    Examples
    --------
    Build the neural-network path between two points of the Müller-Brown
    surface and evaluate it at five values of the path parameter ``t``
    (a label from 0 at the reactant to 1 at the product, not physical time).
    Whatever the network's random initial weights, the path starts and ends
    exactly at the images.

    >>> import torch
    >>> from popcornn.paths import get_path
    >>> from popcornn.potentials import get_potential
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
    name = name.lower()
    if name not in path_dict:
        raise ValueError(
            f"Cannot get path {name}, can only handle paths {path_dict.keys()}"
        )
    path = path_dict[name](**config)
    logger.debug("Built path:\n%s", path)
    return path
