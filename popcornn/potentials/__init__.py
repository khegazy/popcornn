"""Potentials: the analytic test surfaces, pair potentials and machine-learned interatomic potentials popcornn can optimize a path on.

:func:`~popcornn.potentials.get_potential` builds one by name. The
:ref:`potentials page <built-in-analytic-potentials>` lists them with their
configuration keys and installation notes.
"""

from __future__ import annotations


def get_potential(name, **kwargs):
    """Build a potential by its name.

    Each potential's module is imported only when it is requested, so the
    packages of the machine-learned interatomic potentials (MLIPs) need to be
    installed only for the ones you use.

    Parameters
    ----------
    name : str
        Required. The potential's name, case-insensitive. Analytic surfaces:
        ``"muller_brown"``, ``"wolfe_schlegel"``, ``"schwefel"``,
        ``"sphere"`` and ``"constant"``. Pair potentials for atoms:
        ``"lennard_jones"``, ``"morse"``, ``"harmonic"`` and ``"repel"``.
        MLIPs: ``"uma"``, ``"mace"``, ``"newtonnet"``, ``"leftnet"`` (or
        ``"left"``), ``"orb"``, ``"escaip"`` and ``"ani"``. Any other name
        raises ``ValueError``. See
        :ref:`built-in analytic and pair potentials <built-in-analytic-potentials>` and
        :ref:`machine-learned interatomic potentials <machine-learned-interatomic-potentials>`.
    **kwargs
        Passed to the potential's constructor. Every potential needs
        ``images`` (an :class:`~popcornn.tools.Images`),
        ``device`` (a ``torch.device``) and ``dtype``; the rest are the
        potential's own arguments, for example ``model_name`` and
        ``task_name`` for UMA, or ``model_path`` for MACE. Inside
        :class:`~popcornn.Popcornn`, these come from a stage's
        ``potential_params`` (see :ref:`potential_params <potential_params>`).

    Returns
    -------
    BasePotential
        The potential, ready to be attached to a path with
        ``path.set_potential``.

    Raises
    ------
    ValueError
        If ``name`` is not one of the names above.
    ImportError
        If the package an MLIP wraps is not installed.

    Examples
    --------
    Evaluate the Müller-Brown surface at two configurations. The analytic
    potentials compute forces by autograd, so the positions must require
    gradients (the positions of a path always do).

    >>> import torch
    >>> from popcornn.potentials import get_potential
    >>> from popcornn.tools import process_images
    >>> images = process_images(
    ...     [[0.62, 0.03], [-0.56, 1.44]], device="cpu", dtype=torch.float64
    ... )
    >>> potential = get_potential(
    ...     "muller_brown",
    ...     images=images,
    ...     device=torch.device("cpu"),
    ...     dtype=torch.float64,
    ... )
    >>> output = potential(images.positions.clone().requires_grad_(True))
    >>> output.energies.shape, output.forces.shape
    (torch.Size([2, 1]), torch.Size([2, 2]))
    """
    name = name.lower()
    if name == "wolfe_schlegel":
        from .wolfe_schlegel import WolfeSchlegel

        return WolfeSchlegel(**kwargs)
    elif name == "muller_brown":
        from .muller_brown import MullerBrown

        return MullerBrown(**kwargs)
    elif name == "schwefel":
        from .schwefel import Schwefel

        return Schwefel(**kwargs)
    elif name == "constant":
        from .constant import Constant

        return Constant(**kwargs)
    elif name == "sphere":
        from .sphere import Sphere

        return Sphere(**kwargs)
    elif name == "lennard_jones":
        from .lennard_jones import LennardJones

        return LennardJones(**kwargs)
    elif name == "repel":
        from .repel import RepelPotential

        return RepelPotential(**kwargs)
    elif name == "morse":
        from .morse import MorsePotential

        return MorsePotential(**kwargs)
    elif name == "harmonic":
        from .harmonic import HarmonicPotential

        return HarmonicPotential(**kwargs)
    elif name == "mace":
        from .mace import MacePotential

        return MacePotential(**kwargs)
    elif name == "newtonnet":
        from .newtonnet import NewtonNetPotential

        return NewtonNetPotential(**kwargs)
    elif name == "ani":
        from .ani import AniPotential

        return AniPotential(**kwargs)
    elif name == "leftnet" or name == "left":
        from .leftnet import LeftNetPotential

        return LeftNetPotential(**kwargs)
    elif name == "orb":
        from .orb import OrbPotential

        return OrbPotential(**kwargs)
    elif name == "escaip":
        from .escaip import EScAIPPotential

        return EScAIPPotential(**kwargs)
    elif name == "uma":
        from .uma import UMAPotential

        return UMAPotential(**kwargs)
    else:
        raise ValueError(f"Cannot handle potential type {name}")
