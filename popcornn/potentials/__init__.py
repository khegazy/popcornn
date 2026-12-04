"""Potentials: the analytic test surfaces, pair potentials and machine-learned interatomic potentials popcornn can optimize a path on.

:func:`~popcornn.potentials.get_potential` builds one by name. The
:ref:`potentials page <built-in-analytic-potentials>` lists them with their
configuration keys and installation notes.
"""

from __future__ import annotations

import numpy as np
import torch
from ase.calculators.singlepoint import SinglePointCalculator

from .base_potential import _calculator_template

# The ASE calculators whose PyTorch model popcornn runs itself, by the name of
# the calculator class and of the package that defines it (matched against the
# calculator's class and its base classes, so that these packages are imported
# only when such a calculator is passed), with the name of the potential that
# takes it.
_NATIVE_CALCULATORS = {
    ("fairchem", "FAIRChemCalculator"): "uma",
    ("mace", "MACECalculator"): "mace",
    ("newtonnet", "MLAseCalculator"): "newtonnet",
}


# The calculator methods through which a subclass could change the energy or
# forces; popcornn does not take a subclass that overrides any of them, since
# running the model natively would bypass the override.
_CALCULATOR_METHODS = (
    "calculate",
    "get_property",
    "get_potential_energy",
    "get_forces",
)


def _native_name(calculator):
    """Return the name of the potential that runs ``calculator``'s model natively.

    popcornn's losses differentiate the forces with respect to the positions, which it does exactly by running the calculator's PyTorch model itself. So the calculator's class, or a base class, must be one of ``_NATIVE_CALCULATORS``, and neither a subclass nor the calculator object itself may override how the energy and forces are computed: a restraint added that way, for example, would be bypassed.

    Raises
    ------
    TypeError
        For any other calculator, or such an override.
    """
    name = type(calculator).__name__
    for cls in type(calculator).__mro__:
        key = (cls.__module__.split(".")[0], cls.__name__)
        if key not in _NATIVE_CALCULATORS:
            continue
        overridden = [
            method
            for method in _CALCULATOR_METHODS
            if getattr(type(calculator), method, None) is not getattr(cls, method, None)
            or method in getattr(calculator, "__dict__", {})
        ]
        if overridden:
            raise TypeError(
                f"This {name} (a {cls.__name__}) overrides {', '.join(overridden)}. "
                f"popcornn runs a {cls.__name__}'s PyTorch model itself, which would "
                f"bypass the override; pass a plain {cls.__name__}, or write the "
                "change as a potential of your own (see 'Your own potential' in the "
                "user guide)."
            )
        return _NATIVE_CALCULATORS[key]
    stored = (
        " A SinglePointCalculator holds stored results only."
        if isinstance(calculator, SinglePointCalculator)
        else ""
    )
    raise TypeError(
        f"popcornn cannot use {name} as a potential.{stored} Its losses "
        "differentiate the forces, which popcornn does exactly by running the "
        "calculator's PyTorch model itself; it can do this for the calculators of "
        "UMA (fairchem's FAIRChemCalculator), MACE (MACECalculator, including "
        "mace_mp() and mace_off() without dispersion) and NewtonNet "
        "(MLAseCalculator). For another potential, give its name instead, "
        "{'name': ...} (see the potentials page of the user guide), or write a "
        "potential of your own (see 'Your own potential')."
    )


def _check_native(potential, calculator, images):
    """Compare a native potential with its calculator on the reactant; return the problem, or None.

    The calculator is called first, through ASE as you would call it, which also lets it finish any setup it does at its first call. The native potential must then give the same energy and forces, and a Hessian-vector product through its forces must match a central finite difference of the calculator's forces (step 1e-2 Å, along a fixed direction). The finite difference serves only this check; the tolerances catch a wrong model, task, charge or spin, or forces that cannot be differentiated again, not rounding: 1e-3 eV plus 1e-6 of the energy, 1e-2 eV/Å, and 10% of the Hessian-vector product. The step of 1e-2 Å suits single-precision forces: measured on a 13-atom molecule with UMA, MACE-OFF23 and NewtonNet, the error of the finite difference was below 1e-3 at 1e-2 Å, against up to 7e-3 at 1e-3 Å with the molecule 20 Å from the origin.
    """
    atoms = _calculator_template(images)
    x = images.positions[:1]
    x0 = x[0].detach().cpu().double().numpy()
    atoms.calc = calculator

    def calculator_forces(positions):
        atoms.positions = positions.reshape(-1, 3)
        return np.asarray(atoms.get_forces(), dtype=np.float64).reshape(-1)

    direction = np.cos(np.arange(len(x0)))  # fixed, with no special symmetry
    direction /= np.linalg.norm(direction)
    step = 1e-2
    finite_difference = (
        calculator_forces(x0 + step * direction)
        - calculator_forces(x0 - step * direction)
    ) / (2 * step)
    forces = calculator_forces(x0)
    energy = atoms.get_potential_energy()

    with torch.enable_grad():
        positions = x.detach().clone().requires_grad_(True)
        output = potential(positions)
        if output.forces is None or output.forces.grad_fn is None:
            return "its model's forces cannot be differentiated in popcornn"
        (hessian_vector,) = torch.autograd.grad(
            output.forces.reshape(-1),
            positions,
            grad_outputs=torch.as_tensor(direction).to(output.forces),
        )
    energy_error = abs(output.energies.item() - energy)
    force_error = np.abs(
        output.forces.detach().cpu().double().numpy().reshape(-1) - forces
    ).max()
    if energy_error > 1e-3 + 1e-6 * abs(energy) or force_error > 1e-2:
        return (
            "its model, run by popcornn, differs from the calculator on the reactant "
            f"by {energy_error:.2e} in energy and {force_error:.2e} in force"
        )
    hessian_vector = hessian_vector.detach().cpu().double().numpy().reshape(-1)
    hvp_error = np.linalg.norm(hessian_vector - finite_difference) / max(
        np.linalg.norm(finite_difference), 1e-12
    )
    if hvp_error > 0.1:
        return (
            "the derivative of its forces, run by popcornn, differs from a finite "
            f"difference of the calculator's forces by {hvp_error:.0%}"
        )
    return None


def get_potential(name=None, calculator=None, **kwargs):
    """Build a potential by its name, or from your own ASE calculator.

    Each potential's module is imported only when it is requested, so the
    packages of the machine-learned interatomic potentials (MLIPs) need to be
    installed only for the ones you use.

    Parameters
    ----------
    name : str, optional
        The potential's name, case-insensitive; give either ``name`` or
        ``calculator``. Analytic surfaces:
        ``"muller_brown"``, ``"wolfe_schlegel"``, ``"schwefel"``,
        ``"sphere"`` and ``"constant"``. Pair potentials for atoms:
        ``"lennard_jones"``, ``"morse"``, ``"harmonic"`` and ``"repel"``.
        MLIPs: ``"uma"``, ``"mace"``, ``"newtonnet"``, ``"leftnet"`` (or
        ``"left"``), ``"orb"``, ``"escaip"`` and ``"ani"``. Any other name
        raises ``ValueError``. See
        :ref:`built-in analytic and pair potentials <built-in-analytic-potentials>` and
        :ref:`machine-learned interatomic potentials <machine-learned-interatomic-potentials>`.
    calculator : ase.calculators.calculator.BaseCalculator, optional
        Your own ASE calculator, the same object you relax the endpoints with and refine the TS with; give either ``calculator`` or ``name``. Python only, since a YAML file cannot hold one. It must be a calculator of fairchem (``FAIRChemCalculator``, for UMA), MACE (``MACECalculator``, including ``mace_mp`` and ``mace_off``) or NewtonNet (``MLAseCalculator``): popcornn runs its PyTorch model on batches of configurations and differentiates it exactly, as the losses need. Before it is used, popcornn checks on the reactant that its run of the model agrees with the calculator. The calculator is not copied or changed, and :meth:`Popcornn.get_ts <popcornn.Popcornn.get_ts>` returns the TS with it attached. See :ref:`your-own-ase-calculator`.
    **kwargs
        Passed to the potential's constructor. Every potential needs
        ``images`` (an :class:`~popcornn.tools.Images`),
        ``device`` (a ``torch.device``) and ``dtype``; the rest are the
        potential's own arguments, for example ``model_name`` and
        ``task_name`` for UMA, or ``model_path`` for MACE. Inside
        :class:`~popcornn.Popcornn`, these come from a stage's
        ``potential_params`` (see :ref:`potential_params <potential_params>`).
        With ``calculator``, there are no others.

    Returns
    -------
    BasePotential
        The potential, ready to be attached to a path with
        ``path.set_potential``.

    Raises
    ------
    ValueError
        If ``name`` is not one of the names above, if both or neither of
        ``name`` and ``calculator`` are given, or if popcornn's run of the
        calculator's model disagrees with the calculator on the reactant or
        cannot be differentiated.
    TypeError
        If ``calculator`` is not one of the calculators above (or a subclass
        that overrides how the energy or forces are computed), or comes with
        another key.
    ImportError
        If the package an MLIP wraps is not installed.
    Exception
        An error raised while popcornn sets up a calculator's model, with a
        note added; for example ``RuntimeError`` for a fairchem predictor
        that runs fairchem's nitro kernels, whose message gives the fix.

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
    if (name is None) == (calculator is None):
        raise ValueError(
            "Give a potential either a 'name' or a 'calculator' (an ASE calculator), "
            f"not {'both' if name is not None else 'neither'}."
        )
    if calculator is None:
        return _potential_class(name)(**kwargs)
    extra = set(kwargs) - {"images", "device", "dtype"}
    if extra:
        raise TypeError(
            "With a calculator, potential_params takes no other key; the "
            f"calculator sets everything else. Got {sorted(extra)}."
        )
    native = _native_name(calculator)
    try:
        potential = _potential_class(native)(calculator=calculator, **kwargs)
        problem = potential._native_problem() or _check_native(
            potential, calculator, kwargs["images"]
        )
    except Exception as error:
        # For example a version of the MLIP package whose internals popcornn
        # does not know, or settings popcornn cannot differentiate.
        error.add_note(
            f"Raised while popcornn set up the {type(calculator).__name__}'s model, "
            "which it runs itself (see 'Your own ASE calculator' in the user guide)."
        )
        raise
    if problem is not None:
        raise ValueError(
            f"popcornn cannot run the {type(calculator).__name__}'s model itself: "
            f"{problem}."
        )
    return potential


def _potential_class(name):
    """Return the potential class of ``name`` (case-insensitive), importing its module."""
    name = name.lower()
    if name == "wolfe_schlegel":
        from .wolfe_schlegel import WolfeSchlegel

        return WolfeSchlegel
    elif name == "muller_brown":
        from .muller_brown import MullerBrown

        return MullerBrown
    elif name == "schwefel":
        from .schwefel import Schwefel

        return Schwefel
    elif name == "constant":
        from .constant import Constant

        return Constant
    elif name == "sphere":
        from .sphere import Sphere

        return Sphere
    elif name == "lennard_jones":
        from .lennard_jones import LennardJones

        return LennardJones
    elif name == "repel":
        from .repel import RepelPotential

        return RepelPotential
    elif name == "morse":
        from .morse import MorsePotential

        return MorsePotential
    elif name == "harmonic":
        from .harmonic import HarmonicPotential

        return HarmonicPotential
    elif name == "mace":
        from .mace import MacePotential

        return MacePotential
    elif name == "newtonnet":
        from .newtonnet import NewtonNetPotential

        return NewtonNetPotential
    elif name == "ani":
        from .ani import AniPotential

        return AniPotential
    elif name == "leftnet" or name == "left":
        from .leftnet import LeftNetPotential

        return LeftNetPotential
    elif name == "orb":
        from .orb import OrbPotential

        return OrbPotential
    elif name == "escaip":
        from .escaip import EScAIPPotential

        return EScAIPPotential
    elif name == "uma":
        from .uma import UMAPotential

        return UMAPotential
    else:
        raise ValueError(f"Cannot handle potential type {name}")
