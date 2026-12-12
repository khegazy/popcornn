"""Checks on your own ASE calculator, for the potentials that run its PyTorch model.

:func:`~popcornn.potentials.get_potential` calls ``_native_name`` to find
the potential that runs a calculator's model, and ``_check_native`` to
compare that run with the calculator on the reactant.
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
