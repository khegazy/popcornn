"""The input checks of the potentials, which raise and return None otherwise.

Each function holds a check that would otherwise sit in the middle of the
constructor or the function it protects; the callers import this module and
call ``checks.<name>``. ``native_model`` and ``unsupported_calculator`` are the
exceptions: the first returns the problem it finds, as text, or None, and the
second returns the error for the caller to raise.
"""

from __future__ import annotations

import importlib.metadata
import re
from typing import TYPE_CHECKING

import numpy as np
import torch
from ase.calculators.singlepoint import SinglePointCalculator
from ase.data import chemical_symbols

from .base_potential import _calculator_template

if TYPE_CHECKING:
    from popcornn.tools import Images

    from .base_potential import BasePotential

# The first fairchem-core release whose UMA model runs mixed periodic boundary
# conditions, such as [True, True, False] for a slab: 2.21.0 ("Allow mixed
# PBC", facebookresearch/fairchem#2013). Up to 2.20.0, the model asserts at
# its first evaluation that pbc is all True or all False, and fairchem's
# calculator raises MixedPBCError.
_FAIRCHEM_MIXED_PBC = (2, 21)


def name_or_calculator(name: str | None, calculator: object | None) -> None:
    """Check that ``get_potential`` is given exactly one of ``name`` and ``calculator``.

    Parameters
    ----------
    name : str or None
        The potential's name.
    calculator : ase.calculators.calculator.Calculator or None
        Your own ASE calculator.

    Raises
    ------
    ValueError
        If both or neither are given.
    """
    if (name is None) == (calculator is None):
        raise ValueError(
            "Give a potential either a 'name' or a 'calculator' (an ASE calculator), "
            f"not {'both' if name is not None else 'neither'}."
        )


def calculator_keys(kwargs: dict, allowed: tuple[str, ...]) -> None:
    """Check that ``potential_params`` has no key but the constructor keywords when a calculator is given.

    Parameters
    ----------
    kwargs : dict
        The keywords given to ``get_potential`` besides ``name`` and ``calculator``.
    allowed : tuple of str
        The keywords that are allowed (``CONSTRUCTOR_KEYWORDS``).

    Raises
    ------
    TypeError
        If ``kwargs`` has any other key.
    """
    extra = set(kwargs) - set(allowed)
    if extra:
        raise TypeError(
            "With a calculator, potential_params takes no other key; the "
            f"calculator sets everything else. Got {sorted(extra)}."
        )


def native_overrides(calculator: object, base: type, overridden: list[str]) -> None:
    """Check that a calculator overrides none of the methods that give the energy and forces.

    Parameters
    ----------
    calculator : ase.calculators.calculator.Calculator
        Your own calculator.
    base : type
        The native calculator class ``calculator`` derives from.
    overridden : list of str
        The methods of ``calculator`` that differ from those of ``base``.

    Raises
    ------
    TypeError
        If ``overridden`` is not empty.
    """
    if overridden:
        raise TypeError(
            f"This {type(calculator).__name__} (a {base.__name__}) overrides "
            f"{', '.join(overridden)}. "
            f"popcornn runs a {base.__name__}'s PyTorch model itself, which would "
            f"bypass the override; pass a plain {base.__name__}, or write the "
            "change as a potential of your own (see 'Your own potential' in the "
            "user guide)."
        )


def unsupported_calculator(calculator: object) -> TypeError:
    """Return the ``TypeError`` for a calculator whose PyTorch model popcornn cannot run itself.

    It is returned, not raised, so that the caller's ``raise`` stays in view.

    Parameters
    ----------
    calculator : ase.calculators.calculator.Calculator
        Your own calculator, none of whose classes is a native one.

    Returns
    -------
    TypeError
        The error to raise.
    """
    stored = (
        " A SinglePointCalculator holds stored results only."
        if isinstance(calculator, SinglePointCalculator)
        else ""
    )
    return TypeError(
        f"popcornn cannot use {type(calculator).__name__} as a potential.{stored} Its losses "
        "differentiate the forces, which popcornn does exactly by running the "
        "calculator's PyTorch model itself; it can do this for the calculators of "
        "UMA (fairchem's FAIRChemCalculator), MACE (MACECalculator, including "
        "mace_mp() and mace_off() without dispersion) and NewtonNet "
        "(MLAseCalculator). For another potential, give its name instead, "
        "{'name': ...} (see the potentials page of the user guide), or write a "
        "potential of your own (see 'Your own potential')."
    )


def native_problem(calculator: object, problem: str | None) -> None:
    """Check that popcornn's run of a calculator's model found no problem.

    Parameters
    ----------
    calculator : ase.calculators.calculator.Calculator
        Your own calculator.
    problem : str or None
        What ``native_model`` or ``BasePotential._native_problem`` found.

    Raises
    ------
    ValueError
        If ``problem`` is not None.
    """
    if problem is not None:
        raise ValueError(
            f"popcornn cannot run the {type(calculator).__name__}'s model itself: "
            f"{problem}."
        )


def native_model(
    potential: BasePotential, calculator: object, images: Images
) -> str | None:
    """Compare a native potential with its calculator on the reactant; return the problem, or None.

    The calculator is called first, through ASE as you would call it, which also lets it finish any setup it does at its first call. The native potential must then give the same energy and forces, and a Hessian-vector product through its forces must match a central finite difference of the calculator's forces (step 1e-2 Å, along a fixed direction). The finite difference serves only this check; the tolerances catch a wrong model, task, charge or spin, or forces that cannot be differentiated again, not rounding: 1e-3 eV plus 1e-6 of the energy, 1e-2 eV/Å, and 10% of the Hessian-vector product. The step of 1e-2 Å suits single-precision forces: measured on a 13-atom molecule with UMA, MACE-OFF23 and NewtonNet, the error of the finite difference was below 1e-3 at 1e-2 Å, against up to 7e-3 at 1e-3 Å with the molecule 20 Å from the origin.

    Parameters
    ----------
    potential : BasePotential
        The native potential built from ``calculator``.
    calculator : ase.calculators.calculator.Calculator
        Your own calculator.
    images : Images
        The processed images; the first is the reactant.

    Returns
    -------
    str or None
        What differs, as the end of a sentence, or None if nothing does.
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


def no_periodic_images(name: str, pbc: torch.Tensor | None) -> None:
    """Check that the images are not periodic, for a potential that passes no cell to its model.

    Parameters
    ----------
    name : str
        The potential's name.
    pbc : torch.Tensor or None
        The periodic boundary conditions of the images, if they have any.

    Raises
    ------
    ValueError
        If the images are periodic along any cell vector.
    """
    if pbc is not None and pbc.any():
        raise ValueError(
            f"The {name} potential passes no cell to the model, so it cannot "
            f"evaluate periodic images (pbc is {pbc.tolist()}). Set pbc False "
            "on every image (atoms.pbc = False) for a molecule; for a periodic "
            "system, use a potential that builds periodic neighbors, such as uma."
        )


def model_source(
    name: str, model_path: str | None, calculator: object | None, calculator_class: str
) -> None:
    """Check that a potential is given exactly one of ``model_path`` and ``calculator``.

    Parameters
    ----------
    name : str
        The potential's name.
    model_path : str or None
        The saved model.
    calculator : ase.calculators.calculator.Calculator or None
        Your own calculator.
    calculator_class : str
        How the message names the calculator, with its article, for example
        ``"a MACECalculator"``.

    Raises
    ------
    ValueError
        If both or neither are given.
    """
    if (model_path is None) == (calculator is None):
        raise ValueError(
            f"The {name} potential needs either model_path or {calculator_class} as "
            "'calculator', not both or neither."
        )


def mace_pbc(pbc: torch.Tensor | None) -> None:
    """Check that the images are not periodic, for a MACE potential loaded from ``model_path``.

    Parameters
    ----------
    pbc : torch.Tensor or None
        The periodic boundary conditions of the images, if they have any.

    Raises
    ------
    ValueError
        If the images are periodic along any cell vector.
    """
    if pbc is not None and pbc.any():
        raise ValueError(
            "The mace potential loaded from model_path builds its neighbor graph "
            "without periodic copies, so it cannot evaluate periodic images (pbc "
            f"is {pbc.tolist()}). For a molecule or cluster, set pbc False "
            "on every image (atoms.pbc = False); for a periodic system, pass a "
            "MACECalculator as 'calculator' instead of model_path (Python only; "
            "see 'Your own ASE calculator' in the user guide), which builds the "
            "neighbor list with periodic copies."
        )


def newtonnet_pbc(pbc: torch.Tensor | None) -> None:
    """Check that the images are not periodic, for a NewtonNet potential loaded from ``model_path``.

    Parameters
    ----------
    pbc : torch.Tensor or None
        The periodic boundary conditions of the images, if they have any.

    Raises
    ------
    ValueError
        If the images are periodic along any cell vector.
    """
    if pbc is not None and pbc.any():
        raise ValueError(
            "The newtonnet potential loaded from model_path passes a zero cell "
            "to the model, so it cannot evaluate periodic images (pbc is "
            f"{pbc.tolist()}). For a molecule, set pbc False on every "
            "image (atoms.pbc = False); for a periodic system, pass a NewtonNet "
            "MLAseCalculator as 'calculator' instead of model_path (Python only; "
            "see 'Your own ASE calculator' in the user guide), which passes "
            "the cell of the images to the model."
        )


def periodic_cutoff(cutoff: float | None, pbc: torch.Tensor | None) -> None:
    """Check that periodic images come with a cutoff, for the Lennard-Jones potential.

    Parameters
    ----------
    cutoff : float or None
        The cutoff distance.
    pbc : torch.Tensor or None
        The periodic boundary conditions of the images, if they have any.

    Raises
    ------
    ValueError
        If ``cutoff`` is None and the images are periodic along any cell vector.
    """
    if cutoff is None and pbc is not None and pbc.any():
        raise ValueError(
            "lennard_jones needs a cutoff for periodic images: the sum over "
            "all periodic copies has no finite value without one. Set "
            "potential_params.cutoff, for example to 3 * sigma as ASE's "
            "LennardJones calculator does by default."
        )


def leftnet_elements(atomic_numbers: torch.Tensor, supported: tuple[int, ...]) -> None:
    """Check that the images contain only the elements LEFTNet was trained on.

    Parameters
    ----------
    atomic_numbers : torch.Tensor
        The atomic number of each atom.
    supported : tuple of int
        The atomic numbers the model supports.

    Raises
    ------
    ValueError
        If any atomic number is not in ``supported``.
    """
    unsupported = sorted(set(atomic_numbers.tolist()) - set(supported))
    if unsupported:
        raise ValueError(
            "The leftnet potential supports only H, C, N and O, the elements of "
            "its T1x training data; the images also contain "
            f"{', '.join(chemical_symbols[z] for z in unsupported)}."
        )


def uma_pbc(pbc: torch.Tensor | None) -> None:
    """Check that mixed periodic boundary conditions are run only by a fairchem-core that supports them.

    Nothing is checked when ``pbc`` is None or the version cannot be read, so that fairchem itself decides.

    Parameters
    ----------
    pbc : torch.Tensor or None
        The periodic boundary conditions of the images, if they have any.

    Raises
    ------
    ValueError
        If ``pbc`` has both True and False entries and the installed
        fairchem-core is older than 2.21.0.
    """
    if pbc is None or pbc.all() or not pbc.any():
        return
    try:
        version = importlib.metadata.version("fairchem-core")
    except importlib.metadata.PackageNotFoundError:
        return
    match = re.match(r"(\d+)\.(\d+)", version)
    if (
        match is None
        or tuple(int(part) for part in match.groups()) >= _FAIRCHEM_MIXED_PBC
    ):
        return
    raise ValueError(
        f"The images have periodic boundary conditions {pbc.tolist()}, some True and "
        f"some False, which UMA runs only with fairchem-core 2.21.0 or later; "
        f"fairchem-core {version} is installed. Upgrade fairchem-core, or set pbc "
        "True along all three cell vectors (atoms.pbc = True, with enough vacuum "
        "along the non-periodic one) on every image."
    )


def uma_model_source(
    calculator: object | None, model_name: str | None, task_name: str | None
) -> None:
    """Check that the UMA potential is given a calculator, or both ``model_name`` and ``task_name``, and not both.

    Parameters
    ----------
    calculator : fairchem.core.FAIRChemCalculator or None
        Your own calculator.
    model_name, task_name : str or None
        The checkpoint and task to load by name.

    Raises
    ------
    ValueError
        If ``calculator`` is None and ``model_name`` or ``task_name`` is
        missing, or ``calculator`` is given with either of them.
    """
    if calculator is None:
        if model_name is None or task_name is None:
            raise ValueError(
                "The uma potential needs model_name and task_name, or a "
                "FAIRChemCalculator as 'calculator'."
            )
    elif model_name is not None or task_name is not None:
        raise ValueError(
            "Give the uma potential either a calculator or model_name and "
            "task_name, not both; the calculator's own model and task are used."
        )


def uma_nitro_kernels(model: torch.nn.Module) -> None:
    """Check that a fairchem predictor's model has the eager output heads, so its forces can be differentiated.

    Parameters
    ----------
    model : torch.nn.Module
        The eager model of the predictor.

    Raises
    ------
    RuntimeError
        If ``model`` has no ``output_heads``, as when the predictor runs
        fairchem's nitro kernels (its default inference settings on a GPU in
        fairchem-core 2.26), whose forces have no autograd graph.
    """
    if not hasattr(model, "output_heads"):
        raise RuntimeError(
            "the predictor runs fairchem's nitro kernels, whose forces popcornn "
            "cannot differentiate; build it with inference_settings='batch' "
            "to run it natively"
        )


def orb_model_name(model_name: str | None) -> None:
    """Check that the Orb potential is given a model name.

    Parameters
    ----------
    model_name : str or None
        The name of an Orb model.

    Raises
    ------
    ValueError
        If ``model_name`` is None.
    """
    if model_name is None:
        raise ValueError(
            "The orb potential needs model_name, the name of an Orb model in "
            "orb_models.forcefield.pretrained.ORB_PRETRAINED_MODELS, such as "
            "'orb-v3-conservative-inf-omat'. model_path, if given, holds your "
            "own weights (a state_dict) for that model's architecture; a model "
            "saved whole with torch.save is no longer accepted."
        )


def orb_pbc(pbc: torch.Tensor | None) -> None:
    """Check that the images are periodic along all cell vectors or none, as Orb models require.

    Parameters
    ----------
    pbc : torch.Tensor or None
        The periodic boundary conditions of the images, if they have any.

    Raises
    ------
    ValueError
        If ``pbc`` has both True and False entries.
    """
    if pbc is not None and pbc.any() and not pbc.all():
        raise ValueError(
            "Orb models take pbc that is all True or all False, not "
            f"{pbc.tolist()} (orb-models raises NotImplementedError for "
            "it). For a slab with vacuum above it, set atoms.pbc = True on every "
            "image."
        )


def orb_model_known(model_name: str, known: dict) -> None:
    """Check that ``model_name`` is one of the models ``orb-models`` can load.

    Parameters
    ----------
    model_name : str
        The requested model name.
    known : dict
        ``orb_models.forcefield.pretrained.ORB_PRETRAINED_MODELS``.

    Raises
    ------
    ValueError
        If ``model_name`` is not a key of ``known``.
    """
    if model_name not in known:
        raise ValueError(
            f"Unknown Orb model {model_name!r}; orb-models knows "
            f"{', '.join(sorted(known))}."
        )


def orb_force_head(model_name: str, conservative: bool, model: torch.nn.Module) -> None:
    """Check that an Orb model gives forces, either conservative or from a force head.

    Parameters
    ----------
    model_name : str
        The model's name.
    conservative : bool
        Whether the model has conservative forces.
    model : torch.nn.Module
        The loaded model; its ``heads`` are read only if it is not conservative.

    Raises
    ------
    ValueError
        If the model has neither.
    """
    if not conservative and "forces" not in model.heads:
        raise ValueError(
            f"The Orb model {model_name!r} has neither conservative forces nor a "
            "force head."
        )


def orb_charge_spin(model_name: str, expects: bool, info: dict) -> None:
    """Check that the images give the total charge and spin to an Orb model conditioned on them.

    Parameters
    ----------
    model_name : str
        The model's name.
    expects : bool
        Whether the model is conditioned on the total charge and spin.
    info : dict
        ``atoms.info`` of the first image.

    Raises
    ------
    ValueError
        If ``expects`` and ``info`` lacks ``"charge"`` or ``"spin"``.
    """
    if expects and not {"charge", "spin"} <= set(info):
        raise ValueError(
            f"The Orb model {model_name!r} is conditioned on the total charge "
            "and spin: set atoms.info['charge'] and atoms.info['spin'] (the "
            "spin multiplicity, 1 for a closed-shell singlet) on the images."
        )


def orb_coulomb(
    model_name: str, model: torch.nn.Module, pbc: torch.Tensor | None
) -> None:
    """Check that an Orb model with a Coulomb module is not given periodic images.

    Parameters
    ----------
    model_name : str
        The model's name.
    model : torch.nn.Module
        The loaded model.
    pbc : torch.Tensor or None
        The periodic boundary conditions of the images, if they have any.

    Raises
    ------
    ValueError
        If the model has a Coulomb module and the images are periodic.
    """
    if getattr(model, "coulomb_module", None) is not None and (
        pbc is not None and pbc.any()
    ):
        raise ValueError(
            f"The Orb model {model_name!r} adds periodic Coulomb forces that "
            "orb-models detaches from the autograd graph, so popcornn cannot "
            "differentiate them; use it with pbc False."
        )
