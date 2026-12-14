"""Potentials: the analytic test surfaces, pair potentials and machine-learned interatomic potentials popcornn can optimize a path on.

:func:`~popcornn.potential.get_potential` builds one by name, and
:func:`~popcornn.potential.register_potential` adds your own. The
:ref:`potentials page <built-in-analytic-potentials>` lists the built-in ones with their
configuration keys and installation notes.

The base class :class:`~popcornn.potential.BasePotential`, which your own
potential subclasses, and :class:`~popcornn.potential.PotentialOutput`, which a
potential returns, can be imported from this package. The potential classes
themselves cannot: a potential's module imports its machine-learned model's
package when it is imported, and ``popcornn.potential`` must import without
any of them, so import a potential from its own module, as in
``from popcornn.potential.uma import UMA``.
"""

from __future__ import annotations

from popcornn.tools.registry import _call_with_config, _lookup

from .base_potential import (
    BUILTIN_POTENTIALS,
    CONSTRUCTOR_KEYWORDS,
    POTENTIALS,
    BasePotential,
    PotentialOutput,
    register_potential,
)
from .calculator import _check_native, _native_name


def get_potential(name=None, calculator=None, **kwargs):
    """Build a potential by its name, or from your own ASE calculator.

    A built-in potential's module is imported only when it is requested, so
    the packages of the machine-learned interatomic potentials (MLIPs) need to
    be installed only for the ones you use. A potential of your own, added with
    :func:`~popcornn.potential.register_potential`, is found by the name you
    gave it, once the file that defines it has been imported.

    Parameters
    ----------
    name : str, optional
        The potential's name; give either ``name`` or
        ``calculator``. Analytic surfaces:
        ``"muller_brown"``, ``"wolfe_schlegel"``, ``"schwefel"``,
        ``"sphere"`` and ``"constant"``. Pair potentials for atoms:
        ``"lennard_jones"``, ``"morse"``, ``"harmonic"`` and ``"repel"``.
        MLIPs: ``"uma"``, ``"mace"``, ``"newtonnet"``, ``"leftnet"``,
        ``"orb"`` and ``"ani"``. Any other name that is not registered
        raises ``ValueError``. See
        :ref:`built-in analytic and pair potentials <built-in-analytic-potentials>` and
        :ref:`machine-learned interatomic potentials <machine-learned-interatomic-potentials>`.
    calculator : ase.calculators.calculator.BaseCalculator, optional
        Your own ASE calculator, the same object you relax the endpoints with and refine the TS with; give either ``calculator`` or ``name``. Python only, since a YAML file cannot hold one. It must be a calculator of fairchem (``FAIRChemCalculator``, for UMA), MACE (``MACECalculator``, including ``mace_mp`` and ``mace_off``) or NewtonNet (``MLAseCalculator``): popcornn runs its PyTorch model on batches of configurations and differentiates it exactly, as the losses need. Before it is used, popcornn checks on the reactant that its run of the model agrees with the calculator. The calculator is not copied or changed, and :meth:`Popcornn.ts_to_atoms <popcornn.Popcornn.ts_to_atoms>` returns the TS with it attached. See :ref:`your-own-ase-calculator`.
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
        If ``name`` is not one of the names above or registered, if both or neither of
        ``name`` and ``calculator`` are given, or if popcornn's run of the
        calculator's model disagrees with the calculator on the reactant or
        cannot be differentiated.
    TypeError
        If ``calculator`` is not one of the calculators above (or a subclass
        that overrides how the energy or forces are computed), or comes with
        another key; or, with a ``name``, if ``kwargs`` has a key the
        potential's constructor does not take or lacks a required one (the
        message names ``potential_params``, the potential, the valid keys and
        a close match when there is one).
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
    gradients (a path passes the potential positions that do).

    >>> import torch
    >>> from popcornn.potential import get_potential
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
        return _call_with_config(
            _lookup(POTENTIALS, BUILTIN_POTENTIALS, name, "potential"),
            kwargs,
            "potential_params",
            f"potential {name!r}",
            hidden=(*CONSTRUCTOR_KEYWORDS, "calculator"),
        )
    extra = set(kwargs) - set(CONSTRUCTOR_KEYWORDS)
    if extra:
        raise TypeError(
            "With a calculator, potential_params takes no other key; the "
            f"calculator sets everything else. Got {sorted(extra)}."
        )
    native = _native_name(calculator)
    try:
        potential = _lookup(POTENTIALS, BUILTIN_POTENTIALS, native, "potential")(
            calculator=calculator, **kwargs
        )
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
