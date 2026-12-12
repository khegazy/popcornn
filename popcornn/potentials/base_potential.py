"""The base class every potential derives from, and the container for its output.

A potential is popcornn's energy model: given a batch of configurations it
returns their energies and, usually, the forces on them. ``POTENTIALS`` holds
them by name; ``register_potential`` adds a user's own, and registers the
built-in ones too. See
:ref:`adding your own potential <adding-your-own-potential>` for a worked subclass.
"""

from __future__ import annotations

import contextlib
import logging
import pkgutil
from dataclasses import dataclass
from pathlib import Path

import torch
from ase import Atoms
from torch import nn

from popcornn.tools.registry import _register

logger = logging.getLogger(__name__)


def _calculator_template(images, from_first_image=True):
    """Return the structure an ASE calculator is handed, with the positions still to be set.

    With ``from_first_image``, it is a copy of the first image as given (``images.template``), with its ``info`` and per-atom arrays, so that the calculator sees what it would see on your own structures. Otherwise, or for images built without a template, it has the images' atomic numbers, cell, periodic boundary conditions, tags, and the charge and spin in ``info``, each only when the images set it, so that the calculator fills in its own defaults for those missing. It never has constraints, so that the forces are the raw ones.
    """
    if from_first_image and images.template is not None:
        template = images.template.copy()
        template.set_constraint()
    else:
        template = Atoms(
            numbers=images.atomic_numbers.detach().cpu().numpy(),
            cell=images.cell.detach().cpu().numpy(),
            pbc=images.pbc.detach().cpu().numpy(),
            tags=images.tags.detach().cpu().numpy(),
            info=images.charge_spin_info(),
        )
    template.calc = None
    return template


@contextlib.contextmanager
def _frozen_weights(module):
    """Inside the block, no weight of ``module`` requires gradients; each is put back on exit.

    A model taken from your ASE calculator may leave its weights trainable. Called inside this block, the model's outputs do not depend on its weights in the autograd graph, so a backward pass (popcornn's ``.backward()`` with ``integrate_gradient=False``) never computes their gradients or writes them into their ``.grad``.
    """
    parameters = list(module.parameters())
    requires_grad = [parameter.requires_grad for parameter in parameters]
    for parameter in parameters:
        parameter.requires_grad_(False)
    try:
        yield
    finally:
        for parameter, flag in zip(parameters, requires_grad, strict=True):
            parameter.requires_grad_(flag)


@dataclass
class PotentialOutput:
    """The energies and forces a potential returns for a batch of configurations.

    A field that the potential does not compute is None.

    Attributes
    ----------
    energies : torch.Tensor or None
        Total energy of each configuration, shape ``[N, 1]``. In eV for
        UMA, ANI and the pair potentials other than ``repel``; unitless for
        the analytic surfaces and ``repel``; in the units of the model's
        training data for the MACE, Orb, NewtonNet and LEFTNet wrappers (see
        :ref:`Units <units>`).
    forces : torch.Tensor or None
        Force on each coordinate, the negative gradient of ``energies``
        (predicted directly by some MLIPs, such as Orb), shape ``[N, D]``,
        in the energy's units per Å (eV/Å for most atomistic potentials).
    energies_decomposed : torch.Tensor or None
        The energy split into ``K`` terms (for example one term per atom
        pair), shape ``[N, K]``. Their sum is ``energies``.
    forces_decomposed : torch.Tensor or None
        The force from each energy term, shape ``[N, K, D]``. Their sum over
        the ``K`` terms is ``forces``. The ``geodesic`` integrand uses it.
    """

    energies: torch.Tensor = None
    forces: torch.Tensor = None
    energies_decomposed: torch.Tensor = None
    forces_decomposed: torch.Tensor = None


class BasePotential(nn.Module):
    """Base class for potentials: maps a batch of configurations to energies and forces.

    A subclass implements ``forward``, which takes positions of shape
    ``[N, D]`` and returns a
    :class:`~popcornn.potentials.base_potential.PotentialOutput`.
    This base class stores the system's metadata from the images (atomic
    numbers, cell, periodic boundary conditions, tags, total charge and spin)
    so that ``forward`` can use it, and it provides
    ``calculate_conservative_forces`` so that a potential which only computes
    an energy gets its forces from autograd (PyTorch's automatic
    differentiation). Potentials are built by
    :func:`~popcornn.potentials.get_potential`; see
    :ref:`adding your own potential <adding-your-own-potential>` to write one.

    Attributes
    ----------
    calculator : ase.calculators.calculator.BaseCalculator or None
        The user's ASE calculator that the potential evaluates, when it was built from one (``potential_params: {calculator: calc}``); :meth:`Popcornn.get_ts <popcornn.Popcornn.get_ts>` attaches it to the TS. None, the class default, for a potential built by name.
    """

    calculator = None

    def __init__(self, images, device, dtype) -> None:
        """Store the system's metadata and put the module in evaluation mode.

        Parameters
        ----------
        images : Images
            The processed input structures, the same object the path is built
            from. Atomic numbers, cell, periodic boundary conditions, tags,
            charge and spin are copied from it; each is None when the images
            were given as bare coordinates rather than ``ase.Atoms``, and the
            charge and the spin also when the images do not set them.
        device : torch.device
            Device on which the potential is evaluated.
        dtype : torch.dtype
            Floating-point precision of the evaluation (``torch.float32`` or
            ``torch.float64``).
        """
        super().__init__()
        self.atomic_numbers = (
            images.atomic_numbers if images.atomic_numbers is not None else None
        )
        self.n_atoms = (
            len(images.atomic_numbers) if images.atomic_numbers is not None else None
        )
        self.pbc = images.pbc if images.pbc is not None else None
        self.cell = images.cell if images.cell is not None else None
        self.tags = images.tags if images.tags is not None else None
        self.charge = images.charge if images.charge is not None else None
        self.spin = images.spin if images.spin is not None else None
        self.device = device
        self.dtype = dtype

        # Evaluation mode turns off training-only behavior, such as dropout,
        # in wrapped networks.
        self.eval()

    def _native_problem(self):
        """Return why the potential cannot run its ASE calculator's model itself, or None if it can.

        :func:`~popcornn.potentials.get_potential` asks a potential built from a calculator before using it, and raises ``ValueError`` with the problem when there is one. The base class has none.
        """

    @staticmethod
    def calculate_conservative_forces(energies, position, create_graph=True):
        r"""Compute forces as the negative gradient of the energy, :math:`F = -\partial E / \partial x`.

        Use this in ``forward`` when the energy is a differentiable function of
        the positions and there is no explicit force expression.

        Parameters
        ----------
        energies : torch.Tensor
            Energies of shape ``[N, 1]`` computed from ``position``.
        position : torch.Tensor
            The positions the energies were computed from, shape ``[N, D]``.
            The energies must have been computed from this tensor with
            autograd recording.
        create_graph : bool, default True
            Keep the graph of the gradient, so that the loss can later be
            differentiated through the forces with respect to the path's
            parameters. Popcornn's force-based losses need this.

        Returns
        -------
        torch.Tensor
            Forces of shape ``[N, D]``, in energy units per length unit (eV/Å
            for atomistic potentials).
        """
        return -torch.autograd.grad(
            energies,
            position,
            grad_outputs=torch.ones_like(energies),
            create_graph=create_graph,
        )[0]

    @staticmethod
    def calculate_conservative_forces_decomposed(
        energies_decomposed, position, create_graph=True
    ):
        """Compute the force from each energy term separately.

        Integrands such as ``geodesic`` need one force vector per energy term
        (for example per atom pair) instead of the total force.

        Parameters
        ----------
        energies_decomposed : torch.Tensor
            Energy terms of shape ``[N, K]`` computed from ``position``.
        position : torch.Tensor
            The positions the energies were computed from, shape ``[N, D]``.
        create_graph : bool, default True
            Keep the graph of the gradient, as in
            ``calculate_conservative_forces``.

        Returns
        -------
        torch.Tensor
            Forces of shape ``[N, K, D]``; entry ``[n, k]`` is the negative
            gradient of term ``k`` of configuration ``n``.
        """
        # One backward pass per energy term k, vectorized with vmap. Row k of
        # inp_vec is 1 at every entry of term k in the flattened [N * K]
        # energies and 0 elsewhere, so each pass returns the [N, D] gradient
        # of term k for all configurations at once.
        _forceterm_fxn = torch.vmap(
            lambda vec: (
                -torch.autograd.grad(
                    energies_decomposed.flatten(),
                    position,
                    grad_outputs=vec,
                    create_graph=create_graph,
                )[0]
            ),
        )
        inp_vec = torch.eye(
            energies_decomposed.shape[1], device=energies_decomposed.device
        ).repeat(1, energies_decomposed.shape[0])
        # vmap stacks the K results as [K, N, D]; reorder them to [N, K, D].
        return _forceterm_fxn(inp_vec).transpose(0, 1)

    def forward(self, positions: torch.Tensor) -> PotentialOutput:
        """Evaluate the potential; every subclass overrides this.

        Parameters
        ----------
        positions : torch.Tensor
            Configurations of shape ``[N, D]``, in Å for atomistic systems
            (``D = 3 * n_atoms``, atoms in the order of the images).

        Returns
        -------
        PotentialOutput
            ``energies`` of shape ``[N, 1]`` and, when the potential provides
            them, ``forces`` of shape ``[N, D]`` and the decomposed fields.

        Raises
        ------
        NotImplementedError
            Always, in the base class.
        """
        raise NotImplementedError


POTENTIALS: dict[str, type[BasePotential]] = {}
"""Every potential class by its lower-case name in a config: the built-in ones, each added when its module is first imported, and those added with ``register_potential``."""
BUILTIN_POTENTIALS = frozenset(
    module.name for module in pkgutil.iter_modules([str(Path(__file__).parent)])
) - {"base_potential", "calculator"}
"""The names of the built-in potentials, which ``register_potential`` cannot replace.

A built-in potential is named by its module in ``popcornn/potentials/``: ``uma.py`` is ``"uma"``."""


def register_potential(name: str):
    r"""Make a potential class usable by name, as a decorator.

    After registration, ``name`` works as ``potential_params: {name: ...}``
    of a stage and in :func:`~popcornn.potentials.get_potential`. Names are
    case-insensitive. Import the file that defines the class before building
    the run that uses the name, since names are looked up then (with
    ``Popcornn``, before ``optimize_path``). Registering a user name again
    replaces the earlier class and logs a warning, so that rerunning a
    notebook cell works. See :ref:`adding your own potential
    <adding-your-own-potential>`.

    Parameters
    ----------
    name : str
        The potential's name. It cannot be a built-in name
        (``BUILTIN_POTENTIALS``), unless the class is that built-in's own,
        defined in the module of that name in ``popcornn/potentials/``; this is
        how the built-in potentials register themselves.

    Returns
    -------
    callable
        A decorator that registers the class it is given under ``name`` and
        returns it unchanged.

    Raises
    ------
    TypeError
        If ``name`` is not a str (also when the decorator is written without
        the name, ``@register_potential``), or the decorated class is not a
        subclass of ``BasePotential``.
    ValueError
        If ``name`` is a built-in potential's name and the class is not that
        built-in's own.

    Examples
    --------
    A double well with minima at :math:`(\pm 1, 0)`, registered and built by
    name:

    >>> import torch
    >>> from popcornn.potentials import get_potential, register_potential
    >>> from popcornn.potentials.base_potential import BasePotential, PotentialOutput
    >>> from popcornn.tools import process_images
    >>> @register_potential("double_well")
    ... class DoubleWell(BasePotential):
    ...     def forward(self, positions):
    ...         x, y = positions[:, 0], positions[:, 1]
    ...         energies = ((x**2 - 1) ** 2 + y**2).unsqueeze(-1)
    ...         forces = self.calculate_conservative_forces(energies, positions)
    ...         return PotentialOutput(energies=energies, forces=forces)
    >>> images = process_images(
    ...     [[-1.0, 0.0], [1.0, 0.0]], device="cpu", dtype=torch.float64
    ... )
    >>> potential = get_potential(
    ...     "double_well",
    ...     images=images,
    ...     device=torch.device("cpu"),
    ...     dtype=torch.float64,
    ... )
    >>> potential(images.positions.clone().requires_grad_(True)).energies.squeeze().tolist()
    [0.0, 0.0]
    """
    if isinstance(name, type):  # @register_potential without a name
        raise TypeError(
            "register_potential: give the potential's name, "
            f"@register_potential('name'); got the class {name.__name__}."
        )

    def decorator(potential_class: type[BasePotential]) -> type[BasePotential]:
        _register(
            POTENTIALS,
            BUILTIN_POTENTIALS,
            name,
            potential_class,
            valid=isinstance(potential_class, type)
            and issubclass(potential_class, BasePotential),
            expected="the decorated class must be a subclass of BasePotential",
            caller="register_potential",
            kind="potential",
            logger=logger,
            fold_case=True,
            # A built-in registers itself when its module is imported: the
            # class is defined in the module named after the name.
            builtin=isinstance(name, str)
            and getattr(potential_class, "__module__", None)
            == f"{__package__}.{name.lower()}",
        )
        return potential_class

    return decorator
