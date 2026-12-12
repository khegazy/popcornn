from __future__ import annotations

import importlib.metadata
import logging
import sys
from typing import TYPE_CHECKING, ClassVar

import numpy as np
import pytest
import torch
from ase.build import fcc111
from ase.calculators.calculator import Calculator
from ase.calculators.lj import LennardJones
from ase.calculators.morse import MorsePotential
from ase.data import covalent_radii
from ase.io import read
from ase.mep import interpolate
from ase.neighborlist import NeighborList
from fairchem.core import FAIRChemCalculator, pretrained_mlip

from popcornn.paths import get_path
from popcornn.potentials import _potential_class, get_potential, register_potential
from popcornn.potentials.base_potential import (
    BUILTIN_POTENTIALS,
    POTENTIALS,
    BasePotential,
    PotentialOutput,
)
from popcornn.potentials.morse import MorsePotential as PopcornnMorse
from popcornn.tools import process_images
from tests import (
    CPU,
    IMAGES_DIR,
    MB_ENDPOINTS,
    REFERENCE_TOL,
    mb_popcornn,
    mb_stage,
)

if TYPE_CHECKING:
    from ase import Atoms


def test_sphere(dtype, device):
    images = process_images(str(IMAGES_DIR / "sphere.json"), device=device, dtype=dtype)
    path = get_path("linear", images=images, device=device, dtype=dtype)
    potential = get_potential("sphere", images=images, device=device, dtype=dtype)

    potential_output = potential(
        path(
            torch.tensor(
                [0.0, 0.5, 1.0], requires_grad=True, device=device, dtype=dtype
            )
        ).positions
    )
    assert potential_output.energies.shape == (3, 1)
    assert potential_output.energies.device.type == device.type
    assert potential_output.energies.dtype == dtype
    assert torch.allclose(
        potential_output.energies,
        torch.tensor([[2.0], [1.0], [2.0]], device=device, dtype=dtype),
        atol=1e-5,
    )
    assert potential_output.energies.grad_fn is not None
    assert potential_output.energies_decomposed is None
    assert potential_output.forces.shape == (3, 2)
    assert potential_output.forces.device.type == device.type
    assert potential_output.forces.dtype == dtype
    assert torch.allclose(
        potential_output.forces,
        torch.tensor(
            [[2.0, -2.0], [0.0, -2.0], [-2.0, -2.0]], device=device, dtype=dtype
        ),
        atol=1e-5,
    )
    assert potential_output.forces.grad_fn is not None
    assert potential_output.forces_decomposed is None


def test_constant(dtype, device):
    """``constant`` returns ``[N, 1]`` energies equal to ``scale`` and zero forces,
    with the dtype and device of the positions (it used to raise ``AttributeError``)."""
    images = process_images(str(IMAGES_DIR / "sphere.json"), device=device, dtype=dtype)
    potential = get_potential(
        "constant", scale=2.5, images=images, device=device, dtype=dtype
    )
    positions = torch.tensor(
        [[0.0, 1.0], [0.5, -2.0], [3.0, 4.0]], device=device, dtype=dtype
    )

    potential_output = potential(positions)
    assert potential_output.energies.shape == (3, 1)
    assert potential_output.energies.device.type == device.type
    assert potential_output.energies.dtype == dtype
    torch.testing.assert_close(
        potential_output.energies,
        torch.full((3, 1), 2.5, device=device, dtype=dtype),
        rtol=0.0,
        atol=0.0,
    )
    assert potential_output.forces.shape == (3, 2)
    assert potential_output.forces.device.type == device.type
    assert potential_output.forces.dtype == dtype
    assert not potential_output.forces.any()
    assert potential_output.energies_decomposed is None
    assert potential_output.forces_decomposed is None


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_schwefel_standard_offset(dim):
    """``schwefel`` is the standard Schwefel 26: each of the D terms carries
    418.9829, so E(0) = 418.9829 D (837.9658 in 2D; it used to be 418.9829 D^2)
    and the global minimum, every x_i = 420.9687, has an energy near 0."""
    cpu, dtype = torch.device("cpu"), torch.float64
    images = process_images([[0.0] * dim, [1.0] * dim], device=cpu, dtype=dtype)
    potential = get_potential("schwefel", images=images, device=cpu, dtype=dtype)

    origin = potential(torch.zeros(1, dim, dtype=dtype, requires_grad=True))
    torch.testing.assert_close(
        origin.energies,
        torch.tensor([[418.9829 * dim]], dtype=dtype),
        rtol=0.0,
        atol=1e-12,
    )
    torch.testing.assert_close(
        origin.energies_decomposed,
        torch.full((1, dim), 418.9829, dtype=dtype),
        rtol=0.0,
        atol=1e-12,
    )
    if dim == 2:
        assert origin.energies.item() == pytest.approx(837.9658, rel=0.0, abs=1e-12)

    # 420.9687 is the minimizer to 4 decimals: each term is 1.27e-5 above 0 there,
    # with a force of 1.17e-5.
    minimum = potential(torch.full((1, dim), 420.9687, dtype=dtype, requires_grad=True))
    assert abs(minimum.energies.item()) <= 2e-5 * dim
    assert minimum.forces.abs().max().item() <= 2e-5


def test_muller_brown(dtype, device):
    images = process_images(
        str(IMAGES_DIR / "muller_brown.json"), device=device, dtype=dtype
    )
    path = get_path("linear", images=images, device=device, dtype=dtype)
    potential = get_potential("muller_brown", images=images, device=device, dtype=dtype)

    potential_output = potential(
        path(
            torch.tensor(
                [0.0, 0.5, 1.0], requires_grad=True, device=device, dtype=dtype
            )
        ).positions
    )
    assert potential_output.energies.shape == (3, 1)
    assert potential_output.energies.device.type == device.type
    assert potential_output.energies.dtype == dtype
    assert torch.allclose(
        potential_output.energies,
        torch.tensor(
            [[-146.69948920058778], [3.225535000493114], [-80.76774924875772]],
            device=device,
            dtype=dtype,
        ),
        atol=1e-5,
    )
    assert potential_output.energies.grad_fn is not None
    assert potential_output.energies_decomposed is None
    assert potential_output.forces.shape == (3, 2)
    assert potential_output.forces.device.type == device.type
    assert potential_output.forces.dtype == dtype
    assert torch.allclose(
        potential_output.forces,
        torch.tensor(
            [
                [0.0001873538288492682, -0.20449389471367851],
                [-63.037220140249005, -57.82076869131242],
                [-0.048943927961211386, -0.44871341799094555],
            ],
            device=device,
            dtype=dtype,
        ),
        atol=1e-3,
    )
    assert potential_output.forces.grad_fn is not None
    assert potential_output.forces_decomposed is None


def test_wolfe(dtype, device):
    images = process_images(str(IMAGES_DIR / "wolfe.json"), device=device, dtype=dtype)
    path = get_path("linear", images=images, device=device, dtype=dtype)
    potential = get_potential(
        "wolfe_schlegel", images=images, device=device, dtype=dtype
    )

    potential_output = potential(
        path(
            torch.tensor(
                [0.0, 0.5, 1.0], requires_grad=True, device=device, dtype=dtype
            )
        ).positions
    )
    assert potential_output.energies.shape == (3, 1)
    assert potential_output.energies.device.type == device.type
    assert potential_output.energies.dtype == dtype
    assert torch.allclose(
        potential_output.energies,
        torch.tensor(
            [[-63.689565065826244], [-0.09114545207229055], [-67.62452573703426]],
            device=device,
            dtype=dtype,
        ),
        atol=1e-5,
    )
    assert potential_output.energies.grad_fn is not None
    assert potential_output.energies_decomposed is None
    assert potential_output.forces.shape == (3, 2)
    assert potential_output.forces.device.type == device.type
    assert potential_output.forces.dtype == dtype
    assert torch.allclose(
        potential_output.forces,
        torch.tensor(
            [
                [-3.008557396832e-05, -5.382263396704e-05],
                [-3.9575217234134867, -1.077707256251024],
                [-6.58347329536e-06, 1.017568409988e-05],
            ],
            device=device,
            dtype=dtype,
        ),
        atol=1e-3,
    )
    # The endpoints are the minima of the 0.3x surface (Quapp 2005, Eq. 11) to
    # 6 decimals: the force there is below 1e-3 (6e-5 and 1e-5 in exact arithmetic).
    assert potential_output.forces[[0, 2]].norm(dim=-1).max().item() <= 1e-3
    assert potential_output.forces.grad_fn is not None
    assert potential_output.forces_decomposed is None


def test_lennard_jones(dtype, device):
    raw_images = [read(str(IMAGES_DIR / "LJ13.xyz"), index=i) for i in (0, 1, 1)]
    interpolate(raw_images)
    for image in raw_images:
        image.calc = LennardJones()
    images = process_images(str(IMAGES_DIR / "LJ13.xyz"), device=device, dtype=dtype)
    path = get_path("linear", images=images, device=device, dtype=dtype)
    potential = get_potential(
        "lennard_jones", cutoff=3.0, images=images, device=device, dtype=dtype
    )
    potential_output = potential(
        path(
            torch.tensor(
                [0.0, 0.5, 1.0], requires_grad=True, device=device, dtype=dtype
            )
        ).positions
    )
    assert potential_output.energies.shape == (3, 1)
    assert potential_output.energies.device.type == device.type
    assert potential_output.energies.dtype == dtype
    assert torch.allclose(
        potential_output.energies,
        torch.tensor(
            [[image.get_potential_energy()] for image in raw_images],
            device=device,
            dtype=dtype,
        ),
        atol=1e-5,
    )
    assert potential_output.energies.grad_fn is not None
    assert potential_output.energies_decomposed.shape == (3, 78)
    assert potential_output.energies_decomposed.device.type == device.type
    assert potential_output.energies_decomposed.dtype == dtype
    assert torch.allclose(
        potential_output.energies_decomposed.sum(dim=-1, keepdim=True),
        potential_output.energies,
        atol=1e-5,
    )
    assert potential_output.energies_decomposed.grad_fn is not None
    assert potential_output.forces.shape == (3, 39)
    assert potential_output.forces.device.type == device.type
    assert potential_output.forces.dtype == dtype
    assert torch.allclose(
        potential_output.forces,
        torch.tensor(
            [image.get_forces().flatten() for image in raw_images],
            device=device,
            dtype=dtype,
        ),
        atol=1e-3,
    )
    assert potential_output.forces.grad_fn is not None
    assert potential_output.forces_decomposed.shape == (3, 78, 39)
    assert potential_output.forces_decomposed.device.type == device.type
    assert potential_output.forces_decomposed.dtype == dtype
    assert torch.allclose(
        potential_output.forces_decomposed.sum(dim=-2, keepdim=False),
        potential_output.forces,
        atol=1e-5,
    )
    assert potential_output.forces_decomposed.grad_fn is not None

    # Periodic: LJ35 is a 35-atom cell (120 degrees between a and b) whose
    # smallest face-to-face width (2.92) is below the cutoff (3.0), so the
    # sum needs more than one periodic copy of some pairs (2176 terms; ASE's
    # neighbor list holds each of them twice, once in each direction).
    raw_images = [read(str(IMAGES_DIR / "LJ35.xyz"), index=i) for i in (0, 1, 1)]
    interpolate(raw_images, mic=True)
    for image in raw_images:
        image.calc = LennardJones()
    images = process_images(str(IMAGES_DIR / "LJ35.xyz"), device=device, dtype=dtype)
    path = get_path("linear", images=images, device=device, dtype=dtype)
    potential = get_potential(
        "lennard_jones", cutoff=3.0, images=images, device=device, dtype=dtype
    )
    potential_output = potential(
        path(
            torch.tensor(
                [0.0, 0.5, 1.0], requires_grad=True, device=device, dtype=dtype
            )
        ).positions
    )
    assert potential_output.energies.shape == (3, 1)
    assert potential_output.energies.device.type == device.type
    assert potential_output.energies.dtype == dtype
    assert torch.allclose(
        potential_output.energies,
        torch.tensor(
            [[image.get_potential_energy()] for image in raw_images],
            device=device,
            dtype=dtype,
        ),
        atol=1e-5,
    )
    assert potential_output.energies.grad_fn is not None
    assert potential_output.energies_decomposed.shape == (3, 2176)
    assert potential_output.energies_decomposed.device.type == device.type
    assert potential_output.energies_decomposed.dtype == dtype
    assert torch.allclose(
        potential_output.energies_decomposed.sum(dim=-1, keepdim=True),
        potential_output.energies,
        atol=1e-5,
    )
    assert potential_output.energies_decomposed.grad_fn is not None
    assert potential_output.forces.shape == (3, 105)
    assert potential_output.forces.device.type == device.type
    assert potential_output.forces.dtype == dtype
    assert torch.allclose(
        potential_output.forces,
        torch.tensor(
            [image.get_forces().flatten() for image in raw_images],
            device=device,
            dtype=dtype,
        ),
        atol=1e-3,
    )
    assert potential_output.forces.grad_fn is not None
    assert potential_output.forces_decomposed.shape == (3, 2176, 105)
    assert potential_output.forces_decomposed.device.type == device.type
    assert potential_output.forces_decomposed.dtype == dtype
    assert torch.allclose(
        potential_output.forces_decomposed.sum(dim=-2, keepdim=False),
        potential_output.forces,
        atol=1e-5,
    )
    assert potential_output.forces_decomposed.grad_fn is not None


def test_repel(dtype, device):
    class RepelCalculator(Calculator):
        """
        Revised from ASE LennardJones Calculator to use the repulsive potential
        """

        implemented_properties: ClassVar[list[str]] = ["energy", "forces"]

        def __init__(self, alpha=1.7, beta=0.01, cutoff=3.0, **kwargs):
            super().__init__(**kwargs)
            self.alpha = alpha
            self.beta = beta
            self.rc = cutoff
            self.nl = None

        def calculate(self, atoms=None, properties=None, system_changes=None):
            Calculator.calculate(self, atoms, properties, system_changes)

            natoms = len(self.atoms)
            alpha = self.alpha
            beta = self.beta
            rc = self.rc
            if self.nl is None or "numbers" in system_changes:
                self.nl = NeighborList(
                    [rc / 2] * natoms, self_interaction=False, bothways=True
                )
            self.nl.update(self.atoms)
            positions = self.atoms.positions
            cell = self.atoms.cell

            energies = np.zeros(natoms)
            forces = np.zeros((natoms, 3))
            for ii in range(natoms):
                neighbors, offsets = self.nl.get_neighbors(ii)
                cells = np.dot(offsets, cell)
                distance_vectors = positions[neighbors] + cells - positions[ii]
                r = np.linalg.norm(distance_vectors, axis=1)
                r0 = (
                    covalent_radii[self.atoms.numbers[ii]]
                    + covalent_radii[self.atoms.numbers[neighbors]]
                )
                pairwise_energies = np.exp(-alpha * (r - r0) / r0) + beta * r0 / r
                pairwise_energies[r > rc] = 0.0
                pairwise_forces = (
                    -np.exp(-alpha * (r - r0) / r0) * alpha / r0 / r - beta * r0 / r**3
                )
                pairwise_forces[r > rc] = 0.0
                pairwise_energies -= (
                    np.exp(-alpha * (rc - r0) / r0) + beta * r0 / rc
                ) * (r < rc)
                pairwise_forces = pairwise_forces[:, np.newaxis] * distance_vectors
                energies[ii] += 0.5 * pairwise_energies.sum()
                forces[ii] += pairwise_forces.sum(axis=0)
            energy = energies.sum()
            self.results["energy"] = energy
            self.results["forces"] = forces

    raw_images = [read(str(IMAGES_DIR / "LJ13.xyz"), index=i) for i in (0, 1, 1)]
    interpolate(raw_images)
    for image in raw_images:
        image.calc = RepelCalculator()
    images = process_images(str(IMAGES_DIR / "LJ13.xyz"), device=device, dtype=dtype)
    path = get_path("linear", images=images, device=device, dtype=dtype)
    potential = get_potential(
        "repel", cutoff=3.0, images=images, device=device, dtype=dtype
    )
    potential_output = potential(
        path(
            torch.tensor(
                [0.0, 0.5, 1.0], requires_grad=True, device=device, dtype=dtype
            )
        ).positions
    )
    assert potential_output.energies.shape == (3, 1)
    assert potential_output.energies.device.type == device.type
    assert potential_output.energies.dtype == dtype
    assert torch.allclose(
        potential_output.energies,
        torch.tensor(
            [[image.get_potential_energy()] for image in raw_images],
            device=device,
            dtype=dtype,
        ),
        atol=1e-5,
    )
    assert potential_output.energies.grad_fn is not None
    assert potential_output.energies_decomposed.shape == (3, 78)
    assert potential_output.energies_decomposed.device.type == device.type
    assert potential_output.energies_decomposed.dtype == dtype
    assert torch.allclose(
        potential_output.energies_decomposed.sum(dim=-1, keepdim=True),
        potential_output.energies,
        atol=1e-5,
    )
    assert potential_output.energies_decomposed.grad_fn is not None
    assert potential_output.forces.shape == (3, 39)
    assert potential_output.forces.device.type == device.type
    assert potential_output.forces.dtype == dtype
    assert torch.allclose(
        potential_output.forces,
        torch.tensor(
            [image.get_forces().flatten() for image in raw_images],
            device=device,
            dtype=dtype,
        ),
        atol=1e-3,
    )
    assert potential_output.forces.grad_fn is not None
    assert potential_output.forces_decomposed.shape == (3, 78, 39)
    assert potential_output.forces_decomposed.device.type == device.type
    assert potential_output.forces_decomposed.dtype == dtype
    assert torch.allclose(
        potential_output.forces_decomposed.sum(dim=-2, keepdim=False),
        potential_output.forces,
        atol=1e-5,
    )
    assert potential_output.forces_decomposed.grad_fn is not None

    # Periodic: LJ35 is a 35-atom cell (120 degrees between a and b) whose
    # smallest face-to-face width (2.92) is below the cutoff (3.0), so the
    # sum needs more than one periodic copy of some pairs (2176 terms; ASE's
    # neighbor list holds each of them twice, once in each direction).
    raw_images = [read(str(IMAGES_DIR / "LJ35.xyz"), index=i) for i in (0, 1, 1)]
    interpolate(raw_images, mic=True)
    for image in raw_images:
        image.calc = RepelCalculator()
    images = process_images(str(IMAGES_DIR / "LJ35.xyz"), device=device, dtype=dtype)
    path = get_path("linear", images=images, device=device, dtype=dtype)
    potential = get_potential(
        "repel", cutoff=3.0, images=images, device=device, dtype=dtype
    )
    potential_output = potential(
        path(
            torch.tensor(
                [0.0, 0.5, 1.0], requires_grad=True, device=device, dtype=dtype
            )
        ).positions
    )
    assert potential_output.energies.shape == (3, 1)
    assert potential_output.energies.device.type == device.type
    assert potential_output.energies.dtype == dtype
    assert torch.allclose(
        potential_output.energies,
        torch.tensor(
            [[image.get_potential_energy()] for image in raw_images],
            device=device,
            dtype=dtype,
        ),
        atol=1e-5,
    )
    assert potential_output.energies.grad_fn is not None
    assert potential_output.energies_decomposed.shape == (3, 2176)
    assert potential_output.energies_decomposed.device.type == device.type
    assert potential_output.energies_decomposed.dtype == dtype
    assert torch.allclose(
        potential_output.energies_decomposed.sum(dim=-1, keepdim=True),
        potential_output.energies,
        atol=1e-5,
    )
    assert potential_output.energies_decomposed.grad_fn is not None
    assert potential_output.forces.shape == (3, 105)
    assert potential_output.forces.device.type == device.type
    assert potential_output.forces.dtype == dtype
    assert torch.allclose(
        potential_output.forces,
        torch.tensor(
            [image.get_forces().flatten() for image in raw_images],
            device=device,
            dtype=dtype,
        ),
        atol=1e-3,
    )
    assert potential_output.forces.grad_fn is not None
    assert potential_output.forces_decomposed.shape == (3, 2176, 105)
    assert potential_output.forces_decomposed.device.type == device.type
    assert potential_output.forces_decomposed.dtype == dtype
    assert torch.allclose(
        potential_output.forces_decomposed.sum(dim=-2, keepdim=False),
        potential_output.forces,
        atol=1e-5,
    )
    assert potential_output.forces_decomposed.grad_fn is not None


def pair_reference(
    atoms: Atoms, name: str, params: dict[str, float]
) -> tuple[np.ndarray, np.ndarray]:
    """Per-pair energies and forces of popcornn's ``morse`` and ``harmonic``
    potentials, by an explicit loop over atom pairs.

    Pair energies, with :math:`r_0 = R^{cov}_i + R^{cov}_j` the sum of covalent
    radii from ``ase.data.covalent_radii`` (Cordero et al., 2008, Dalton Trans.,
    2832-2838, https://doi.org/10.1039/B801115J):

    - morse: :math:`E_{ij} = (1 - e^{-\\alpha (r_{ij} - r_0)})^2 - 1`, the Morse
      potential (P. M. Morse, 1929, Phys. Rev. 34, 57,
      https://doi.org/10.1103/PhysRev.34.57) with unit well depth, shifted by
      -1 so that the energy vanishes at large separation;
    - harmonic: :math:`E_{ij} = (r_{ij} - r_0)^2 \\,\\sigma((r_{max} - r_{ij}) / skin)`,
      with :math:`\\sigma` the logistic sigmoid.

    Forces use the hand-derived :math:`dE/dr` (independent of autograd):
    morse :math:`2(1 - x)\\alpha x` with :math:`x = e^{-\\alpha (r - r_0)}`;
    harmonic :math:`2(r - r_0)\\sigma + (r - r_0)^2 \\sigma'` with
    :math:`\\sigma' = -\\sigma(1 - \\sigma) / skin`.

    Plain Cartesian distances: non-periodic systems only.

    Parameters
    ----------
    atoms : Atoms
        A non-periodic structure.
    name : str
        ``"morse"`` or ``"harmonic"``.
    params : dict[str, float]
        Exactly ``{"alpha"}`` for morse, or ``{"r_max", "skin"}`` for harmonic.
        Every key is required, so the expected values are pinned by the caller.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Per-pair energies, shape ``(n_pairs,)``, and per-pair forces, shape
        ``(n_pairs, 3 * n_atoms)``, with pairs ordered i < j, i outer (the
        order of ``torch.triu_indices(n, n, offset=1)``).
    """
    required = {"morse": {"alpha"}, "harmonic": {"r_max", "skin"}}
    if atoms.pbc.any():
        msg = "pair_reference uses plain Cartesian distances; got a periodic system."
        raise ValueError(msg)
    if name not in required:
        msg = f"Unknown pair potential {name!r}; expected one of {sorted(required)}."
        raise ValueError(msg)
    if set(params) != required[name]:
        msg = f"{name} needs exactly {sorted(required[name])}, got {sorted(params)}."
        raise ValueError(msg)

    positions = atoms.positions
    n_atoms = len(atoms)
    pair_energies, pair_forces = [], []
    for i in range(n_atoms):
        for j in range(i + 1, n_atoms):
            r0 = covalent_radii[atoms.numbers[i]] + covalent_radii[atoms.numbers[j]]
            d = positions[i] - positions[j]
            r = np.linalg.norm(d)
            if name == "morse":
                x = np.exp(-params["alpha"] * (r - r0))
                energy = (1 - x) ** 2 - 1
                de_dr = 2 * (1 - x) * params["alpha"] * x
            elif name == "harmonic":
                s = 1 / (1 + np.exp(-(params["r_max"] - r) / params["skin"]))
                energy = (r - r0) ** 2 * s
                de_dr = 2 * (r - r0) * s - (r - r0) ** 2 * s * (1 - s) / params["skin"]
            force = np.zeros((n_atoms, 3))
            force[i] = -de_dr * d / r
            force[j] = de_dr * d / r
            pair_energies.append(energy)
            pair_forces.append(force.ravel())
    return np.array(pair_energies), np.array(pair_forces)


@pytest.mark.parametrize("system", ["LJ13.xyz", "T1x.xyz"])
@pytest.mark.parametrize(
    ("name", "params", "reference_params"),
    [
        # `params` goes to popcornn; `reference_params` pins the values the reference
        # must use. The default cases pass {} to popcornn, so they also pin the
        # documented defaults.
        pytest.param("morse", {}, {"alpha": 2.0}, id="morse-default"),
        pytest.param("morse", {"alpha": 1.3}, {"alpha": 1.3}, id="morse-alpha1.3"),
        pytest.param(
            "harmonic", {}, {"r_max": 1.5, "skin": 0.1}, id="harmonic-default"
        ),
        pytest.param(
            "harmonic",
            {"r_max": 2.0, "skin": 0.2},
            {"r_max": 2.0, "skin": 0.2},
            id="harmonic-rmax2-skin0.2",
        ),
    ],
)
def test_pair_potentials(name, params, reference_params, system, dtype, device):
    """Morse and harmonic energies and forces, totals and per pair, against
    ``pair_reference``; Morse totals also against ASE where it applies.

    T1x (C3H8O2) is needed besides LJ13: all LJ13 pairs share one r0, so a
    mismatch between pairs and their r0 would pass on LJ13 alone.
    """
    data = str(IMAGES_DIR / system)
    raw_images = [read(data, index=i) for i in (0, 1, 1)]
    interpolate(raw_images)
    references = [pair_reference(image, name, reference_params) for image in raw_images]
    energies_decomposed_ref = torch.tensor(
        np.stack([e for e, _ in references]), device=device, dtype=dtype
    )
    forces_decomposed_ref = torch.tensor(
        np.stack([f for _, f in references]), device=device, dtype=dtype
    )

    images = process_images(data, device=device, dtype=dtype)
    path = get_path("linear", images=images, device=device, dtype=dtype)
    potential = get_potential(name, images=images, device=device, dtype=dtype, **params)
    output = potential(
        path(
            torch.tensor(
                [0.0, 0.5, 1.0], requires_grad=True, device=device, dtype=dtype
            )
        ).positions
    )

    n_atoms = len(raw_images[0])
    n_pairs = n_atoms * (n_atoms - 1) // 2
    expected = {
        "energies": energies_decomposed_ref.sum(dim=-1, keepdim=True),
        "energies_decomposed": energies_decomposed_ref,
        "forces": forces_decomposed_ref.sum(dim=-2),
        "forces_decomposed": forces_decomposed_ref,
    }
    expected_shapes = {
        "energies": (3, 1),
        "energies_decomposed": (3, n_pairs),
        "forces": (3, 3 * n_atoms),
        "forces_decomposed": (3, n_pairs, 3 * n_atoms),
    }
    for field, reference in expected.items():
        tensor = getattr(output, field)
        assert tensor.shape == expected_shapes[field], field
        assert tensor.device.type == device.type, field
        assert tensor.dtype == dtype, field
        assert tensor.grad_fn is not None, field
        torch.testing.assert_close(
            tensor,
            reference,
            rtol=0.0,
            atol=REFERENCE_TOL[dtype] * reference.abs().max().item(),
            msg=lambda m, field=field: f"{field}: {m}",
        )

    # Ties the Morse formula to third-party code (ASE), where ASE applies: one element.
    # ASE's pair energy eps*e^{rho0(1-d/r0)}(e^{rho0(1-d/r0)}-2) equals the Morse E_ij
    # above when eps=1 and rho0=alpha*r0. rcut1 and rcut2 are in units of r0 and are
    # set out of range, so ASE's smooth cutoff never acts.
    if name == "morse" and len(set(raw_images[0].numbers)) == 1:
        r0 = 2 * covalent_radii[raw_images[0].numbers[0]]
        ase_morse = MorsePotential(
            epsilon=1.0,
            rho0=reference_params["alpha"] * r0,
            r0=r0,
            rcut1=100.0,
            rcut2=101.0,
        )
        ase_energies, ase_forces = [], []
        for image in raw_images:
            image.calc = ase_morse
            ase_energies.append([image.get_potential_energy()])
            ase_forces.append(image.get_forces().flatten())
        for tensor, ase_values in (
            (output.energies, ase_energies),
            (output.forces, ase_forces),
        ):
            reference = torch.tensor(np.array(ase_values), device=device, dtype=dtype)
            torch.testing.assert_close(
                tensor,
                reference,
                rtol=0.0,
                atol=REFERENCE_TOL[dtype] * reference.abs().max().item(),
            )


@pytest.mark.parametrize(
    "device",
    [torch.device("cpu"), torch.device("cuda"), torch.device("cuda", 1)],
    ids=["cpu", "cuda", "cuda1"],
)
def test_uma(dtype, device):
    pytest.skip(reason="Give github an UMA license")
    if device.type == "cuda" and torch.cuda.device_count() <= (device.index or 0):
        pytest.skip(reason=f"{device} is not available, skipping test.")

    # if dtype == torch.float64:
    #     pytest.skip("UMA potential is not supported for float64 due to precision issues.")

    raw_images = [read(str(IMAGES_DIR / "T1x.xyz"), index=i) for i in (0, 1, 1)]
    interpolate(raw_images)
    for image in raw_images:
        image.calc = FAIRChemCalculator(
            pretrained_mlip.get_predict_unit("uma-s-1", device=device.type),
            task_name="omol",
        )
    images = process_images(str(IMAGES_DIR / "T1x.xyz"), device=device, dtype=dtype)
    path = get_path("linear", images=images, device=device, dtype=dtype)
    potential = get_potential(
        "uma",
        model_name="uma-s-1",
        task_name="omol",
        images=images,
        device=device,
        dtype=dtype,
    )
    t = torch.tensor([0.0, 0.5, 1.0], requires_grad=True, device=device, dtype=dtype)
    positions = path(t).positions
    potential_output = potential(positions)
    assert potential_output.energies.shape == (3, 1)
    assert potential_output.energies.device == positions.device
    assert potential_output.energies.dtype == dtype
    assert torch.allclose(
        potential_output.energies,
        torch.tensor(
            [[image.get_potential_energy()] for image in raw_images],
            device=device,
            dtype=dtype,
        ),
        atol=1e-5,
    )
    assert potential_output.energies.grad_fn is not None
    assert potential_output.energies_decomposed is None
    assert potential_output.forces.shape == (3, 39)
    assert potential_output.forces.device == positions.device
    assert potential_output.forces.dtype == dtype
    assert torch.allclose(
        potential_output.forces,
        torch.tensor(
            [image.get_forces().flatten() for image in raw_images],
            device=device,
            dtype=dtype,
        ),
        atol=1e-3 if device.type == "cpu" else 1e-2,
    )
    assert potential_output.forces.grad_fn is not None
    assert potential_output.forces_decomposed is None
    (grad_t,) = torch.autograd.grad(potential_output.energies.sum(), t)
    assert grad_t.device == positions.device

    raw_images = [read(str(IMAGES_DIR / "OC20NEB.xyz"), index=i) for i in (0, 1, 1)]
    interpolate(raw_images)
    for image in raw_images:
        image.calc = FAIRChemCalculator(
            pretrained_mlip.get_predict_unit("uma-s-1", device=device.type),
            task_name="oc20",
        )
    images = process_images(str(IMAGES_DIR / "OC20NEB.xyz"), device=device, dtype=dtype)
    path = get_path("linear", images=images, device=device, dtype=dtype)
    potential = get_potential(
        "uma",
        model_name="uma-s-1",
        task_name="oc20",
        images=images,
        device=device,
        dtype=dtype,
    )
    t = torch.tensor([0.0, 0.5, 1.0], requires_grad=True, device=device, dtype=dtype)
    positions = path(t).positions
    potential_output = potential(positions)
    assert potential_output.energies.shape == (3, 1)
    assert potential_output.energies.device == positions.device
    assert potential_output.energies.dtype == dtype
    assert torch.allclose(
        potential_output.energies,
        torch.tensor(
            [[image.get_potential_energy()] for image in raw_images],
            device=device,
            dtype=dtype,
        ),
        atol=1e-5,
    )
    assert potential_output.energies.grad_fn is not None
    assert potential_output.energies_decomposed is None
    assert potential_output.forces.shape == (3, 42)
    assert potential_output.forces.device == positions.device
    assert potential_output.forces.dtype == dtype
    assert torch.allclose(
        potential_output.forces * ~images.fix_positions,
        torch.tensor(
            [image.get_forces().flatten() for image in raw_images],
            device=device,
            dtype=dtype,
        ),
        atol=1e-3 if device.type == "cpu" else 1e-2,
    )
    assert potential_output.forces.grad_fn is not None
    assert potential_output.forces_decomposed is None


def _uma_calculator(model_name, task_name):
    """Return a FAIRChemCalculator on the CPU for a UMA checkpoint, or skip without its weights."""
    try:
        predictor = pretrained_mlip.get_predict_unit(model_name, device="cpu")
    except Exception as error:  # no Hugging Face access to the UMA weights
        pytest.skip(f"UMA weights are not available: {error}")
    return FAIRChemCalculator(predictor, task_name=task_name)


def _pt111_slab():
    """A 2 x 2 x 3 Pt(111) slab from ase.build.fcc111, with pbc [True, True, False]."""
    slab = fcc111("Pt", size=(2, 2, 3), vacuum=6.0)
    # fairchem-core 2.26's calculator fails on the array in fcc111's info
    # (adsorbate_info), which popcornn does not read.
    slab.info.clear()
    return slab


@pytest.mark.slow
@pytest.mark.parametrize(
    "info", [{}, {"charge": 0, "spin": 0}], ids=["unset", "explicit_spin_0"]
)
def test_uma_by_name_leaves_missing_charge_and_spin_to_fairchem(info):
    """By name, UMA gets the charge and spin the images set, and fairchem's defaults for those missing, as fairchem's own calculator does.

    With neither set, fairchem uses charge 0 and spin multiplicity 1 for
    ``omol``. popcornn used to pass spin 0, UMA's null spin, which on the
    reactant of gg3 moves the energy of uma-s-1p2 by 3.25 eV. An explicit
    spin 0 is passed through unchanged.
    """
    calc = _uma_calculator("uma-s-1p2", "omol")
    frames = read(str(IMAGES_DIR / "T1x.xyz"), index=":")[:2]
    for atoms in frames:
        del atoms.info["charge"], atoms.info["spin"]
        atoms.info.update(info)
    cpu = torch.device("cpu")
    images = process_images(frames, device=cpu, dtype=torch.float32)
    potential = get_potential(
        "uma",
        model_name="uma-s-1p2",
        task_name="omol",
        images=images,
        device=cpu,
        dtype=torch.float32,
    )
    output = potential(images.positions.clone().requires_grad_())
    expected = []
    for atoms in frames:
        reference = atoms.copy()  # fairchem writes its defaults into its info
        reference.calc = calc
        expected.append([reference.get_potential_energy()])
    torch.testing.assert_close(
        output.energies.double(),
        torch.tensor(expected, dtype=torch.float64),
        rtol=0,
        atol=1e-3,
    )


@pytest.mark.slow
def test_uma_by_name_runs_a_slab_with_mixed_pbc():
    """fairchem-core 2.21.0 and later run mixed pbc, such as a slab's [True, True, False]; by name, UMA matches fairchem's calculator."""
    from popcornn.potentials.uma import _FAIRCHEM_MIXED_PBC  # noqa: PLC0415

    version = importlib.metadata.version("fairchem-core")
    if tuple(int(part) for part in version.split(".")[:2]) < _FAIRCHEM_MIXED_PBC:
        pytest.skip(f"fairchem-core {version} cannot run mixed pbc")
    calc = _uma_calculator("uma-s-1p1", "omat")
    slab = _pt111_slab()
    moved = slab.copy()
    moved.positions[0, 0] += 0.1
    cpu = torch.device("cpu")
    images = process_images([slab, moved], device=cpu, dtype=torch.float32)
    assert images.pbc.tolist() == [True, True, False]
    potential = get_potential(
        "uma",
        model_name="uma-s-1p1",
        task_name="omat",
        images=images,
        device=cpu,
        dtype=torch.float32,
    )
    output = potential(images.positions.clone().requires_grad_())
    for i, positions in enumerate(images.positions):
        atoms = slab.copy()
        atoms.positions = positions.double().numpy().reshape(-1, 3)
        atoms.calc = calc
        assert output.energies[i].item() == pytest.approx(
            atoms.get_potential_energy(), rel=0, abs=1e-3
        )
        np.testing.assert_allclose(
            output.forces[i].detach().double().numpy(),
            atoms.get_forces().reshape(-1),
            rtol=0,
            atol=1e-3,
        )


def test_uma_mixed_pbc_raises_on_fairchem_that_cannot_run_it(monkeypatch):
    """Before 2.21.0, fairchem's UMA asserts at its first evaluation that pbc is all True or all False; popcornn raises ValueError when the potential is built, before any model is loaded."""
    from popcornn.potentials import uma  # noqa: PLC0415

    version = importlib.metadata.version
    monkeypatch.setattr(
        importlib.metadata,
        "version",
        lambda name: "2.20.0" if name == "fairchem-core" else version(name),
    )
    cpu = torch.device("cpu")
    slab = _pt111_slab()
    images = process_images([slab, slab.copy()], device=cpu, dtype=torch.float32)
    with pytest.raises(ValueError, match=r"2\.21\.0 or later; fairchem-core 2\.20\.0"):
        get_potential(
            "uma",
            model_name="never-loaded",
            task_name="omat",
            images=images,
            device=cpu,
            dtype=torch.float32,
        )
    uma._check_mixed_pbc(torch.tensor([True, True, True]))
    uma._check_mixed_pbc(torch.tensor([False, False, False]))
    monkeypatch.setattr(importlib.metadata, "version", lambda name: "2.21.0")
    uma._check_mixed_pbc(images.pbc)


@pytest.mark.parametrize(
    "key", ["add_azimuthal_dof", "add_translation_dof", "not_an_option"]
)
def test_potential_rejects_unknown_keyword(key, dtype, device):
    """A key no potential defines raises ``TypeError`` instead of being ignored.

    Covers the rotation/translation flags removed from ``BasePotential`` and
    any other unknown key (0.3.0).
    """
    images = process_images(str(IMAGES_DIR / "sphere.json"), device=device, dtype=dtype)
    with pytest.raises(TypeError, match=key):
        get_potential(
            "sphere", images=images, device=device, dtype=dtype, **{key: True}
        )


@pytest.fixture
def potential_registry():
    """The potential registry, restored after the test so that no registration outlives it.

    The dict is restored in place, since ``popcornn.potentials`` and
    ``base_potential`` hold the same object.
    """
    saved = dict(POTENTIALS)
    yield POTENTIALS
    POTENTIALS.clear()
    POTENTIALS.update(saved)


class Bowl(BasePotential):
    """The energy ``x**2 + y**2``, for registering under test names."""

    def forward(self, positions):
        energies = (positions**2).sum(dim=-1, keepdim=True)
        forces = self.calculate_conservative_forces(energies, positions)
        return PotentialOutput(energies=energies, forces=forces)


def test_registered_potential_is_found_and_runs_in_a_stage(
    potential_registry, cheap_integrator_params
):
    """A class registered with the decorator is returned by ``get_potential``,
    whatever the case of the name, and a stage's ``potential_params`` builds it."""

    @register_potential("Test_Bowl")
    class RegisteredBowl(Bowl):
        pass

    images = process_images(MB_ENDPOINTS, device=CPU, dtype=torch.float64)
    assert potential_registry["test_bowl"] is RegisteredBowl
    for name in ("test_bowl", "TEST_BOWL"):
        potential = get_potential(name, images=images, device=CPU, dtype=torch.float64)
        assert type(potential) is RegisteredBowl
    mep = mb_popcornn(quiet=True)
    mep.optimize_path(mb_stage(cheap_integrator_params, potential="Test_Bowl"))
    assert type(mep.path.potential) is RegisteredBowl


@pytest.mark.parametrize("name", ["uma", "UMA", "orb", "muller_brown"])
def test_register_potential_refuses_a_built_in_name(
    name, potential_registry, monkeypatch
):
    """A built-in name is refused, also while its module is not imported yet,
    which is when only ``BUILTIN_POTENTIALS`` knows it; the refusal does not import the module."""
    monkeypatch.delitem(potential_registry, name.lower(), raising=False)
    module = f"popcornn.potentials.{name.lower()}"
    monkeypatch.delitem(sys.modules, module, raising=False)
    with pytest.raises(ValueError, match="built-in potential's name"):
        register_potential(name)(Bowl)
    assert name.lower() not in potential_registry
    assert module not in sys.modules


def test_a_built_in_class_cannot_take_another_built_in_name(
    potential_registry, monkeypatch
):
    """Only a built-in's own class registers under its name: ``PopcornnMorse``
    under ``"harmonic"`` is refused, also while ``harmonic`` is not imported
    yet and so would otherwise be free to take."""
    monkeypatch.delitem(potential_registry, "harmonic", raising=False)
    monkeypatch.delitem(sys.modules, "popcornn.potentials.harmonic", raising=False)
    with pytest.raises(ValueError, match="built-in potential's name"):
        register_potential("harmonic")(PopcornnMorse)
    assert "harmonic" not in potential_registry


def test_register_potential_again_replaces_with_a_warning(potential_registry, caplog):
    """Registering a user name again replaces the class and warns."""
    register_potential("test_bowl")(Bowl)

    class OtherBowl(Bowl):
        pass

    with caplog.at_level(logging.WARNING, logger="popcornn"):
        register_potential("test_bowl")(OtherBowl)
    assert potential_registry["test_bowl"] is OtherBowl
    assert any("'test_bowl'" in r.getMessage() for r in caplog.records)


def test_register_potential_rejects_bad_input(potential_registry):
    """A name that is not a str, and anything but a ``BasePotential`` subclass, raise."""
    with pytest.raises(TypeError, match="name must be a str"):
        register_potential(3)(Bowl)
    with pytest.raises(TypeError, match=r"@register_potential\('name'\)"):
        register_potential(Bowl)  # the decorator written without its name
    for not_a_potential in (object, int, "Bowl"):
        with pytest.raises(TypeError, match="subclass of BasePotential"):
            register_potential("test_bad")(not_a_potential)
    assert "test_bad" not in potential_registry


@pytest.mark.parametrize("name", ["left", "escaip", "chgnet", "not_a_potential"])
def test_unknown_potential_name_raises(name):
    """A name popcornn does not provide raises a clear ``ValueError`` that lists
    the available names and points to ``register_potential``; ``escaip`` and
    ``chgnet`` were removed (one could not be imported, the other was a stub),
    and so was the ``left`` name of ``leftnet``."""
    images = process_images(
        str(IMAGES_DIR / "sphere.json"), device=torch.device("cpu"), dtype=torch.float64
    )
    with pytest.raises(ValueError, match=f"Unknown potential '{name}'") as error:
        get_potential(
            name, images=images, device=torch.device("cpu"), dtype=torch.float64
        )
    assert "muller_brown" in str(error.value)
    assert "register_potential" in str(error.value)


def test_reloading_a_built_in_module_registers_its_class_again(potential_registry):
    """``importlib.reload`` of a built-in's module (as autoreload does) is not
    refused as a registration under a built-in name; the registry then holds the
    reloaded class. The module's names are put back, since other tests hold its
    original class."""
    module = importlib.import_module("popcornn.potentials.sphere")
    original = dict(vars(module))
    try:
        importlib.reload(module)
        assert module.Sphere is not original["Sphere"]
        assert potential_registry["sphere"] is module.Sphere
    finally:
        vars(module).update(original)


def test_builtin_potentials_are_the_modules_of_the_potentials_folder():
    """The built-in names are the 15 potential modules, which is what a
    new potential module must be added to (and its class decorated)."""
    assert {
        "ani",
        "constant",
        "harmonic",
        "leftnet",
        "lennard_jones",
        "mace",
        "morse",
        "muller_brown",
        "newtonnet",
        "orb",
        "repel",
        "schwefel",
        "sphere",
        "uma",
        "wolfe_schlegel",
    } == BUILTIN_POTENTIALS


@pytest.mark.parametrize("name", sorted(BUILTIN_POTENTIALS))
def test_builtin_name_resolves_to_a_class_of_its_module(name):
    """Each built-in name finds a class defined in the module of that name,
    registered by its own decorator; an MLIP whose package is missing is skipped."""
    try:
        potential_class = _potential_class(name)
    except ImportError as error:
        pytest.skip(f"{name}: {error}")
    assert potential_class.__module__ == f"popcornn.potentials.{name}"
    assert POTENTIALS[name] is potential_class
