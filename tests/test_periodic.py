"""Periodic cells: ``wrap_positions``, the periodic neighbor list, and the pair potentials on it.

Each is compared with ASE: ``ase.geometry.wrap_positions``,
``ase.neighborlist.neighbor_list`` and ``ase.calculators.lj.LennardJones``
(with ``smooth=False``, whose energy shift at the cutoff is popcornn's).
"""

from __future__ import annotations

import math
from collections import defaultdict

import numpy as np
import pytest
import torch
from ase import Atoms
from ase.build import add_adsorbate, bulk, fcc111, molecule
from ase.calculators.lj import LennardJones as ASELennardJones
from ase.data import covalent_radii
from ase.geometry import wrap_positions as ase_wrap_positions
from ase.neighborlist import neighbor_list

from popcornn import Popcornn
from popcornn.potential import get_potential
from popcornn.tools import process_images, radius_graph, wrap_positions

DTYPE = torch.float64
# Limit for float64 rounding, in Å for positions and distances, and relative
# to the largest value (at least 1) for energies and forces. Measured worst on
# CPU (2026-12-07): 1.8e-15 Å for wrapped positions and distances, 1.2e-14
# relative for the energies and forces of up to 876 pair terms.
TOL = 1e-10


def _pt111_slab():
    """The 2 x 2 x 3 Pt(111) slab of ``fcc111``: a 60-degree cell, face-to-face width 4.80 Å in-plane."""
    return fcc111("Pt", size=(2, 2, 3), vacuum=6.0)


def _triclinic():
    """Eight Ar atoms at random positions in a skewed cell (widths 4.46, 4.95 and 7.0 Å)."""
    atoms = Atoms("Ar8", cell=[[6, 0, 0], [4.5, 5, 0], [1, 1, 7]], pbc=True)
    atoms.set_scaled_positions(np.random.default_rng(0).uniform(0, 1, (8, 3)))
    return atoms


def _orthorhombic():
    """Eight Ar atoms at random positions in a 6 x 7 x 8 Å box."""
    rng = np.random.default_rng(1)
    return Atoms(
        "Ar8", positions=rng.uniform(0, 1, (8, 3)) * [6, 7, 8], cell=[6, 7, 8], pbc=True
    )


def _one_atom_fcc():
    """The one-atom primitive cell of fcc Ar, whose only pairs are an atom with its own copies."""
    return bulk("Ar", "fcc", a=5.26)


def _outside_cell():
    """The orthorhombic box with every atom moved several cell vectors outside it."""
    atoms = _orthorhombic()
    atoms.positions += [13.0, -20.0, 3.3]
    return atoms


def _mixed_pbc():
    """The orthorhombic box, periodic along a and c only."""
    atoms = _orthorhombic()
    atoms.pbc = [True, False, True]
    return atoms


# (structure, cutoff in Å): cutoffs below and above half the smallest
# face-to-face width, and above the whole width.
NEIGHBOR_CASES = {
    "pt111_2.9": (_pt111_slab, 2.9),
    "pt111_6": (_pt111_slab, 6.0),
    "triclinic_2": (_triclinic, 2.0),
    "triclinic_9": (_triclinic, 9.0),
    "orthorhombic_4": (_orthorhombic, 4.0),
    "one_atom_fcc_4": (_one_atom_fcc, 4.0),
    "one_atom_fcc_8": (_one_atom_fcc, 8.0),
    "outside_cell_4": (_outside_cell, 4.0),
    "mixed_pbc_5": (_mixed_pbc, 5.0),
}


def _graph(atoms, cutoff, n_copies=1):
    """``radius_graph(method="mic")`` of ``n_copies`` copies of ``atoms`` as one batch."""
    return radius_graph(
        torch.tensor(atoms.positions, dtype=DTYPE)[None].repeat(n_copies, 1, 1),
        torch.tensor(atoms.cell.array, dtype=DTYPE),
        torch.tensor(atoms.pbc),
        cutoff=cutoff,
    )


@pytest.mark.parametrize("pbc", [[True, True, True], [True, False, True]])
@pytest.mark.parametrize("center", [0.0, 0.25, 0.5, 1.0, (0.0, 0.25, 1.0)])
def test_wrap_positions_matches_ase(center, pbc):
    """X.1: the fractional range is ``[center - 0.5, center + 0.5)``, as in ASE, and the output is a periodic copy of the input.

    Before the fix the range was ``[0.5 - center, 1.5 - center)``, and for a
    center that is not a multiple of 0.5 the output was not a periodic copy.
    """
    cell = np.array([[6.0, 0.0, 0.0], [4.5, 5.0, 0.0], [1.0, 1.0, 7.0]])
    positions = np.random.default_rng(2).uniform(-20, 20, (50, 3))
    wrapped = wrap_positions(
        torch.tensor(positions, dtype=DTYPE),
        torch.tensor(cell, dtype=DTYPE),
        torch.tensor(pbc),
        center=torch.tensor(center, dtype=DTYPE)
        if isinstance(center, tuple)
        else center,
    ).numpy()
    reference = ase_wrap_positions(
        positions, cell, pbc, center=np.broadcast_to(center, 3), eps=0
    )
    np.testing.assert_allclose(wrapped, reference, rtol=0, atol=TOL)
    shift = (wrapped - positions) @ np.linalg.inv(cell)
    np.testing.assert_allclose(shift, np.round(shift), rtol=0, atol=TOL)
    np.testing.assert_allclose(shift[:, ~np.array(pbc)], 0, rtol=0, atol=TOL)


@pytest.mark.parametrize("case", list(NEIGHBOR_CASES))
def test_periodic_neighbor_list_matches_ase(case):
    """2.1: every periodic copy within the cutoff, self-images included, each pair once, as in ASE.

    Before the fix each pair had one wrapped copy and no atom had its own
    copies: on the Pt(111) slab, atoms 0 and 3 came out 4.80 Å apart instead
    of 2.77 Å, and the one-atom cell had no pairs at all.
    """
    build, cutoff = NEIGHBOR_CASES[case]
    atoms = build()
    graph = _graph(atoms, cutoff)
    i, j = graph["edge_index"].numpy()
    distance = graph["edge_distance"].numpy()
    vector = graph["edge_distance_vec"].numpy()

    ours = defaultdict(list)
    for a, b, d in zip(i, j, distance, strict=True):
        ours[(min(a, b), max(a, b))].append(d)
    # ASE lists each pair in both directions: keep i < j, and every other
    # copy of an atom with itself (its copies at +n and -n are one pair).
    reference = defaultdict(list)
    for a, b, d in zip(*neighbor_list("ijd", atoms, cutoff), strict=True):
        if a <= b:
            reference[(a, b)].append(d)
    for key in reference:
        if key[0] == key[1]:
            reference[key] = sorted(reference[key])[::2]

    assert ours.keys() == reference.keys()
    for key, d in ours.items():
        np.testing.assert_allclose(sorted(d), sorted(reference[key]), rtol=0, atol=TOL)
    # The vector has the distance as its norm and is x_i - x_j plus whole
    # cell vectors along the periodic directions only.
    np.testing.assert_allclose(
        np.linalg.norm(vector, axis=1), distance, rtol=0, atol=TOL
    )
    shift = (vector - (atoms.positions[i] - atoms.positions[j])) @ np.linalg.inv(
        atoms.cell.array
    )
    np.testing.assert_allclose(shift, np.round(shift), rtol=0, atol=TOL)
    np.testing.assert_allclose(shift[:, ~atoms.pbc], 0, rtol=0, atol=TOL)


def test_periodic_neighbor_list_batches_and_differentiates():
    """2.1: a batch lists each configuration's pairs in order, and the distances are differentiable."""
    atoms = _triclinic()
    single = _graph(atoms, 4.0)
    positions = torch.tensor(atoms.positions, dtype=DTYPE)[None].repeat(3, 1, 1)
    positions.requires_grad_(True)
    batch = radius_graph(
        positions,
        torch.tensor(atoms.cell.array, dtype=DTYPE),
        torch.tensor(atoms.pbc),
        cutoff=4.0,
    )
    n_atoms = len(atoms)
    n_pairs = single["edge_index"].shape[1]
    for n in range(3):
        rows = slice(n * n_pairs, (n + 1) * n_pairs)
        assert torch.equal(
            batch["edge_index"][:, rows], single["edge_index"] + n * n_atoms
        )
        assert torch.equal(batch["edge_distance"][rows], single["edge_distance"])
    (gradient,) = torch.autograd.grad(batch["edge_distance"].sum(), positions)
    assert torch.isfinite(gradient).all()
    assert gradient.abs().sum() > 0


def test_periodic_neighbor_list_needs_cutoff():
    """2.1: with periodic boundary conditions, ``cutoff=None`` has no finite pair list and raises."""
    with pytest.raises(ValueError, match="needs a cutoff"):
        _graph(_pt111_slab(), None)


def _potential(name, atoms, n_images=2, **params):
    """``name`` built on ``n_images`` copies of ``atoms``, in float64 on the CPU, and its images."""
    images = process_images(
        [atoms.copy() for _ in range(n_images)], device="cpu", dtype=DTYPE
    )
    return get_potential(
        name, images=images, device="cpu", dtype=DTYPE, **params
    ), images


def _evaluate(potential, images):
    """Evaluate ``potential`` at the images, and the negative autograd gradient of its energy."""
    positions = images.positions.clone().requires_grad_(True)
    output = potential(positions)
    (gradient,) = torch.autograd.grad(output.energies.sum(), positions)
    return output, -gradient


@pytest.mark.parametrize(
    ("build", "sigma", "epsilon", "cutoff"),
    [
        (_pt111_slab, 2.5, 0.5, 3.0),
        (_pt111_slab, 2.5, 0.5, 6.0),
        (_triclinic, 1.5, 1.0, 9.0),
        (_orthorhombic, 2.0, 1.0, 4.0),
        (_one_atom_fcc, 3.4, 0.0104, 8.5),
        (_mixed_pbc, 2.0, 1.0, 5.0),
    ],
    ids=[
        "pt111_3",
        "pt111_6",
        "triclinic_9",
        "orthorhombic_4",
        "one_atom_fcc",
        "mixed_pbc",
    ],
)
def test_lennard_jones_periodic_matches_ase(build, sigma, epsilon, cutoff):
    """2.1: ``lennard_jones`` in a periodic cell equals ASE's ``LennardJones(smooth=False)`` at the same cutoff.

    Before the fix the Pt(111) slab's energy was 40-46% off at every cutoff.
    """
    atoms = build()
    potential, images = _potential(
        "lennard_jones", atoms, sigma=sigma, epsilon=epsilon, cutoff=cutoff
    )
    output, autograd_forces = _evaluate(potential, images)
    reference = atoms.copy()
    reference.calc = ASELennardJones(
        sigma=sigma, epsilon=epsilon, rc=cutoff, smooth=False
    )
    energy = reference.get_potential_energy()
    forces = reference.get_forces().reshape(-1)
    scale = max(abs(energy), 1.0)
    np.testing.assert_allclose(
        output.energies.detach().numpy(), energy, rtol=TOL, atol=TOL * scale
    )
    force_scale = max(np.abs(forces).max(), 1.0)
    for f in (output.forces, autograd_forces):
        np.testing.assert_allclose(
            f.detach().numpy(),
            np.broadcast_to(forces, f.shape),
            rtol=0,
            atol=TOL * force_scale,
        )
    torch.testing.assert_close(
        output.energies_decomposed.sum(dim=-1, keepdim=True),
        output.energies,
        rtol=TOL,
        atol=TOL * scale,
    )
    torch.testing.assert_close(
        output.forces_decomposed.sum(dim=-2),
        output.forces,
        rtol=0,
        atol=TOL * force_scale,
    )


def test_lennard_jones_one_atom_cell_self_terms_have_zero_force():
    """2.1: a pair of an atom with its own copy adds energy but no force, since the copy moves with the atom."""
    potential, images = _potential(
        "lennard_jones", _one_atom_fcc(), sigma=3.4, epsilon=0.0104, cutoff=8.5
    )
    output, _ = _evaluate(potential, images)
    assert output.energies_decomposed.shape[1] > 0
    assert (output.energies_decomposed != 0).any()
    assert torch.equal(
        output.forces_decomposed, torch.zeros_like(output.forces_decomposed)
    )


def test_lennard_jones_periodic_without_cutoff_raises():
    """2.1: a periodic sum over all copies has no finite value, so ``lennard_jones`` asks for a cutoff."""
    with pytest.raises(ValueError, match="needs a cutoff for periodic images"):
        _potential("lennard_jones", _pt111_slab())


def _repel_reference(atoms, cutoff, alpha=1.7, beta=0.01):
    """``repel``'s energy from ASE's neighbor list: each pair once, shifted to zero at the cutoff."""
    i, j, d = neighbor_list("ijd", atoms, cutoff)
    r0 = covalent_radii[atoms.numbers[i]] + covalent_radii[atoms.numbers[j]]

    def term(r):
        return np.exp(-alpha * (r - r0) / r0) + beta * r0 / r

    # Each pair appears twice in the neighbor list.
    return 0.5 * np.sum(term(d) - term(cutoff))


@pytest.mark.parametrize("cutoff", [None, 3.0])
def test_repel_periodic(cutoff):
    """2.1: periodic ``repel`` sums every copy within the cutoff; without one it uses its documented default.

    The default, ``(1 + ln(100) / alpha) * max r0``, is where the
    exponential term of the pair with the largest ``r0`` has fallen to 1% of
    its value at ``r0``; for Pt (r0 = 2.72 Å) it is 10.09 Å.
    """
    atoms = _pt111_slab()
    add_adsorbate(atoms, "H", 1.5, position=(5.4, 0.2))
    params = {} if cutoff is None else {"cutoff": cutoff}
    potential, images = _potential("repel", atoms, **params)
    expected_cutoff = (
        (1 + math.log(100) / 1.7) * 2 * covalent_radii[78] if cutoff is None else cutoff
    )
    assert potential.cutoff == pytest.approx(expected_cutoff, rel=1e-12)
    output, autograd_forces = _evaluate(potential, images)
    energy = _repel_reference(atoms, expected_cutoff)
    np.testing.assert_allclose(
        output.energies.detach().numpy(), energy, rtol=TOL, atol=0
    )
    torch.testing.assert_close(output.forces, autograd_forces, rtol=0, atol=TOL)


def test_repel_default_cutoff_gas_phase_is_none():
    """Without periodic boundary conditions, ``repel``'s default stays None: every pair, as in production runs."""
    potential, _ = _potential("repel", molecule("CH3CH2OH"))
    assert potential.cutoff is None


@pytest.mark.parametrize("name", ["lennard_jones", "repel"])
def test_pair_potentials_with_configurations_without_pairs(name):
    """A configuration with no pair inside the cutoff gets energy 0 and keeps its row.

    Before, a batch with no pair inside the cutoff raised ``RuntimeError``
    in ``to_dense_batch``, and one whose last configurations had none lost
    their rows.
    """
    atoms = molecule("H2O")
    potential, images = _potential(name, atoms, n_images=3, cutoff=1.5)
    positions = images.positions.clone()
    positions[1:] *= 3.0  # configurations 1 and 2 are spread beyond the cutoff
    output = potential(positions)
    assert output.energies.shape == (3, 1)
    assert output.forces.shape == (3, 9)
    assert output.energies[0, 0] != 0
    assert torch.equal(output.energies[1:], torch.zeros(2, 1, dtype=DTYPE))
    assert torch.equal(output.forces[1:], torch.zeros(2, 9, dtype=DTYPE))
    output = potential(positions[1:])
    assert output.energies.shape == (2, 1)
    assert output.energies_decomposed.shape == (2, 0)
    assert output.forces_decomposed.shape == (2, 0, 9)
    assert torch.equal(output.forces, torch.zeros(2, 9, dtype=DTYPE))


def test_repel_geodesic_stage_runs_on_a_periodic_slab(cheap_integrator_params):
    """2.1: the default first stage (``repel`` with ``geodesic``, no cutoff) runs on a periodic slab."""
    reactant = _pt111_slab()
    add_adsorbate(reactant, "H", 1.5, position=(5.4, 0.2))
    product = reactant.copy()
    product.positions[-1] += [0.6, 0, 0]
    product.wrap()
    reaction_path = Popcornn(
        images=[reactant, product],
        path_params={"name": "mlp", "width": 8, "depth": 2},
        device="cpu",
        dtype="float64",
    )
    converged = reaction_path.optimize_path(
        {
            "potential_params": {"name": "repel"},
            "integrator_params": {
                **cheap_integrator_params,
                "integrate_gradient": False,
                "loss_names": ["geodesic"],
            },
            "optimizer_params": {"optimizer": {"name": "adam", "lr": 0.01}},
            "num_optimizer_iterations": 2,
        }
    )
    assert converged == [False]
    assert all(
        np.isfinite(atoms.positions).all()
        for atoms in reaction_path.get_discrete_path()
    )
