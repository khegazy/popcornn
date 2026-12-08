"""Tests of the MLIP wrappers' own routes (``name: mace``, ``orb``, ``newtonnet``, ``ani``, ``leftnet``).

Each test skips when the package it needs is not installed. The checks that
run before a model is loaded (periodic images, unsupported elements) need
only the wrapper's module, so most of them run without the MLIP package.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from ase.build import molecule

from popcornn.potentials import get_potential
from popcornn.tools import process_images

CPU = torch.device("cpu")


def _periodic_ethanol():
    """Ethanol in a 12 Å periodic box, straddling the face at x = 12 Å."""
    atoms = molecule("CH3CH2OH")
    atoms.center()
    atoms.positions += [12.0 - atoms.positions[:, 0].mean(), 6.0, 6.0]
    atoms.cell = np.eye(3) * 12.0
    atoms.pbc = True
    return atoms


def _random_mace_model():
    """A small MACE model with random weights for H, C, N and O (no download)."""
    from e3nn import o3  # noqa: PLC0415
    from mace import modules  # noqa: PLC0415

    torch.manual_seed(0)
    return modules.ScaleShiftMACE(
        r_max=5.0,
        num_bessel=8,
        num_polynomial_cutoff=5,
        max_ell=2,
        interaction_cls=modules.interaction_classes[
            "RealAgnosticResidualInteractionBlock"
        ],
        interaction_cls_first=modules.interaction_classes[
            "RealAgnosticResidualInteractionBlock"
        ],
        num_interactions=2,
        num_elements=4,
        hidden_irreps=o3.Irreps("16x0e+16x1o"),
        MLP_irreps=o3.Irreps("16x0e"),
        gate=torch.nn.functional.silu,
        atomic_energies=np.array([-13.6, -1029.0, -1484.0, -2041.0]),
        avg_num_neighbors=8.0,
        atomic_numbers=[1, 6, 7, 8],
        correlation=3,
        radial_type="bessel",
        atomic_inter_scale=1.0,
        atomic_inter_shift=0.0,
    ).double()


# ---------------------------------------------------------------------------
# Periodic images: the routes without periodic neighbors raise.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "module"),
    [
        ("mace", None),  # the check runs before mace-torch is needed
        ("leftnet", None),  # the check runs before the LEFTNet code is needed
        ("newtonnet", "newtonnet"),
        ("ani", "torchani"),
    ],
)
@pytest.mark.parametrize("pbc", [[True, True, True], [True, True, False]])
def test_model_path_routes_reject_periodic_images(name, module, pbc, tmp_path):
    """A wrapper without periodic neighbors raises for periodic images before it loads its model."""
    if module is not None:
        pytest.importorskip(module)
    atoms = _periodic_ethanol()
    atoms.pbc = pbc
    images = process_images([atoms, atoms], device=CPU, dtype=torch.float64)
    with pytest.raises(ValueError, match="periodic"):
        get_potential(
            name,
            model_path=str(tmp_path / "never_loaded.model"),
            images=images,
            device=CPU,
            dtype=torch.float64,
        )


def test_mace_calculator_route_takes_periodic_images():
    """A MACECalculator handles periodic images, with the energy unchanged when the molecule crosses a cell face."""
    pytest.importorskip("mace")
    from mace.calculators import MACECalculator  # noqa: PLC0415

    calc = MACECalculator(
        models=_random_mace_model(), device="cpu", default_dtype="float64"
    )
    reactant = _periodic_ethanol()
    product = reactant.copy()
    product.positions += [5.0, 0.0, 0.0]
    images = process_images([reactant, product], device=CPU, dtype=torch.float64)
    potential = get_potential(
        calculator=calc, images=images, device=CPU, dtype=torch.float64
    )
    # Rigid translations along x, across the face at x = 12 Å, wrapped as the
    # path wraps them.
    shifts = np.linspace(0.0, 5.0, 6)
    frames = []
    for shift in shifts:
        frame = reactant.copy()
        frame.positions += [shift, 0.0, 0.0]
        frame.wrap()
        frames.append(frame)
    positions = torch.tensor(
        np.array([frame.positions.reshape(-1) for frame in frames]),
        dtype=torch.float64,
        requires_grad=True,
    )
    output = potential(positions)
    reference = []
    for frame in frames:
        frame.calc = calc
        reference.append(frame.get_potential_energy())
    np.testing.assert_allclose(
        output.energies.detach().numpy().reshape(-1), reference, rtol=0, atol=1e-8
    )
    # A rigid translation in a box larger than twice the cutoff leaves the
    # energy unchanged.
    np.testing.assert_allclose(reference, reference[0], rtol=0, atol=1e-8)


# ---------------------------------------------------------------------------
# mace: no neighbor cap.
# ---------------------------------------------------------------------------


def _water_cluster(n, spacing=3.1, seed=0):
    """``n**3`` randomly rotated water molecules on a cubic grid, not periodic."""
    from ase import Atoms  # noqa: PLC0415

    rng = np.random.default_rng(seed)
    cluster = Atoms()
    for index in np.ndindex(n, n, n):
        water = molecule("H2O")
        water.rotate(rng.uniform(0, 360), rng.normal(size=3))
        water.translate(np.array(index) * spacing)
        cluster += water
    return cluster


def test_mace_by_name_keeps_every_neighbor(tmp_path):
    """``name: mace`` matches MACECalculator on a cluster whose atoms have more than 32 neighbors within ``r_max``.

    ``radius_graph`` keeps at most 32 neighbors per atom by default; with
    that cap the energy here is off by 2e-2 eV and the forces by up to
    7e-2 eV/Å.
    """
    pytest.importorskip("mace")
    from ase.neighborlist import neighbor_list  # noqa: PLC0415
    from mace.calculators import MACECalculator  # noqa: PLC0415
    from torch_geometric.nn import radius_graph  # noqa: PLC0415

    try:
        radius_graph(torch.zeros(2, 3), r=1.0)
    except ImportError as error:  # neither pyg-lib nor torch-cluster
        pytest.skip(str(error))
    model = _random_mace_model()
    path = tmp_path / "random.model"
    torch.save(model, path)
    cluster = _water_cluster(3)
    neighbors = np.bincount(neighbor_list("i", cluster, model.r_max.item()))
    assert neighbors.max() > 32

    images = process_images([cluster, cluster], device=CPU, dtype=torch.float64)
    potential = get_potential(
        "mace", model_path=str(path), images=images, device=CPU, dtype=torch.float64
    )
    positions = images.positions.clone().requires_grad_(True)
    output = potential(positions)
    cluster.calc = MACECalculator(models=model, device="cpu", default_dtype="float64")
    for i in range(len(positions)):
        assert output.energies[i].item() == pytest.approx(
            cluster.get_potential_energy(), rel=0, abs=1e-9
        )
        np.testing.assert_allclose(
            output.forces[i].detach().numpy(),
            cluster.get_forces().reshape(-1),
            rtol=0,
            atol=1e-9,
        )


# ---------------------------------------------------------------------------
# leftnet: H, C, N and O only.
# ---------------------------------------------------------------------------


def test_leftnet_rejects_other_elements(tmp_path):
    """leftnet raises for elements outside H, C, N and O, naming them, before it loads its model."""
    atoms = molecule("CH3CH2OH")
    atoms.symbols[0] = "S"
    atoms.symbols[3] = "F"
    images = process_images([atoms, atoms], device=CPU, dtype=torch.float64)
    with pytest.raises(ValueError, match=r"H, C, N and O.*contain F, S\.$"):
        get_potential(
            "leftnet",
            model_path=str(tmp_path / "never_loaded.pt"),
            images=images,
            device=CPU,
            dtype=torch.float64,
        )


def test_leftnet_takes_h_c_n_o(tmp_path):
    """A molecule of H, C, N and O passes the element check and gets as far as loading the model."""
    atoms = molecule("CH3CONH2")  # acetamide: H, C, N and O
    images = process_images([atoms, atoms], device=CPU, dtype=torch.float64)
    with pytest.raises(FileNotFoundError):
        get_potential(
            "leftnet",
            model_path=str(tmp_path / "missing.pt"),
            images=images,
            device=CPU,
            dtype=torch.float64,
        )
