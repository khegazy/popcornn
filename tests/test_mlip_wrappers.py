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


# ---------------------------------------------------------------------------
# orb: the graph orb-models builds, compared with ORBCalculator.
# ---------------------------------------------------------------------------

# Orb models by name, with the architecture that orb-models' loader builds
# for each, so that random weights for it can be saved without a download.
_ORB_ARCHITECTURES = {
    "orb-v3-direct-20-omat": ("orb_v3_direct_architecture", {}),
    "orb-v3-conservative-20-omat": ("orb_v3_conservative_architecture", {}),
    "orb-v3-conservative-omol": (
        "orb_v3_conservative_architecture",
        {"has_charge_spin_cond": True, "has_stress": True},
    ),
}


@pytest.fixture(scope="module")
def orb_weights(tmp_path_factory):
    """Random weights for the architectures of ``_ORB_ARCHITECTURES``, by model name."""
    pretrained = pytest.importorskip("orb_models.forcefield.pretrained")
    directory = tmp_path_factory.mktemp("orb")
    paths = {}
    for name, (architecture, kwargs) in _ORB_ARCHITECTURES.items():
        torch.manual_seed(0)
        paths[name] = directory / f"{name}.ckpt"
        torch.save(
            getattr(pretrained, architecture)(**kwargs).state_dict(), paths[name]
        )
    return paths


class _OrbReference:
    """``ORBCalculator`` on the model and adapter that orb-models' loader returns, in ``dtype``."""

    def __init__(self, name, path, dtype):
        from orb_models.forcefield import pretrained  # noqa: PLC0415
        from orb_models.forcefield.inference.calculator import (  # noqa: PLC0415
            ORBCalculator,
        )

        self.dtype = dtype
        precision = "float64" if dtype == torch.float64 else "float32-highest"
        with self._default_dtype():
            model, adapter = pretrained.ORB_PRETRAINED_MODELS[name](
                weights_path=str(path), device="cpu", precision=precision, compile=False
            )
        self.calc = ORBCalculator(model, adapter, device="cpu")

    def _default_dtype(self):
        """The default dtype orb-models' loader leaves set, as its users run the calculator."""
        return _DefaultDtype(self.dtype)

    def __call__(self, atoms, positions=None):
        """The calculator's energy and forces on ``atoms``, at ``positions`` if given."""
        atoms = atoms.copy()
        if positions is not None:
            atoms.positions = positions.reshape(-1, 3)
        atoms.calc = self.calc
        with self._default_dtype():
            return atoms.get_potential_energy(), atoms.get_forces().reshape(-1)


class _DefaultDtype:
    """Context manager: torch's default dtype inside the block."""

    def __init__(self, dtype):
        self.dtype = dtype

    def __enter__(self):
        self.previous = torch.get_default_dtype()
        torch.set_default_dtype(self.dtype)

    def __exit__(self, *args):
        torch.set_default_dtype(self.previous)


def _orb_frames(system, charge_and_spin):
    """Three configurations of a molecule, a dense cluster or a periodic box, as ``ase.Atoms``."""
    if system == "molecule":
        atoms = molecule("CH3CH2OH")
    elif system == "cluster":
        atoms = _water_cluster(3)
    else:
        atoms = _periodic_ethanol()
    if charge_and_spin:
        atoms.info.update(charge=0, spin=1)
    rng = np.random.default_rng(1)
    frames = [atoms.copy() for _ in range(3)]
    for frame in frames[1:]:
        frame.positions += rng.normal(scale=0.05, size=frame.positions.shape)
    if system == "periodic":
        frames[2].positions += [3.0, 0.0, 0.0]  # across the face at x = 12 Å
    return frames


@pytest.mark.parametrize(
    "system",
    ["molecule", pytest.param("cluster", marks=pytest.mark.slow), "periodic"],
)
@pytest.mark.parametrize("use_autograd", [False, True])
@pytest.mark.parametrize("name", list(_ORB_ARCHITECTURES))
def test_orb_matches_orb_calculator(name, use_autograd, system, orb_weights):
    """``name: orb`` gives ORBCalculator's energy and forces, with forces that can be differentiated.

    The cluster has atoms with more than 20 neighbors within the 6 Å cutoff,
    so the model's nearest-20 neighbor selection applies; the periodic box
    has a configuration that crosses a cell face. Direct forces
    (``use_autograd=False`` on a direct model) are compared with the
    calculator's; the negative gradient of the energy (``use_autograd=True``
    or a conservative model) with a central difference of the calculator's
    energy along a fixed direction, and its derivative with a central
    difference of the calculator's forces.
    """
    from ase.neighborlist import neighbor_list  # noqa: PLC0415

    dtype = torch.float64
    reference = _OrbReference(name, orb_weights[name], dtype)
    frames = _orb_frames(system, charge_and_spin=name.endswith("omol"))
    if system == "cluster":
        assert np.bincount(neighbor_list("i", frames[0], 6.0)).max() > 20
    images = process_images(frames[:1] * 2, device=CPU, dtype=dtype)
    potential = get_potential(
        "orb",
        model_name=name,
        model_path=str(orb_weights[name]),
        use_autograd=use_autograd,
        images=images,
        device=CPU,
        dtype=dtype,
    )
    assert torch.get_default_dtype() == torch.float32  # put back after loading
    x = torch.tensor(
        np.array([frame.positions.reshape(-1) for frame in frames]),
        dtype=dtype,
        requires_grad=True,
    )
    output = potential(x)
    assert torch.get_default_dtype() == torch.float32
    assert output.energies.shape == (3, 1)
    assert output.energies.dtype == output.forces.dtype == dtype
    assert output.forces.grad_fn is not None
    direct = name.startswith("orb-v3-direct") and not use_autograd
    for i, frame in enumerate(frames):
        energy, forces = reference(frame)
        assert output.energies[i].item() == pytest.approx(energy, rel=0, abs=1e-9)
        if direct or "conservative" in name:
            np.testing.assert_allclose(
                output.forces[i].detach().numpy(), forces, rtol=0, atol=1e-8
            )

    x0 = x[0].detach().numpy()
    direction = np.cos(np.arange(len(x0)))
    direction /= np.linalg.norm(direction)
    step = 1e-4
    plus, minus = (reference(frames[0], x0 + s * step * direction) for s in (1, -1))
    if name.startswith("orb-v3-direct"):
        # The calculator's forces are the direct ones, so the derivative of
        # the wrapper's forces is checked against its own forces; their
        # Jacobian need not be symmetric, so as u . J v with another u.
        other = np.sin(np.arange(len(x0)))
        (vjp,) = torch.autograd.grad(
            output.forces[0] @ torch.as_tensor(other, dtype=dtype), x
        )
        shifted = [
            potential(
                torch.tensor(
                    (x0 + s * step * direction)[None], dtype=dtype, requires_grad=True
                )
            ).forces[0]
            for s in (1, -1)
        ]
        finite_difference = (
            (shifted[0] - shifted[1]).detach().numpy() @ other / (2 * step)
        )
        assert vjp[0].numpy() @ direction == pytest.approx(
            finite_difference, rel=1e-5, abs=1e-8
        )
    else:
        (hvp,) = torch.autograd.grad(
            output.forces[0] @ torch.as_tensor(direction, dtype=dtype), x
        )
        finite_difference = (plus[1] - minus[1]) / (2 * step)
        np.testing.assert_allclose(
            hvp[0].numpy(),
            finite_difference,
            rtol=0,
            atol=1e-5 * np.abs(finite_difference).max(),
        )
    if not direct:
        slope = -(plus[0] - minus[0]) / (2 * step)
        assert output.forces[0].detach().numpy() @ direction == pytest.approx(
            slope, rel=1e-6, abs=1e-8
        )


def test_orb_in_float32(orb_weights):
    """In float32 the model runs in float32, and matches ORBCalculator to single precision."""
    name = "orb-v3-conservative-20-omat"
    reference = _OrbReference(name, orb_weights[name], torch.float32)
    frames = _orb_frames("molecule", charge_and_spin=False)
    images = process_images(frames[:1] * 2, device=CPU, dtype=torch.float32)
    potential = get_potential(
        "orb",
        model_name=name,
        model_path=str(orb_weights[name]),
        images=images,
        device=CPU,
        dtype=torch.float32,
    )
    assert next(potential.model.parameters()).dtype == torch.float32
    x = torch.tensor(
        np.array([frame.positions.reshape(-1) for frame in frames]),
        dtype=torch.float32,
        requires_grad=True,
    )
    output = potential(x)
    assert output.energies.dtype == output.forces.dtype == torch.float32
    for i, frame in enumerate(frames):
        energy, forces = reference(frame)
        assert output.energies[i].item() == pytest.approx(energy, rel=0, abs=1e-4)
        np.testing.assert_allclose(
            output.forces[i].detach().numpy(), forces, rtol=0, atol=1e-4
        )


def test_orb_on_a_path(orb_weights):
    """On an MLP path, a loss of the energies and forces backpropagates to the path's weights only."""
    from popcornn.paths import get_path  # noqa: PLC0415

    name = "orb-v3-conservative-20-omat"
    reactant = molecule("CH3CH2OH")
    product = reactant.copy()
    product.positions[3] += [0.3, 0.0, 0.0]
    images = process_images([reactant, product], device=CPU, dtype=torch.float64)
    path = get_path("mlp", images=images, device=CPU, dtype=torch.float64)
    potential = get_potential(
        "orb",
        model_name=name,
        model_path=str(orb_weights[name]),
        images=images,
        device=CPU,
        dtype=torch.float64,
    )
    path.set_potential(potential)
    t = torch.linspace(0, 1, 5, dtype=torch.float64).requires_grad_(True)
    output = path(t, return_energies=True, return_forces=True)
    (output.energies.sum() + output.forces.square().sum()).backward()
    gradients = [p.grad for p in path.parameters() if p.requires_grad]
    assert gradients
    assert all(g is not None and torch.isfinite(g).all() for g in gradients)
    assert all(w.grad is None for w in potential.model.parameters())


def test_orb_needs_charge_and_spin_for_omol(orb_weights):
    """A model conditioned on charge and spin raises when the images do not set them, as ORBCalculator does."""
    name = "orb-v3-conservative-omol"
    images = process_images([molecule("CH3CH2OH")] * 2, device=CPU, dtype=torch.float64)
    with pytest.raises(ValueError, match=r"atoms\.info\['charge'\]"):
        get_potential(
            "orb",
            model_name=name,
            model_path=str(orb_weights[name]),
            images=images,
            device=CPU,
            dtype=torch.float64,
        )


def test_orb_rejects_unknown_model_name():
    """An unknown model name raises ``ValueError`` listing orb-models' names."""
    pytest.importorskip("orb_models.forcefield.pretrained")
    images = process_images([molecule("H2O")] * 2, device=CPU, dtype=torch.float64)
    with pytest.raises(ValueError, match="orb-v3-conservative-inf-omat"):
        get_potential(
            "orb",
            model_name="orb-v0",
            images=images,
            device=CPU,
            dtype=torch.float64,
        )


def test_orb_needs_model_name():
    """A model file alone, as the wrapper took before orb-models 0.6, raises ``ValueError``; no orb-models needed."""
    images = process_images([molecule("H2O")] * 2, device=CPU, dtype=torch.float64)
    with pytest.raises(ValueError, match="needs model_name"):
        get_potential(
            "orb",
            model_path="orb_model.pt",
            images=images,
            device=CPU,
            dtype=torch.float64,
        )


def test_orb_rejects_mixed_pbc():
    """Images periodic along some cell vectors but not all raise ``ValueError`` before the model is loaded."""
    atoms = _periodic_ethanol()
    atoms.pbc = [True, True, False]
    images = process_images([atoms, atoms], device=CPU, dtype=torch.float64)
    with pytest.raises(ValueError, match="all True or all False"):
        get_potential(
            "orb",
            model_name="orb-v3-conservative-inf-omat",
            images=images,
            device=CPU,
            dtype=torch.float64,
        )
