"""Tests of ASE calculators as potentials (``potential_params: {calculator: calc}``).

popcornn runs a calculator only natively: it runs the calculator's own
PyTorch model and differentiates it exactly, for the calculators of UMA, MACE
and NewtonNet, and raises for any other. The tests that run in CI use
``PopcornnLennardJonesCalculator`` (tests/__init__.py), which the
``native_lennard_jones`` fixture registers as a native calculator; the real
native routes are checked at the end of this file, where their packages and
weights are available.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from ase.calculators.emt import EMT
from ase.calculators.singlepoint import SinglePointCalculator
from ase.constraints import FixAtoms
from ase.io import read, write

from popcornn import Popcornn
from popcornn.potential import POTENTIALS, get_potential
from popcornn.tools import process_images
from tests import IMAGES_DIR, NativeLennardJones

LJ13 = str(IMAGES_DIR / "LJ13.xyz")
CPU = torch.device("cpu")
PATH = {"name": "mlp", "width": 8, "depth": 2}


def _stage(cheap_integrator_params, potential_params, **integrator_params):
    """A one-iteration pvre stage on ``potential_params``."""
    return {
        "potential_params": potential_params,
        "integrator_params": {
            **cheap_integrator_params,
            "loss_names": "pvre",
            **integrator_params,
        },
        "optimizer_params": {"optimizer": {"name": "adam", "lr": 0.01}},
        "num_optimizer_iterations": 1,
    }


# ---------------------------------------------------------------------------
# Which calculators popcornn takes.
# ---------------------------------------------------------------------------


def test_other_calculators_raise():
    """A calculator popcornn cannot run natively raises, naming the ones it can."""
    images = process_images(LJ13, device=CPU, dtype=torch.float64)
    with pytest.raises(TypeError, match=r"cannot use EMT as a potential.*FAIRChem"):
        get_potential(calculator=EMT(), images=images, device=CPU, dtype=torch.float64)
    atoms = read(LJ13)
    with pytest.raises(TypeError, match="SinglePointCalculator holds stored results"):
        get_potential(
            calculator=SinglePointCalculator(atoms, energy=0.0),
            images=images,
            device=CPU,
            dtype=torch.float64,
        )


def test_a_later_stage_with_another_calculator_fails_before_any_stage_runs(
    cheap_integrator_params,
):
    reaction_path = Popcornn(images=LJ13, path_params=PATH, device="cpu", quiet=True)
    with pytest.raises(TypeError, match="cannot use EMT") as info:
        reaction_path.optimize_path(
            _stage(cheap_integrator_params, {"name": "lennard_jones"}),
            _stage(cheap_integrator_params, {"calculator": EMT()}),
        )
    assert any("stage 1" in note for note in info.value.__notes__)
    assert reaction_path.converged is None  # no stage ran


def test_subclass_that_overrides_calculate_raises(native_lennard_jones):
    """A subclass of a native calculator class with its own calculate is refused.

    Running the parent's model natively would silently drop the override, for
    example a restraint that is zero at the reactant, where popcornn's check
    compares the two. A subclass that changes nothing about the energy is run
    natively.
    """

    class Restrained(native_lennard_jones):
        def calculate(self, *args, **kwargs):
            super().calculate(*args, **kwargs)

    images = process_images(LJ13, device=CPU, dtype=torch.float64)
    with pytest.raises(TypeError, match="overrides calculate"):
        get_potential(
            calculator=Restrained(), images=images, device=CPU, dtype=torch.float64
        )
    # The same override set on the calculator object itself.
    calc = native_lennard_jones()
    calc.get_forces = lambda atoms=None: None
    with pytest.raises(TypeError, match="overrides get_forces"):
        get_potential(calculator=calc, images=images, device=CPU, dtype=torch.float64)

    class Renamed(native_lennard_jones):
        """Changes nothing about the energy."""

    potential = get_potential(
        calculator=Renamed(), images=images, device=CPU, dtype=torch.float64
    )
    assert type(potential) is NativeLennardJones


def test_failing_native_route_raises(monkeypatch, native_lennard_jones):
    """A native potential that raises, disagrees with its calculator, or cannot be differentiated is an error, not a fallback."""
    images = process_images(LJ13, device=CPU, dtype=torch.float64)

    def build(potential_class):
        monkeypatch.setitem(POTENTIALS, "test_lennard_jones", potential_class)
        return get_potential(
            calculator=native_lennard_jones(),
            images=images,
            device=CPU,
            dtype=torch.float64,
        )

    class Broken(NativeLennardJones):
        def forward(self, positions):
            raise RuntimeError("the model changed")

    with pytest.raises(RuntimeError, match="the model changed") as info:
        build(Broken)
    assert any("which it runs itself" in note for note in info.value.__notes__)

    class Doubled(NativeLennardJones):
        def forward(self, positions):
            output = super().forward(positions)
            output.energies = 2 * output.energies
            return output

    with pytest.raises(ValueError, match="differs from the calculator"):
        build(Doubled)

    class Detached(NativeLennardJones):
        def forward(self, positions):
            output = super().forward(positions)
            output.forces = output.forces.detach()
            return output

    with pytest.raises(ValueError, match="cannot be differentiated"):
        build(Detached)


def test_calculator_is_not_registered_with_the_path(native_lennard_jones):
    """The calculator stays outside the module tree: no parameters, no state_dict keys.

    The calculator holds an ``nn.Module`` whose weight requires gradients; it
    must not become a parameter the optimizer updates.
    """
    calc = native_lennard_jones()
    calc.model = torch.nn.Linear(1, 1, dtype=torch.float64)
    images = process_images(LJ13, device=CPU, dtype=torch.float64)
    reaction_path = Popcornn(
        images=LJ13, path_params=PATH, device="cpu", dtype="float64", quiet=True
    )
    n_params = sum(p.numel() for p in reaction_path.path.parameters())
    keys = set(reaction_path.path.state_dict())
    potential = get_potential(
        calculator=calc, images=images, device=CPU, dtype=torch.float64
    )
    assert potential.calculator is calc
    reaction_path.path.set_potential(potential)
    assert sum(p.numel() for p in reaction_path.path.parameters()) == n_params
    assert set(reaction_path.path.state_dict()) == keys


@pytest.mark.parametrize(
    "potential_params",
    [{}, {"name": None}, {"name": "lennard_jones", "calculator": EMT()}],
    ids=["neither", "none", "both"],
)
def test_stage_needs_name_or_calculator(potential_params):
    reaction_path = Popcornn(
        images=LJ13, path_params=PATH, device="cpu", dtype="float64", quiet=True
    )
    with pytest.raises(ValueError, match="either"):
        reaction_path.optimize_path(
            {
                "potential_params": potential_params,
                "integrator_params": {"loss_names": "pvre"},
                "optimizer_params": {"optimizer": {"name": "adam", "lr": 0.01}},
            }
        )


@pytest.mark.parametrize(
    "kwargs",
    [{}, {"name": "lennard_jones", "calculator": EMT()}],
    ids=["neither", "both"],
)
def test_get_potential_needs_name_or_calculator(kwargs):
    images = process_images(LJ13, device=CPU, dtype=torch.float64)
    with pytest.raises(ValueError, match="either"):
        get_potential(images=images, device=CPU, dtype=torch.float64, **kwargs)


@pytest.mark.parametrize("key", ["model_name", "finite_difference_step"])
def test_calculator_takes_no_other_key(key, native_lennard_jones):
    images = process_images(LJ13, device=CPU, dtype=torch.float64)
    with pytest.raises(TypeError, match=f"no other key.*{key}"):
        get_potential(
            calculator=native_lennard_jones(),
            images=images,
            device=CPU,
            dtype=torch.float64,
            **{key: 1},
        )


# ---------------------------------------------------------------------------
# Stages on a calculator, and the TS that comes back.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("integrate_gradient", [True, False])
def test_stage_with_calculator_follows_the_potential_by_name(
    integrate_gradient, cheap_integrator_params, native_lennard_jones
):
    """A stage on a native calculator optimizes the path as the same potential by name does.

    The TS comes back with the calculator attached and its results computed
    at the TS.
    """
    kwargs = {
        "images": LJ13,
        "path_params": PATH,
        "num_record_points": 11,
        "device": "cpu",
        "dtype": "float64",
        "quiet": True,
    }
    settings = {"integrate_gradient": integrate_gradient}
    reference = Popcornn(**kwargs)
    reference.optimize_path(
        {
            **_stage(cheap_integrator_params, {"name": "lennard_jones"}, **settings),
            "num_optimizer_iterations": 3,
        }
    )
    calc = native_lennard_jones()
    reaction_path = Popcornn(**kwargs)
    reaction_path.optimize_path(
        {
            **_stage(cheap_integrator_params, {"calculator": calc}, **settings),
            "num_optimizer_iterations": 3,
        }
    )

    np.testing.assert_allclose(
        np.array(reaction_path.get_discrete_path(output_ase_atoms=False)),
        np.array(reference.get_discrete_path(output_ase_atoms=False)),
        atol=1e-12,
    )
    ts = reaction_path.ts_to_atoms(reaction_path.path.ts)
    assert ts.calc is calc
    # The positions and dx/dt are the search's stored ones; the calculator
    # computes the energy afresh, with the same function as popcornn's.
    stored = reaction_path.path.ts
    np.testing.assert_array_equal(ts.positions, stored.positions.numpy().reshape(-1, 3))
    np.testing.assert_allclose(
        ts.get_velocities(),
        stored.velocities.numpy().reshape(-1, 3),
        rtol=1e-12,
        atol=0,
    )
    assert ts.get_potential_energy() == pytest.approx(stored.energy.item(), abs=1e-10)
    np.testing.assert_allclose(
        ts.positions, reference.ts_to_atoms(reference.path.ts).positions, atol=1e-12
    )
    # The calculator's results are those of the returned TS.
    expected = ts.copy()
    expected.calc = native_lennard_jones()
    assert calc.results["energy"] == pytest.approx(
        expected.get_potential_energy(), abs=1e-10
    )
    np.testing.assert_allclose(
        calc.results["forces"], expected.get_forces(apply_constraint=False), atol=1e-10
    )


def test_ts_to_atoms_without_calculator_keeps_single_point_results(
    cheap_integrator_params, native_lennard_jones
):
    """A last stage given by name returns the TS with frozen results (a ``SinglePointCalculator``)."""
    reaction_path = Popcornn(
        images=LJ13, path_params=PATH, device="cpu", dtype="float64", quiet=True
    )
    settings = {"integrate_gradient": False}
    reaction_path.optimize_path(
        _stage(
            cheap_integrator_params, {"calculator": native_lennard_jones()}, **settings
        ),
        _stage(cheap_integrator_params, {"name": "lennard_jones"}, **settings),
    )
    assert isinstance(
        reaction_path.ts_to_atoms(reaction_path.path.ts).calc, SinglePointCalculator
    )


def test_ts_is_a_copy_of_the_first_image(cheap_integrator_params, native_lennard_jones):
    """The TS keeps the first image's info, arrays and constraints, with nothing filled in.

    A spin that the images do not set stays unset, as on the user's own
    structures, so the attached calculator applies its own default, rather
    than popcornn's 0. The calculator is handed the same structure without
    the constraint.
    """
    images = read(LJ13, index=":")
    for atoms in images:
        atoms.info["note"] = "mine"
        atoms.set_initial_magnetic_moments([0.5] * len(atoms))
        atoms.set_constraint(FixAtoms(indices=[0]))
    calc = native_lennard_jones()
    reaction_path = Popcornn(
        images=images, path_params=PATH, device="cpu", dtype="float64", quiet=True
    )
    reaction_path.optimize_path(
        _stage(cheap_integrator_params, {"calculator": calc}, integrate_gradient=False)
    )
    ts = reaction_path.ts_to_atoms(reaction_path.path.ts)
    assert ts.calc is calc
    assert ts.info == {"note": "mine"}
    np.testing.assert_array_equal(ts.get_initial_magnetic_moments(), 0.5)
    assert len(ts.constraints) == 1
    assert isinstance(ts.constraints[0], FixAtoms)
    np.testing.assert_array_equal(ts.constraints[0].index, [0])
    # The calculator's results are the raw forces; get_forces applies FixAtoms.
    assert np.abs(calc.results["forces"][0]).max() > 0
    np.testing.assert_array_equal(ts.get_forces()[0], 0.0)
    # The input images are unchanged.
    assert images[0].calc is None
    assert len(images[0].constraints) == 1


def test_written_ts_holds_its_own_energy(
    tmp_path, cheap_integrator_params, native_lennard_jones
):
    """Writing the returned TS to extxyz stores the TS's energy, not the calculator's last call."""
    reaction_path = Popcornn(
        images=LJ13, path_params=PATH, device="cpu", dtype="float64", quiet=True
    )
    reaction_path.optimize_path(
        _stage(
            cheap_integrator_params,
            {"calculator": native_lennard_jones()},
            integrate_gradient=False,
        )
    )
    ts = reaction_path.ts_to_atoms(reaction_path.path.ts)
    write(tmp_path / "ts.xyz", ts)
    expected = ts.copy()
    expected.calc = native_lennard_jones()
    assert read(tmp_path / "ts.xyz").get_potential_energy() == pytest.approx(
        expected.get_potential_energy(), abs=1e-10
    )


# ---------------------------------------------------------------------------
# The real native routes: UMA, MACE and NewtonNet.
# ---------------------------------------------------------------------------


def _check_native_route(calc, images_path, potential_class, dtype, tol, weights):
    """Check a native route against its calculator: values, Hessian-vector product, weights left alone.

    ``tol`` bounds the energy and force differences; the Hessian-vector product
    of the first configuration is compared with a central finite difference of
    the calculator's forces (step 1e-2 Å, as popcornn's own check), to relative
    1e-2. A ``.backward()``
    through the potential, as with ``integrate_gradient=False``, must leave
    the model's ``weights`` without gradients and with their ``requires_grad``.
    """
    frames = read(images_path, index=":")
    for atoms in frames:
        atoms.info.update(charge=0, spin=1)
    images = process_images(frames, device=CPU, dtype=dtype)
    potential = get_potential(calculator=calc, images=images, device=CPU, dtype=dtype)
    assert type(potential) is potential_class
    assert potential.calculator is calc

    x = images.positions.clone().requires_grad_()
    output = potential(x)
    weights = torch.randn_like(x)
    (grad,) = torch.autograd.grad(
        (output.forces * weights).sum(-1),
        x,
        grad_outputs=torch.eye(len(x), dtype=dtype),
        is_grads_batched=True,
    )
    reference = frames[0].copy()
    reference.calc = calc
    for i in range(len(x)):
        reference.positions = x[i].detach().double().numpy().reshape(-1, 3)
        assert output.energies[i].item() == pytest.approx(
            reference.get_potential_energy(), abs=tol
        )
        np.testing.assert_allclose(
            output.forces[i].detach().double().numpy(),
            reference.get_forces().reshape(-1),
            atol=tol,
        )
    vector = weights[0].detach().double().numpy()
    step = 1e-2 * vector / np.linalg.norm(vector)
    x0 = x[0].detach().double().numpy()
    forces = []
    for sign in (1, -1):
        reference.positions = (x0 + sign * step).reshape(-1, 3)
        forces.append(reference.get_forces().reshape(-1))
    finite_difference = (forces[0] - forces[1]) / 2e-2 * np.linalg.norm(vector)
    hvp = grad[0, 0].double().numpy()
    assert np.linalg.norm(hvp - finite_difference) < 1e-2 * np.linalg.norm(
        finite_difference
    )

    requires_grad = [weight.requires_grad for weight in weights]
    output = potential(images.positions.clone().requires_grad_())
    (output.energies.sum() + output.forces.square().sum()).backward()
    assert all(weight.grad is None for weight in weights)
    assert [weight.requires_grad for weight in weights] == requires_grad
    return frames


def _check_name_route(frames, calc, dtype, tol, name, **keys):
    """The potential by ``name`` matches the calculator's native route, with a force graph."""
    images = process_images(frames, device=CPU, dtype=dtype)
    by_name = get_potential(name, images=images, device=CPU, dtype=dtype, **keys)
    by_calculator = get_potential(
        calculator=calc, images=images, device=CPU, dtype=dtype
    )
    positions = images.positions.clone().requires_grad_()
    expected, output = by_calculator(positions), by_name(positions)
    assert output.forces.grad_fn is not None
    assert output.energies.grad_fn is not None
    torch.testing.assert_close(output.energies, expected.energies, rtol=0, atol=tol)
    torch.testing.assert_close(output.forces, expected.forces, rtol=0, atol=tol)


@pytest.mark.slow
def test_uma_calculator_runs_natively():
    """A FAIRChemCalculator runs its UMA model natively, with fairchem's default (compiled, merged) settings."""
    fairchem = pytest.importorskip("fairchem.core")
    from popcornn.potential.uma import UMA  # noqa: PLC0415

    try:
        predictor = fairchem.pretrained_mlip.get_predict_unit("uma-s-1p1", device="cpu")
    except Exception as error:  # no Hugging Face access to the UMA weights
        pytest.skip(f"UMA weights are not available: {error}")
    calc = fairchem.FAIRChemCalculator(predictor, task_name="omol")
    # fairchem builds (merges and compiles) the model at the first call, so the
    # model's flags are compared from after one call on.
    warm_up = read(str(IMAGES_DIR / "T1x.xyz"))
    warm_up.info.update(charge=0, spin=1)
    warm_up.calc = calc
    warm_up.get_potential_energy()
    model = calc.predictor.model
    flags = {name: module.training for name, module in model.named_modules()}
    # A stage is not run: on a CPU one UMA iteration takes minutes. The TS
    # attachment is the same for every calculator (see the tests above).
    # fairchem-core before about 2.2x leaves the weights trainable, and popcornn
    # leaves them as they are (see UMA.forward); only frozen weights
    # are checked.
    frames = _check_native_route(
        calc,
        str(IMAGES_DIR / "T1x.xyz"),
        UMA,
        torch.float32,
        1e-3,
        [weight for weight in model.parameters() if not weight.requires_grad],
    )
    assert flags == {name: module.training for name, module in model.named_modules()}
    # name: uma keeps its force graph (fairchem-core 2.26's predict() detaches).
    _check_name_route(
        frames,
        calc,
        torch.float32,
        1e-3,
        "uma",
        model_name="uma-s-1p1",
        task_name="omol",
    )


def test_mace_calculator_runs_natively(cheap_integrator_params):
    """A MACECalculator runs its model natively; a small random MACE model needs no download."""
    pytest.importorskip("mace")
    from e3nn import o3  # noqa: PLC0415
    from mace import modules  # noqa: PLC0415
    from mace.calculators import MACECalculator  # noqa: PLC0415

    from popcornn.potential.mace import MACE  # noqa: PLC0415

    torch.manual_seed(0)
    model = modules.ScaleShiftMACE(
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
    )
    calc = MACECalculator(models=model, device="cpu", default_dtype="float64")
    calc.models[0].requires_grad_(True)  # trainable, as a user's own model may be
    frames = _check_native_route(
        calc,
        str(IMAGES_DIR / "T1x.xyz"),
        MACE,
        torch.float64,
        1e-8,
        list(calc.models[0].parameters()),
    )

    reaction_path = Popcornn(
        images=frames,
        path_params={"name": "mlp", "width": 8, "depth": 2},
        device="cpu",
        dtype="float64",
        quiet=True,
    )
    reaction_path.optimize_path(
        {
            "potential_params": {"calculator": calc},
            "integrator_params": {
                **cheap_integrator_params,
                "loss_names": "pvre",
                "integrate_gradient": False,
            },
            "optimizer_params": {"optimizer": {"name": "adam", "lr": 0.01}},
            "num_optimizer_iterations": 1,
        }
    )
    assert reaction_path.ts_to_atoms(reaction_path.path.ts).calc is calc


def test_newtonnet_calculator_runs_natively(cheap_integrator_params):
    """A NewtonNet MLAseCalculator runs its model natively and leaves its trainable weights untouched."""
    pytest.importorskip("newtonnet")
    from newtonnet.utils.ase_interface import MLAseCalculator  # noqa: PLC0415
    from newtonnet.utils.pretrained_models import download_checkpoint  # noqa: PLC0415

    from popcornn.potential.newtonnet import NewtonNet  # noqa: PLC0415

    try:
        model_path = download_checkpoint("t1x")  # on first use only
    except Exception as error:
        pytest.skip(f"The NewtonNet t1x checkpoint is not available: {error}")
    calc = MLAseCalculator(model_path, properties=["energy", "forces"], device="cpu")
    weights = list(calc.models[0].parameters())
    requires_grad = [p.requires_grad for p in weights]
    frames = _check_native_route(
        calc,
        str(IMAGES_DIR / "T1x.xyz"),
        NewtonNet,
        torch.float32,
        1e-3,
        weights,
    )
    reaction_path = Popcornn(
        images=frames,
        path_params={"name": "mlp", "width": 8, "depth": 2},
        device="cpu",
        quiet=True,
    )
    reaction_path.optimize_path(
        {
            "potential_params": {"calculator": calc},
            "integrator_params": {
                **cheap_integrator_params,
                "loss_names": "pvre",
                "integrate_gradient": False,  # .backward() must not reach the weights
            },
            "optimizer_params": {"optimizer": {"name": "adam", "lr": 0.01}},
            "num_optimizer_iterations": 1,
        }
    )
    assert reaction_path.ts_to_atoms(reaction_path.path.ts).calc is calc
    assert [p.requires_grad for p in weights] == requires_grad
    assert all(p.grad is None for p in weights)
    _check_name_route(
        frames, calc, torch.float32, 1e-4, "newtonnet", model_path=model_path
    )
