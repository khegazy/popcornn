"""Tests of ASE calculators as potentials (``potential_params: {calculator: calc}``).

The generic route, :class:`~popcornn.potentials.calculator.CalculatorPotential`,
is checked against popcornn's own Lennard-Jones potential, which computes the
same energies and forces in PyTorch and differentiates them exactly: ASE's
``LennardJones`` calculator with a cutoff far beyond the cluster
(``rc=1e3``) differs from it only by a constant energy shift of
``4 * ((1 / rc)**12 - (1 / rc)**6)`` per pair, about ``-3e-16`` eV in all.
These tests need no MLIP package, so they run in CI.
"""

from __future__ import annotations

import multiprocessing
import os
import sys

import numpy as np
import pytest
import torch
from ase.build import fcc111
from ase.calculators.calculator import Calculator, all_changes
from ase.calculators.emt import EMT
from ase.calculators.lj import LennardJones as AseLennardJones
from ase.calculators.singlepoint import SinglePointCalculator
from ase.constraints import FixAtoms
from ase.io import read, write

from popcornn import Popcornn, potentials
from popcornn.potentials import get_potential
from popcornn.potentials.calculator import CalculatorPotential
from popcornn.tools import process_images
from tests import IMAGES_DIR

LJ13 = str(IMAGES_DIR / "LJ13.xyz")
CPU = torch.device("cpu")

# Limit on the error of the finite-difference Hessian-vector products, as the
# relative error of a whole batched gradient. Measured on LJ13 with
# finite_difference_step=1e-3 (2026-12-03, CPU): 6.1e-6 in float64 and 8.4e-6
# in float32, the h**2 truncation error of the central difference.
FINITE_DIFFERENCE_TOL = 1e-4


def _lj_calculator():
    """ASE's Lennard-Jones calculator with the parameters of popcornn's ``lennard_jones``."""
    return AseLennardJones(epsilon=1.0, sigma=1.0, rc=1e3)


class _TorchLennardJones(Calculator):
    """An ASE calculator that computes popcornn's Lennard-Jones forces by ``torch.autograd.grad``.

    Most MLIP calculators are built this way. It sets no grad mode of its own,
    so it fails if popcornn calls it where autograd is off (in an autograd
    function's forward, or below the dispatcher in a custom operator). It is
    also an ``nn.Module``'s owner with a weight that requires gradients, to
    check that the weight never joins the path's parameters.
    """

    implemented_properties = ("energy", "forces")

    def __init__(self):
        super().__init__()
        self.model = torch.nn.Linear(1, 1, dtype=torch.float64)  # unused weights

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        positions = torch.tensor(
            self.atoms.positions, dtype=torch.float64, requires_grad=True
        )
        i, j = torch.triu_indices(len(positions), len(positions), 1)
        r = torch.linalg.norm(positions[i] - positions[j], dim=-1)
        energy = (4 * (r**-12 - r**-6)).sum()
        (grad,) = torch.autograd.grad(energy, positions)
        self.results = {"energy": energy.item(), "forces": -grad.numpy()}


def _batched_gradient(energies, forces, positions, weights):
    """Gradient of a force- and energy-dependent per-point loss, one row per point.

    The loss of row ``i``, ``w_i . F_i + 1e-3 E_i**2``, reads the force as the
    ``pvre`` integrand does and the energy as the ``energy`` integrand does.
    The gradient is taken with ``is_grads_batched=True``, as popcornn's
    gradient integral takes it.
    """
    loss = (forces * weights).sum(-1) + 1e-3 * energies.squeeze(-1) ** 2
    eye = torch.eye(len(loss), dtype=loss.dtype, device=loss.device)
    (grad,) = torch.autograd.grad(
        loss, positions, grad_outputs=eye, is_grads_batched=True
    )
    return grad


def test_calculator_potential_matches_torch_lennard_jones(dtype):
    images = process_images(LJ13, device=CPU, dtype=dtype)
    reference = get_potential("lennard_jones", images=images, device=CPU, dtype=dtype)
    potential = get_potential(
        calculator=_lj_calculator(), images=images, device=CPU, dtype=dtype
    )
    assert isinstance(potential, CalculatorPotential)

    x0 = images.positions[0]
    positions = (x0 + 0.02 * torch.randn(5, x0.numel(), dtype=dtype)).requires_grad_()
    weights = torch.randn_like(positions)
    expected, output = reference(positions), potential(positions)

    assert output.energies.shape == (5, 1)
    assert output.forces.shape == (5, 39)
    assert output.energies.dtype == output.forces.dtype == dtype
    scale = expected.forces.abs().max().item()
    tol = {torch.float64: 1e-10, torch.float32: 2e-5}[dtype]
    torch.testing.assert_close(
        output.forces, expected.forces, rtol=0.0, atol=tol * scale
    )
    # Only a constant shift of the energy, far below rounding.
    shift = (output.energies - expected.energies).detach()
    assert (shift.max() - shift.min()).item() <= tol * expected.energies.abs().max()

    grad = _batched_gradient(output.energies - shift, output.forces, positions, weights)
    expected_grad = _batched_gradient(
        expected.energies, expected.forces, positions, weights
    )
    relative = (grad - expected_grad).norm() / expected_grad.norm()
    assert relative.item() < FINITE_DIFFERENCE_TOL


def test_torch_autograd_calculator_in_the_backward_pass():
    """A calculator that differentiates with PyTorch works in both gradient modes.

    popcornn calls the calculator inside its own forward and backward passes,
    where autograd is off; the calls run on a worker thread of their own.
    """
    dtype = torch.float64
    images = process_images(LJ13, device=CPU, dtype=dtype)
    reference = get_potential("lennard_jones", images=images, device=CPU, dtype=dtype)
    potential = get_potential(
        calculator=_TorchLennardJones(), images=images, device=CPU, dtype=dtype
    )
    x0 = images.positions[0]
    positions = (x0 + 0.02 * torch.randn(4, x0.numel(), dtype=dtype)).requires_grad_()
    weights = torch.randn_like(positions)
    expected, output = reference(positions), potential(positions)
    expected_grad = _batched_gradient(
        expected.energies, expected.forces, positions, weights
    )
    grad = _batched_gradient(output.energies, output.forces, positions, weights)
    assert ((grad - expected_grad).norm() / expected_grad.norm()).item() < (
        FINITE_DIFFERENCE_TOL
    )
    # The plain backward pass, as integrate_gradient=False and the TS loss take it.
    output = potential(positions)
    loss = (output.forces * weights).sum() + 1e-3 * (output.energies**2).sum()
    (plain,) = torch.autograd.grad(loss, positions)
    expected_plain = expected_grad.sum(0)  # row i of the loss reads only row i
    assert ((plain - expected_plain).norm() / expected_plain.norm()).item() < (
        FINITE_DIFFERENCE_TOL
    )


def test_calculator_potential_passes_cell_pbc_and_tags():
    """A periodic slab gets the calculator's own energies and forces, configuration by configuration."""
    slab = fcc111("Cu", size=(2, 2, 3), vacuum=5.0)
    slab.pbc = True
    moved = slab.copy()
    moved.positions[-1] += [0.3, 0.1, 0.2]
    images = process_images([slab, moved], device=CPU, dtype=torch.float64)
    calc = EMT()
    potential = get_potential(
        calculator=calc, images=images, device=CPU, dtype=torch.float64
    )
    output = potential(images.positions.clone().requires_grad_())
    for i, image in enumerate((slab, moved)):
        expected = image.copy()
        expected.calc = EMT()
        assert output.energies[i, 0].item() == pytest.approx(
            expected.get_potential_energy(), abs=1e-10
        )
        np.testing.assert_allclose(
            output.forces[i].detach().numpy(),
            expected.get_forces().reshape(-1),
            atol=1e-10,
        )


def test_calculator_is_not_registered_with_the_path():
    """The calculator stays outside the module tree: no parameters, no state_dict keys.

    ``_TorchLennardJones`` holds an ``nn.Module`` whose weight requires
    gradients; it must not become a parameter the optimizer updates.
    """
    images = process_images(LJ13, device=CPU, dtype=torch.float64)
    mep = Popcornn(
        images=LJ13,
        path_params={"name": "mlp", "width": 8, "depth": 2},
        device="cpu",
        dtype="float64",
        quiet=True,
    )
    n_params = sum(p.numel() for p in mep.path.parameters())
    keys = set(mep.path.state_dict())
    potential = get_potential(
        calculator=_TorchLennardJones(), images=images, device=CPU, dtype=torch.float64
    )
    mep.path.set_potential(potential)
    assert sum(p.numel() for p in mep.path.parameters()) == n_params
    assert set(mep.path.state_dict()) == keys


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"finite_difference_step": 0.0}, "finite_difference_step"),
        ({"finite_difference_step": -1e-3}, "finite_difference_step"),
    ],
)
def test_calculator_potential_rejects_bad_settings(kwargs, match):
    images = process_images(LJ13, device=CPU, dtype=torch.float64)
    with pytest.raises(ValueError, match=match):
        get_potential(
            calculator=_lj_calculator(),
            images=images,
            device=CPU,
            dtype=torch.float64,
            **kwargs,
        )


@pytest.mark.parametrize(
    "potential_params",
    [{}, {"name": None}, {"name": "lennard_jones", "calculator": EMT()}],
    ids=["neither", "none", "both"],
)
def test_stage_needs_name_or_calculator(potential_params):
    mep = Popcornn(
        images=LJ13,
        path_params={"name": "mlp", "width": 8, "depth": 2},
        device="cpu",
        dtype="float64",
        quiet=True,
    )
    with pytest.raises(ValueError, match="either"):
        mep.optimize_path(
            {
                "potential_params": potential_params,
                "integrator_params": {"path_integrand_names": "pvre"},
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


def test_calculator_rejects_other_keys():
    """With a calculator, a key other than finite_difference_step is a mistake, not a fallback."""
    images = process_images(LJ13, device=CPU, dtype=torch.float64)
    with pytest.raises(TypeError, match="model_name"):
        get_potential(
            calculator=_lj_calculator(),
            model_name="uma-s-1p1",
            images=images,
            device=CPU,
            dtype=torch.float64,
        )


def _evaluate_in_child(queue):
    """Evaluate and differentiate a calculator potential, in a forked child process."""
    images = process_images(LJ13, device=CPU, dtype=torch.float64)
    potential = get_potential(
        calculator=_lj_calculator(), images=images, device=CPU, dtype=torch.float64
    )
    positions = images.positions.clone().requires_grad_()
    output = potential(positions)
    (grad,) = torch.autograd.grad(output.forces.square().sum(), positions)
    queue.put(float(grad.norm()))


@pytest.mark.skipif(
    "fork" not in multiprocessing.get_all_start_methods()
    or (
        sys.platform == "darwin"
        and os.environ.get("OBJC_DISABLE_INITIALIZE_FORK_SAFETY") != "YES"
    ),
    reason="no fork, or macOS, whose Objective-C runtime aborts a child forked "
    "after PyTorch started (set OBJC_DISABLE_INITIALIZE_FORK_SAFETY=YES to run it)",
)
def test_calculator_potential_works_in_a_forked_child():
    """A child forked after the parent used the calculator worker thread starts a worker of its own.

    The child inherits the worker's executor but not its thread; without
    resetting it at fork, the child's first calculator call waits forever.
    """
    images = process_images(LJ13, device=CPU, dtype=torch.float64)
    potential = get_potential(
        calculator=_lj_calculator(), images=images, device=CPU, dtype=torch.float64
    )
    potential(images.positions.clone().requires_grad_())  # starts the worker
    context = multiprocessing.get_context("fork")
    queue = context.Queue()
    child = context.Process(target=_evaluate_in_child, args=(queue,))
    child.start()
    child.join(timeout=60)
    if child.is_alive():
        child.kill()
        pytest.fail("the forked child hung")
    assert child.exitcode == 0
    assert queue.get(timeout=5) > 0


def test_calculator_potential_rejects_bare_coordinates():
    images = process_images([[0.0, 0.0], [1.0, 1.0]], device=CPU, dtype=torch.float64)
    with pytest.raises(ValueError, match=r"ase\.Atoms"):
        get_potential(
            calculator=_lj_calculator(), images=images, device=CPU, dtype=torch.float64
        )


@pytest.mark.parametrize("integrate_gradient", [True, False])
def test_stage_with_calculator_follows_the_torch_potential(
    integrate_gradient, cheap_integrator_params
):
    """A stage on ASE's Lennard-Jones calculator optimizes the path as popcornn's own does.

    Both runs start from the same weights (``seed=0``) and take the same
    steps up to the error of the finite-difference Hessian-vector products,
    so their paths agree closely after a few iterations. The TS comes back
    with the calculator attached and its results computed at the TS.
    """
    kwargs = {
        "images": LJ13,
        "path_params": {"name": "mlp", "width": 8, "depth": 2},
        "num_record_points": 11,
        "device": "cpu",
        "dtype": "float64",
        "quiet": True,
    }
    stage = {
        "integrator_params": {
            **cheap_integrator_params,
            "path_integrand_names": "pvre",
            "integrate_gradient": integrate_gradient,
        },
        "optimizer_params": {"optimizer": {"name": "adam", "lr": 0.01}},
        "num_optimizer_iterations": 3,
    }
    reference = Popcornn(**kwargs)
    reference.optimize_path({**stage, "potential_params": {"name": "lennard_jones"}})

    calc = _lj_calculator()
    mep = Popcornn(**kwargs)
    mep.optimize_path({**stage, "potential_params": {"calculator": calc}})

    np.testing.assert_allclose(
        np.array(mep.get_discrete_path(output_ase_atoms=False)),
        np.array(reference.get_discrete_path(output_ase_atoms=False)),
        atol=1e-6,
    )
    ts = mep.get_ts()
    assert ts.calc is calc
    reference_ts = reference.get_ts()
    np.testing.assert_allclose(ts.positions, reference_ts.positions, atol=1e-6)
    # The calculator's results are those of the returned TS, so writing the TS
    # writes its own energy and forces.
    expected = ts.copy()
    expected.calc = _lj_calculator()
    assert calc.results["energy"] == pytest.approx(
        expected.get_potential_energy(), abs=1e-10
    )
    np.testing.assert_allclose(
        calc.results["forces"], expected.get_forces(apply_constraint=False), atol=1e-10
    )


def test_get_ts_without_calculator_keeps_single_point_results(cheap_integrator_params):
    """A last stage given by name returns the TS with frozen results, as before."""
    mep = Popcornn(
        images=LJ13,
        path_params={"name": "mlp", "width": 8, "depth": 2},
        device="cpu",
        dtype="float64",
        quiet=True,
    )
    stage = {
        "integrator_params": {
            **cheap_integrator_params,
            "path_integrand_names": "pvre",
            "integrate_gradient": False,
        },
        "optimizer_params": {"optimizer": {"name": "adam", "lr": 0.01}},
        "num_optimizer_iterations": 1,
    }
    mep.optimize_path(
        {**stage, "potential_params": {"calculator": _lj_calculator()}},
        {**stage, "potential_params": {"name": "lennard_jones"}},
    )
    assert isinstance(mep.get_ts().calc, SinglePointCalculator)


def test_ts_is_a_copy_of_the_first_image(cheap_integrator_params):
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
    calc = _lj_calculator()
    mep = Popcornn(
        images=images,
        path_params={"name": "mlp", "width": 8, "depth": 2},
        device="cpu",
        dtype="float64",
        quiet=True,
    )
    mep.optimize_path(
        {
            "potential_params": {"calculator": calc},
            "integrator_params": {
                **cheap_integrator_params,
                "path_integrand_names": "pvre",
                "integrate_gradient": False,
            },
            "optimizer_params": {"optimizer": {"name": "adam", "lr": 0.01}},
            "num_optimizer_iterations": 1,
        }
    )
    ts = mep.get_ts()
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


def test_written_ts_holds_its_own_energy(tmp_path, cheap_integrator_params):
    """Writing the returned TS to extxyz stores the TS's energy, not the calculator's last call."""
    calc = _lj_calculator()
    mep = Popcornn(
        images=LJ13,
        path_params={"name": "mlp", "width": 8, "depth": 2},
        device="cpu",
        dtype="float64",
        quiet=True,
    )
    mep.optimize_path(
        {
            "potential_params": {"calculator": calc},
            "integrator_params": {
                **cheap_integrator_params,
                "path_integrand_names": "pvre",
                "integrate_gradient": False,
            },
            "optimizer_params": {"optimizer": {"name": "adam", "lr": 0.01}},
            "num_optimizer_iterations": 1,
        }
    )
    ts = mep.get_ts()
    write(tmp_path / "ts.xyz", ts)
    expected = ts.copy()
    expected.calc = _lj_calculator()
    assert read(tmp_path / "ts.xyz").get_potential_energy() == pytest.approx(
        expected.get_potential_energy(), abs=1e-10
    )


# ---------------------------------------------------------------------------
# Native routes: a calculator whose model popcornn runs itself.
# ---------------------------------------------------------------------------


def test_failing_native_route_falls_back_to_finite_differences(monkeypatch, caplog):
    """A native potential that raises, or that disagrees with its calculator, gives way to the generic route.

    ASE's ``LennardJones`` is declared native here: first to ``lennard_jones``,
    whose class does not take a calculator (``TypeError``), then to a potential
    that takes it but returns twice the energy.
    """
    images = process_images(LJ13, device=CPU, dtype=torch.float64)
    monkeypatch.setitem(
        potentials._NATIVE_CALCULATORS, ("ase", "LennardJones"), "lennard_jones"
    )
    with caplog.at_level("WARNING", logger="popcornn.potentials"):
        potential = get_potential(
            calculator=_lj_calculator(), images=images, device=CPU, dtype=torch.float64
        )
    assert isinstance(potential, CalculatorPotential)
    assert "TypeError" in caplog.text

    torch_lj = potentials._potential_class("lennard_jones")

    class Doubled(torch_lj):
        def __init__(self, calculator, **kwargs):
            super().__init__(**kwargs)
            object.__setattr__(self, "calculator", calculator)

        def forward(self, positions):
            output = super().forward(positions)
            output.energies = 2 * output.energies
            return output

    monkeypatch.setattr(
        potentials,
        "_potential_class",
        lambda name: Doubled if name == "lennard_jones" else torch_lj,
    )
    caplog.clear()
    with caplog.at_level("WARNING", logger="popcornn.potentials"):
        potential = get_potential(
            calculator=_lj_calculator(), images=images, device=CPU, dtype=torch.float64
        )
    assert isinstance(potential, CalculatorPotential)
    assert "differs from the calculator" in caplog.text


def test_subclass_that_overrides_calculate_is_not_run_natively(monkeypatch, caplog):
    """A subclass of a native calculator class with its own calculate runs through that method.

    Running the parent's model natively would silently drop the override, for
    example a restraint that is zero at the reactant, where the stage-build
    check compares the two. ASE's ``LennardJones`` is declared native, so the
    parent class attempts the native route (and falls back with a warning),
    while the subclass goes straight to the finite-difference route.
    """
    images = process_images(LJ13, device=CPU, dtype=torch.float64)
    monkeypatch.setitem(
        potentials._NATIVE_CALCULATORS, ("ase", "LennardJones"), "lennard_jones"
    )

    class Restrained(AseLennardJones):
        def calculate(self, *args, **kwargs):
            super().calculate(*args, **kwargs)

    with caplog.at_level("WARNING", logger="popcornn.potentials"):
        potential = get_potential(
            calculator=Restrained(epsilon=1.0, sigma=1.0, rc=1e3),
            images=images,
            device=CPU,
            dtype=torch.float64,
        )
    assert isinstance(potential, CalculatorPotential)
    assert caplog.text == ""

    class Renamed(AseLennardJones):
        """A subclass that changes nothing about the energy goes native."""

    assert potentials._native_name(Renamed()) == "lennard_jones"


def _check_native_route(calc, images_path, potential_class, dtype, tol, weights):
    """Check a native route against its calculator: values, Hessian-vector product, weights left alone.

    ``tol`` bounds the energy and force differences; the Hessian-vector product
    of the first configuration is compared with a central finite difference of
    the calculator's forces (step 1e-3 Å), to relative 1e-2. A ``.backward()``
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
    step = 1e-3 * vector / np.linalg.norm(vector)
    x0 = x[0].detach().double().numpy()
    forces = []
    for sign in (1, -1):
        reference.positions = (x0 + sign * step).reshape(-1, 3)
        forces.append(reference.get_forces().reshape(-1))
    finite_difference = (forces[0] - forces[1]) / 2e-3 * np.linalg.norm(vector)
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
    from popcornn.potentials.uma import UMAPotential  # noqa: PLC0415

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
    # leaves them as they are (see UMAPotential.forward); only frozen weights
    # are checked.
    frames = _check_native_route(
        calc,
        str(IMAGES_DIR / "T1x.xyz"),
        UMAPotential,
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

    from popcornn.potentials.mace import MacePotential  # noqa: PLC0415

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
        MacePotential,
        torch.float64,
        1e-8,
        list(calc.models[0].parameters()),
    )

    mep = Popcornn(
        images=frames,
        path_params={"name": "mlp", "width": 8, "depth": 2},
        device="cpu",
        dtype="float64",
        quiet=True,
    )
    mep.optimize_path(
        {
            "potential_params": {"calculator": calc},
            "integrator_params": {
                **cheap_integrator_params,
                "path_integrand_names": "pvre",
                "integrate_gradient": False,
            },
            "optimizer_params": {"optimizer": {"name": "adam", "lr": 0.01}},
            "num_optimizer_iterations": 1,
        }
    )
    assert mep.get_ts().calc is calc


def test_newtonnet_calculator_runs_natively(cheap_integrator_params):
    """A NewtonNet MLAseCalculator runs its model natively and leaves its trainable weights untouched."""
    pytest.importorskip("newtonnet")
    from newtonnet.utils.ase_interface import MLAseCalculator  # noqa: PLC0415
    from newtonnet.utils.pretrained_models import download_checkpoint  # noqa: PLC0415

    from popcornn.potentials.newtonnet import NewtonNetPotential  # noqa: PLC0415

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
        NewtonNetPotential,
        torch.float32,
        1e-3,
        weights,
    )
    mep = Popcornn(
        images=frames,
        path_params={"name": "mlp", "width": 8, "depth": 2},
        device="cpu",
        quiet=True,
    )
    mep.optimize_path(
        {
            "potential_params": {"calculator": calc},
            "integrator_params": {
                **cheap_integrator_params,
                "path_integrand_names": "pvre",
                "integrate_gradient": False,  # .backward() must not reach the weights
            },
            "optimizer_params": {"optimizer": {"name": "adam", "lr": 0.01}},
            "num_optimizer_iterations": 1,
        }
    )
    assert mep.get_ts().calc is calc
    assert [p.requires_grad for p in weights] == requires_grad
    assert all(p.grad is None for p in weights)
    _check_name_route(
        frames, calc, torch.float32, 1e-4, "newtonnet", model_path=model_path
    )
