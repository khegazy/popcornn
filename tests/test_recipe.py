"""Tests of ``find_ts`` and ``default_stages`` (popcornn/recipe.py).

``find_ts`` takes ``ase.Atoms`` with a calculator attached and returns the TS
with that calculator attached. These tests run it on
``PopcornnLennardJonesCalculator`` (tests/__init__.py), registered as a native
calculator for every test of this module, with two iterations per stage: they
check the wiring, the choice of calculator, what is returned and what is left
unchanged, not the quality of the TS.
"""

from __future__ import annotations

import logging

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.emt import EMT
from ase.calculators.lj import LennardJones as AseLennardJones
from ase.calculators.singlepoint import SinglePointCalculator
from ase.constraints import FixAtoms
from ase.geometry import find_mic
from ase.io import read, write

import popcornn
from popcornn import Popcornn, default_stages, find_ts
from popcornn.recipe import _choose_calculator
from popcornn.tools import import_run_config, unwrap_atoms
from tests import IMAGES_DIR, PopcornnLennardJonesCalculator

LJ13 = str(IMAGES_DIR / "LJ13.xyz")
GG3_CONFIG = IMAGES_DIR.parent.parent / "examples" / "configs" / "gg3.yaml"

# Small and fast settings shared by every run of find_ts here.
FAST = {
    "num_optimizer_iterations": 2,
    "path_params": {"name": "mlp", "width": 8, "depth": 2},
    "num_record_points": 11,
    "device": "cpu",
    "dtype": "float64",
    "quiet": True,
}


@pytest.fixture(autouse=True)
def _native(native_lennard_jones):
    """Run every test of this module with the test calculator registered as native."""


def _lj_calculator(cutoff=None):
    """A calculator of popcornn's ``lennard_jones``, which popcornn runs natively here."""
    return PopcornnLennardJonesCalculator(cutoff=cutoff)


def _lj13_endpoints(calc=None):
    """The two LJ13 minima of the test images, with ``calc`` attached to both."""
    reactant, product = read(LJ13, index=":")
    reactant.calc = product.calc = calc
    return reactant, product


def _break_calculator(monkeypatch):
    """Make the test calculator raise whenever it is asked to compute, for one test."""

    def calculate(self, *args, **kwargs):
        raise RuntimeError("the calculator is broken")

    monkeypatch.setattr(PopcornnLennardJonesCalculator, "calculate", calculate)


def test_default_stages_are_the_gg3_config():
    """With UMA by name on a GPU, the recipe is exactly the two stages of gg3.yaml.

    This keeps the recipe from drifting away from the shipped configuration
    and the documentation built on it.
    """
    config = import_run_config(GG3_CONFIG)
    expected = config["optimization_params"]
    assert config["initialization_params"]["device"] == "cuda"
    assert default_stages(expected[1]["potential_params"], device="cuda") == expected


def test_default_stages_cpu_settings_and_copies():
    """On a CPU the documented memory settings are added; every call returns new dicts."""
    calc = _lj_calculator()
    interpolation, ts_stage = default_stages({"calculator": calc}, device="cpu")
    assert interpolation["integrator_params"]["max_batch"] == 1000
    assert ts_stage["integrator_params"]["max_batch"] == 20
    for stage in (interpolation, ts_stage):
        assert stage["integrator_params"]["trade_speed_for_memory"] is False
    # The calculator is the same object; the dicts are new.
    assert ts_stage["potential_params"]["calculator"] is calc
    ts_stage["optimizer_params"]["optimizer"]["lr"] = 1.0
    ts_stage["potential_params"]["calculator"] = None
    again = default_stages({"calculator": calc}, device="cpu")
    assert again[1]["optimizer_params"]["optimizer"]["lr"] == 0.01
    assert again[1]["potential_params"]["calculator"] is calc

    cpu = default_stages({"name": "uma"}, device="cpu", max_batch=5)
    assert cpu[1]["integrator_params"]["max_batch"] == 5
    gpu = default_stages(
        {"name": "uma"}, device="cuda:1", max_batch=5, num_optimizer_iterations=7
    )
    assert "max_batch" not in gpu[0]["integrator_params"]
    assert gpu[1]["integrator_params"]["max_batch"] == 5
    assert "trade_speed_for_memory" not in gpu[1]["integrator_params"]
    assert [stage["num_optimizer_iterations"] for stage in gpu] == [7, 7]
    with pytest.raises(TypeError, match="potential_params must be a dict"):
        default_stages("uma")


def test_find_ts_is_the_recipe_through_popcornn(tmp_path, caplog):
    """find_ts gives the run of Popcornn with default_stages, and returns Atoms with results.

    The TS carries the calculator itself, with its results computed at the
    TS; each path frame carries its own energy and forces, and both survive
    writing to extxyz. Two iterations do not reach the threshold, so the
    TS stage's warning is logged.
    """
    calc = _lj_calculator()
    reactant, product = _lj13_endpoints(calc)
    with caplog.at_level(logging.WARNING, logger="popcornn.recipe"):
        ts, path = find_ts(reactant, product, **FAST)
    assert "ran all 2 iterations without reaching its threshold" in caplog.text
    assert "largest force" not in caplog.text  # the endpoints are minima

    settings = dict(FAST)
    iterations = settings.pop("num_optimizer_iterations")
    reference = Popcornn(images=read(LJ13, index=":"), **settings)
    reference.optimize_path(
        *default_stages(
            {"calculator": _lj_calculator()},
            device="cpu",
            num_optimizer_iterations=iterations,
        )
    )
    reference_ts = reference.ts_to_atoms(reference.path.ts)
    np.testing.assert_allclose(ts.positions, reference_ts.positions, atol=1e-10)
    np.testing.assert_allclose(
        np.array([frame.positions for frame in path]),
        np.array([frame.positions for frame in reference.get_discrete_path()]),
        atol=1e-10,
    )

    # The TS: the calculator itself, with the TS's own results, and no
    # velocities (ts_to_atoms stores the path's tangent there).
    assert ts.calc is calc
    assert reactant.calc is calc
    assert product.calc is calc
    assert "momenta" not in ts.arrays
    fresh = ts.copy()
    fresh.calc = _lj_calculator()
    assert calc.results["energy"] == pytest.approx(
        fresh.get_potential_energy(), abs=1e-10
    )
    np.testing.assert_allclose(calc.atoms.positions, ts.positions)

    # The path: 11 frames from the reactant to the product, each with its own
    # energy and forces on the calculator.
    assert len(path) == 11
    np.testing.assert_allclose(path[0].positions, reactant.positions, atol=1e-10)
    np.testing.assert_allclose(path[-1].positions, product.positions, atol=1e-10)
    for frame in path:
        assert isinstance(frame.calc, SinglePointCalculator)
        fresh = frame.copy()
        fresh.calc = _lj_calculator()
        assert frame.get_potential_energy() == pytest.approx(
            fresh.get_potential_energy(), abs=1e-8
        )
        np.testing.assert_allclose(frame.get_forces(), fresh.get_forces(), atol=1e-8)

    write(tmp_path / "path.xyz", path)
    write(tmp_path / "ts.xyz", ts)
    np.testing.assert_allclose(
        [frame.get_potential_energy() for frame in read(tmp_path / "path.xyz", ":")],
        [frame.get_potential_energy() for frame in path],
    )
    ts_energy = ts.get_potential_energy()
    assert read(tmp_path / "ts.xyz").get_potential_energy() == pytest.approx(ts_energy)
    assert ts_energy > max(
        path[0].get_potential_energy(), path[-1].get_potential_energy()
    )

    # Last, as the Notes of find_ts say: ASE computes the reactant's energy
    # again when asked, after which the calculator's results are the
    # reactant's.
    fresh = reactant.copy()
    fresh.calc = _lj_calculator()
    assert reactant.get_potential_energy() == pytest.approx(
        fresh.get_potential_energy(), abs=1e-10
    )


def test_find_ts_with_intermediates():
    """Only the positions of intermediate images are used, between the endpoints.

    An intermediate without the endpoints' info and with its own constraint
    and calculator, as from an earlier NEB, is taken as the reactant at its
    positions.
    """
    reactant, product = _lj13_endpoints(_lj_calculator())
    for atoms in (reactant, product):
        atoms.info.update(charge=0, spin=1)
    middle = read(LJ13)  # no charge or spin in info
    middle.positions = 0.5 * (reactant.positions + product.positions)
    middle.set_constraint(FixAtoms(indices=[0]))
    middle.calc = EMT()
    ts, _ = find_ts(reactant, product, intermediates=[middle], **FAST)
    assert ts.calc is reactant.calc

    settings = dict(FAST)
    iterations = settings.pop("num_optimizer_iterations")
    expected_middle = reactant.copy()
    expected_middle.positions = middle.positions
    reference = Popcornn(
        images=[reactant.copy(), expected_middle, product.copy()], **settings
    )
    reference.optimize_path(
        *default_stages(
            {"calculator": _lj_calculator()},
            device="cpu",
            num_optimizer_iterations=iterations,
        )
    )
    np.testing.assert_allclose(
        ts.positions, reference.ts_to_atoms(reference.path.ts).positions, atol=1e-10
    )

    with pytest.raises(TypeError, match="intermediates must be a sequence"):
        find_ts(reactant, product, intermediates=middle, **FAST)
    other = middle.copy()
    other.numbers[0] = 2
    with pytest.raises(
        ValueError, match=r"Image 2 \(0 is the reactant\) has other atoms"
    ):
        find_ts(reactant, product, intermediates=[middle, other], **FAST)


def test_find_ts_leaves_periodic_inputs_unchanged():
    """The user's Atoms keep their positions, calculators and info in a box periodic along x and y.

    One atom of the product is moved by a whole cell vector, the same
    structure under periodic boundary conditions, which popcornn unwraps; it
    unwraps a copy, not the product. The TS is a copy of the reactant, with
    its info, cell, periodic boundary conditions and fixed atom (atom 12, at
    the same place in both minima). The run is in float32, the default.
    ``lennard_jones`` needs a cutoff in a periodic box; at 3 (sigma = 1, as
    ASE's default of 3 sigma) it holds every pair of the 13-atom cluster.
    """
    reactant, product = _lj13_endpoints(_lj_calculator(cutoff=3.0))
    for atoms in (reactant, product):
        atoms.cell = [20.0, 20.0, 20.0]
        atoms.pbc = [True, True, False]
        atoms.set_constraint(FixAtoms(indices=[12]))
    product.positions[5] += product.cell[0]
    reactant.info["note"] = "mine"
    before = [
        (atoms.positions.copy(), atoms.calc, dict(atoms.info))
        for atoms in (reactant, product)
    ]

    ts, path = find_ts(reactant, product, **{**FAST, "dtype": "float32"})

    for atoms, (positions, calc, info) in zip((reactant, product), before, strict=True):
        np.testing.assert_array_equal(atoms.positions, positions)
        assert atoms.calc is calc
        assert atoms.info == info
    assert ts.calc is reactant.calc
    assert ts.info["note"] == "mine"
    assert ts.pbc.tolist() == [True, True, False]
    np.testing.assert_array_equal(ts.cell.array, reactant.cell.array)
    assert isinstance(ts.constraints[0], FixAtoms)
    np.testing.assert_array_equal(ts.get_forces()[12], 0.0)
    for frame in path:
        np.testing.assert_array_equal(frame.constraints[0].index, [12])
    # popcornn would have unwrapped the product itself; the path still ends at
    # the same structure.
    unwrapped = unwrap_atoms([reactant.copy(), product.copy()])[1]
    assert not np.allclose(unwrapped.positions, product.positions)
    shift, _ = find_mic(
        path[-1].positions - product.positions, product.cell, product.pbc
    )
    np.testing.assert_allclose(shift, 0.0, atol=1e-5)


def test_choose_calculator():
    """The calculator given wins; otherwise the reactant's, then the product's; never a SinglePointCalculator."""
    first, second, given = _lj_calculator(), _lj_calculator(), _lj_calculator()
    reactant, product = _lj13_endpoints()
    assert _choose_calculator(reactant, product, given) is given
    product.calc = second
    assert _choose_calculator(reactant, product, None) is second
    reactant.calc = first
    assert _choose_calculator(reactant, product, None) is first  # same class
    reactant.calc = SinglePointCalculator(reactant, energy=0.0)
    assert _choose_calculator(reactant, product, None) is second
    product.calc = EMT()
    reactant.calc = first
    with pytest.raises(
        ValueError, match="different classes, PopcornnLennardJonesCalculator and EMT"
    ):
        _choose_calculator(reactant, product, None)
    assert _choose_calculator(reactant, product, given) is given
    with pytest.raises(ValueError, match="calculator is a SinglePointCalculator"):
        _choose_calculator(reactant, product, SinglePointCalculator(reactant))


def test_find_ts_needs_a_calculator_that_computes(tmp_path):
    """No calculator, or only the stored results of a file, fails before any stage runs."""
    reactant, product = _lj13_endpoints()
    with pytest.raises(
        ValueError, match=r"attach it to the reactant \(reactant.calc = calc\)"
    ):
        find_ts(reactant, product, **FAST)

    # Structures written with their energies come back with SinglePointCalculators.
    calc = _lj_calculator()
    for atoms in (reactant, product):
        atoms.calc = calc
        atoms.get_potential_energy()
        write(tmp_path / "endpoints.xyz", atoms, append=True)
    reactant, product = read(tmp_path / "endpoints.xyz", index=":")
    assert isinstance(reactant.calc, SinglePointCalculator)
    with pytest.raises(ValueError, match="only a SinglePointCalculator"):
        find_ts(reactant, product, **FAST)


@pytest.mark.parametrize("calc", [EMT(), AseLennardJones()], ids=["EMT", "LJ"])
def test_find_ts_refuses_other_calculators(calc):
    """A calculator popcornn cannot run natively fails before anything runs."""
    reactant, product = _lj13_endpoints(calc)
    with pytest.raises(TypeError, match=r"cannot use .* as a potential"):
        find_ts(reactant, product, **FAST)
    assert calc.results == {}  # never called


def test_find_ts_reports_a_failing_calculator(monkeypatch):
    """An error of the calculator on an endpoint propagates with a note, before the run.

    Settings are checked before the calculator is called: a misspelled
    keyword fails without a calculator call.
    """
    _break_calculator(monkeypatch)
    reactant, product = _lj13_endpoints(_lj_calculator())
    with pytest.raises(TypeError, match=r"unknown key 'devise' .did you mean 'device'"):
        find_ts(reactant, product, **FAST, devise="cpu")
    with pytest.raises(RuntimeError, match="the calculator is broken") as info:
        find_ts(reactant, product, **FAST)
    assert any("on the reactant" in note for note in info.value.__notes__)


def test_find_ts_warnings_reach_the_log_file(tmp_path):
    """An endpoint with a large force is reported, in the log file as popcornn's own log is."""
    reactant, product = _lj13_endpoints(_lj_calculator())
    product.positions *= 0.98
    log_file = tmp_path / "popcornn.log"
    find_ts(
        reactant,
        product,
        **{**FAST, "num_optimizer_iterations": 0, "log_file": log_file},
    )
    text = log_file.read_text()
    assert "largest force on an atom of the product" in text
    assert "of the reactant" not in text
    assert "stage 1 done" in text  # popcornn's own log, in the same file


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"track_ts": False}, "does not take 'track_ts'"),
        ({"images": LJ13}, "does not take 'images'"),
    ],
)
def test_find_ts_rejects_keys_it_sets(kwargs, match):
    reactant, product = _lj13_endpoints(_lj_calculator())
    with pytest.raises(TypeError, match=match):
        find_ts(reactant, product, **kwargs)


def test_find_ts_takes_only_atoms():
    reactant, _ = _lj13_endpoints(_lj_calculator())
    with pytest.raises(TypeError, match=r"image 1 \(0 is the reactant\) is a ndarray"):
        find_ts(reactant, np.zeros((13, 3)))


def test_find_ts_without_ts_returns_the_path(caplog):
    """When the final path has no TS, find_ts warns and returns None and the path.

    A Lennard-Jones dimer from its minimum to a compressed bond: every point
    of the path between them is lower than the product unless the bond is
    shorter than the product's somewhere, so the path has no peak above both
    endpoints.
    """
    calc = _lj_calculator()
    reactant = Atoms("Ar2", positions=[[0, 0, 0], [2 ** (1 / 6), 0, 0]])
    product = Atoms("Ar2", positions=[[0, 0, 0], [1.0, 0, 0]])
    reactant.calc = calc
    with caplog.at_level(logging.WARNING, logger="popcornn.recipe"):
        ts, path = find_ts(reactant, product, **FAST)
    assert ts is None
    assert "No transition state" in caplog.text
    assert "without reaching its threshold" not in caplog.text
    energies = [frame.get_potential_energy() for frame in path]
    assert len(energies) == 11
    assert energies[0] == pytest.approx(-1.0)
    assert max(energies) == energies[-1] == pytest.approx(0.0, abs=1e-12)


def test_package_exports():
    assert popcornn.find_ts is find_ts
    assert popcornn.default_stages is default_stages
