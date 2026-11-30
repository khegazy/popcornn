"""The transition-state (TS) loss and the per-stage ``track_ts`` flag.

The TS loss is a weighted sum of integrands evaluated at the TS time found by
each step's ``ts_search`` (Hegazy et al., arXiv:2611.22272 (2026),
Supplementary Note B.5, Eq. B47). Adam steps on its gradient plus the path
integral's, but only the path integral's gradient norm decides convergence.
``PathOptimizer.optimization_step`` returns both in a ``StepLosses``.

Part 1 (tests 1-6) builds ``PathOptimizer`` and
``PathIntegrator`` directly on Muller-Brown, with pvre at popcornn's shipped
tolerances (``rtol=1``, ``atol=0``). Part 2 (tests 7 and 8) runs ``Popcornn``
with YAML-style stage dicts and conftest's ``cheap_integrator_params``, since
it checks wiring, flags and log lines, not values.
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path

import pytest
import torch
import yaml

import popcornn.popcornn
from popcornn import Popcornn
from popcornn.optimization.optimizer import PathOptimizer, StepLosses
from popcornn.paths.base_path import BasePath
from popcornn.tools import PathIntegrator
from tests import (
    CHEAP_TOLERANCES,
    IMAGES_DIR,
    NO_TS_IMAGES,
    NO_TS_MESSAGE,
    REFERENCE_TOL,
    TEST_SEED,
    make_path,
    starting_mesh,
)

MB_IMAGES = str(IMAGES_DIR / "muller_brown.json")
MB_ENDPOINTS = [[-0.558, 1.442], [0.623, 0.028]]  # the 2-image Muller-Brown run
EXAMPLE_CONFIGS = Path(__file__).parents[1] / "examples" / "configs"
TS_FIELDS = ("ts_time", "ts_energy", "ts_force", "ts_force_mag", "barrier", "n_peaks")
SKIP_WARNING = "the path has no transition state, so the TS losses are skipped"

# Limit on |grad(TS loss on) - grad(TS loss off) - reference TS gradient|,
# relative to the largest entry of grad(TS loss off) (test 2). The two runs
# compute the path integral identically, so the only error is the rounding of
# one addition and one subtraction. Measured worst over starting_mesh(0..9),
# both gradient modes, CPU (2026-11-30): 5.4e-17.
ADDITION_ROUNDING_LIMIT = 1e-15


# ---------------------------------------------------------------------------
# Part 1: PathOptimizer and PathIntegrator directly
# ---------------------------------------------------------------------------


def _integrator(
    device: torch.device,
    integrate_gradient: bool,
    pvre_scale: float = 1.0,
    mesh_seed: int = TEST_SEED,
    **kwargs,
) -> PathIntegrator:
    """A pvre integrator at the shipped tolerances, with ``track_ts`` on."""
    return PathIntegrator(
        **{
            "path_integrand_names": ["pvre"],
            "path_integrand_scales": [pvre_scale],
            "rtol": 1.0,
            "atol": 0.0,
            "max_batch": 500,
            "runtime_checks": True,
            "initial_mesh": starting_mesh(mesh_seed),
            "integrate_gradient": integrate_gradient,
            "track_ts": True,
            "device": device,
            "dtype": torch.float64,
            **kwargs,
        }
    )


def _optimizer(path: BasePath, **kwargs) -> PathOptimizer:
    """Adam on ``path`` with ``track_ts`` on; ``kwargs`` add or replace settings."""
    return PathOptimizer(
        **{
            "path": path,
            "optimizer": {"name": "adam", "lr": 1e-3},
            "track_ts": True,
            "device": path.device,
            "dtype": torch.float64,
            **kwargs,
        }
    )


def _params(path: BasePath) -> list[torch.Tensor]:
    """The parameters the integrator and the TS loss differentiate."""
    return [p for p in path.parameters() if p.requires_grad]


def _grad(path: BasePath) -> torch.Tensor:
    """``param.grad`` of every parameter, flattened into one ``[D]`` vector."""
    return torch.cat([p.grad.reshape(-1) for p in _params(path)])


def _step(
    path: BasePath, integrator: PathIntegrator, **optimizer_kwargs
) -> tuple[StepLosses, torch.Tensor]:
    """One step of a fresh optimizer that leaves the path unchanged.

    Returns the step's losses and the flat ``param.grad`` it left.
    """
    losses = _optimizer(path, **optimizer_kwargs).optimization_step(
        path, integrator, update_path=False
    )
    return losses, _grad(path)


def _reference(
    path: BasePath, names: list[str], scales: list[float]
) -> tuple[torch.Tensor, torch.Tensor]:
    """The TS loss and its flat gradient at ``path.ts_time``, by hand.

    Independent of the integrand classes, ``evaluate_integrand_sum`` and the
    optimizer: ``E`` is the energy and ``F_mag`` the norm of the force, both
    read from one ``path`` call, and the gradient comes from
    ``torch.autograd.grad``.
    """
    t = path.ts_time.detach().reshape(1, 1)
    out = path(t, return_energies=True, return_forces=True)
    per_name = {"E": out.energies[0, 0], "F_mag": torch.linalg.norm(out.forces[0])}
    value = sum(w * per_name[name] for name, w in zip(names, scales, strict=True))
    grads = torch.autograd.grad(value, _params(path))
    return value.detach(), torch.cat([g.reshape(-1) for g in grads])


@pytest.fixture
def mb_path(device: torch.device, dtype: torch.dtype) -> BasePath:
    """A fresh Muller-Brown MLP path on every device and dtype; it has one TS
    (at t ~ 0.52 in float64 and t ~ 0.47 in float32)."""
    return make_path(MB_IMAGES, "muller_brown", device, dtype)


@pytest.fixture
def mb_path_cpu() -> BasePath:
    return make_path(MB_IMAGES, "muller_brown", torch.device("cpu"), torch.float64)


@pytest.mark.parametrize("integrate_gradient", [True, False])
@pytest.mark.parametrize(
    ("names", "scales", "norm"),
    [
        (["F_mag"], [1.0], "2"),
        (["E", "F_mag"], [0.5, 2.0], "2"),
        (["E", "F_mag"], [0.5, 2.0], "max"),
    ],
    ids=["F_mag", "E+F_mag", "E+F_mag-max_norm"],
)
def test_ts_gradient_matches_autograd_reference(
    mb_path, device, dtype, integrate_gradient, names, scales, norm
):
    """Test 1. With pvre at scale 0 the path integral adds exactly zero, so
    ``param.grad`` is the TS term alone, ``sum_j w_j dl_j/dtheta`` at the TS
    time held fixed. It, ``losses.ts`` and ``losses.ts_grad_norm`` match a
    reference taken by hand. Runs on CUDA and in float32 too: the TS time
    must stay on the path's device and in its dtype. Measured worst in
    float32 over starting_mesh(0..9), both modes, CPU and A100: 0
    (2026-11-30), as in float64."""
    integrator = _integrator(
        device, integrate_gradient, pvre_scale=0.0, norm=norm, dtype=dtype
    )
    losses, grad = _step(
        mb_path,
        integrator,
        ts_time_loss_names=names,
        ts_time_loss_scales=scales,
        dtype=dtype,
    )
    assert mb_path.ts_time is not None, "the test needs a path with a TS"
    value, reference = _reference(mb_path, names, scales)
    reference_norm = reference.norm() if norm == "2" else reference.abs().max()

    tol = REFERENCE_TOL[dtype]
    assert (grad - reference).abs().max() <= tol * reference.abs().max()
    assert losses.ts.shape == ()
    assert abs(losses.ts - value) <= tol * abs(value)
    assert abs(losses.ts_grad_norm - reference_norm) <= tol * reference_norm


@pytest.mark.parametrize("integrate_gradient", [True, False])
def test_terms_add_and_path_entry_is_unchanged(mb_path_cpu, integrate_gradient):
    """Test 2. Adding the TS loss adds exactly its reference gradient to
    ``param.grad`` and leaves the path entries, the convergence signal among
    them, as they are without the loss. ``total`` is the path loss plus the TS
    loss."""
    device = mb_path_cpu.device
    integrator_off = _integrator(device, integrate_gradient, track_loss=True)
    integrator_on = _integrator(device, integrate_gradient, track_loss=True)
    losses_off, grad_off = _step(mb_path_cpu, integrator_off)
    losses_on, grad_on = _step(mb_path_cpu, integrator_on, ts_time_loss_names=["F_mag"])
    _, reference = _reference(mb_path_cpu, ["F_mag"], [1.0])

    grad_integral_on = integrator_on.integral_output.grad_integral
    assert torch.equal(grad_integral_on, integrator_off.integral_output.grad_integral)
    assert torch.equal(grad_integral_on, grad_off)
    assert torch.equal(losses_on.path_grad_norm, losses_off.path_grad_norm)
    assert torch.equal(losses_on.path, losses_off.path)
    assert torch.equal(losses_off.total, losses_off.path)
    assert torch.equal(losses_on.total, losses_on.path + losses_on.ts)
    error = (grad_on - grad_off - reference).abs().max()
    assert error <= ADDITION_ROUNDING_LIMIT * grad_off.abs().max()


@pytest.mark.parametrize("integrate_gradient", [True, False])
def test_no_ts_skips_the_loss(caplog, integrate_gradient):
    """Test 3. On a path with no TS the loss adds nothing, its entries are
    None, every skip is counted, and each stage (one optimizer) warns once.
    Checks wiring and compares two identical runs, so it uses the cheap
    tolerances: at rtol=1, atol=0 the sphere's pvre integral took minutes."""
    device = torch.device("cpu")
    path = make_path(NO_TS_IMAGES, "sphere", device, torch.float64)
    integrator_off = _integrator(device, integrate_gradient, **CHEAP_TOLERANCES)
    integrator_on = _integrator(device, integrate_gradient, **CHEAP_TOLERANCES)
    optimizer_off = _optimizer(path)
    optimizer_on = _optimizer(path, ts_time_loss_names=["F_mag"])
    with caplog.at_level(logging.WARNING, logger="popcornn"):
        for _ in range(3):
            optimizer_off.optimization_step(path, integrator_off, update_path=False)
            grad_off = _grad(path)
            losses = optimizer_on.optimization_step(
                path, integrator_on, update_path=False
            )
            assert path.ts_time is None
            assert torch.equal(_grad(path), grad_off)
            assert losses.ts is None
            assert losses.ts_grad_norm is None
        assert optimizer_on.ts_loss_skips == 3
        assert optimizer_off.ts_loss_skips == 0

        next_stage = _optimizer(path, ts_time_loss_names=["F_mag"])
        next_stage.optimization_step(path, integrator_on, update_path=False)
        assert next_stage.ts_loss_skips == 1

    warnings = [r for r in caplog.records if SKIP_WARNING in r.getMessage()]
    assert [r.levelno for r in warnings] == [logging.WARNING] * 2
    assert all(r.name == "popcornn.optimization.optimizer" for r in warnings)


@pytest.mark.parametrize("integrate_gradient", [True, False])
def test_convergence_reads_only_the_path_norm(mb_path_cpu, integrate_gradient):
    """Test 4. The threshold is put between the path norm and the total norm
    (path + TS) in both orders. The stage converges exactly when the path norm
    is below it, whatever the total norm. Each threshold is set from a probe
    step, then checked on a fresh, identical step."""
    path = mb_path_cpu
    device = path.device

    def step_converged(threshold: float, **ts_loss) -> bool:
        optimizer = _optimizer(path, threshold=threshold, patience=1, **ts_loss)
        optimizer.optimization_step(
            path, _integrator(device, integrate_gradient), update_path=False
        )
        return optimizer.converged

    # The path gradient alone, and the TS gradients of F_mag and E at weight 1.
    _, grad_path = _step(path, _integrator(device, integrate_gradient))
    _, grad_f = _reference(path, ["F_mag"], [1.0])
    _, grad_e = _reference(path, ["E"], [1.0])
    # Total above, path below: F_mag at a weight whose gradient is 10 times
    # the path gradient's norm, so the total norm is at least 9 times larger.
    # Total below, path above: E at the weight w* that cancels the part of the
    # path gradient along the TS gradient of E.
    w_up = 10 * grad_path.norm().item() / grad_f.norm().item()
    w_star = -(grad_path @ grad_e).item() / (grad_e @ grad_e).item()
    for name, weight, total_is_larger in [("F_mag", w_up, True), ("E", w_star, False)]:
        ts_loss = {"ts_time_loss_names": [name], "ts_time_loss_scales": [weight]}
        losses, grad = _step(path, _integrator(device, integrate_gradient), **ts_loss)
        path_norm, total_norm = losses.path_grad_norm.item(), grad.norm().item()
        assert (total_norm > path_norm) is total_is_larger, (
            name,
            path_norm,
            total_norm,
        )
        converged = step_converged(math.sqrt(path_norm * total_norm), **ts_loss)
        assert converged is total_is_larger, name


@pytest.mark.parametrize("integrate_gradient", [True, False])
def test_ts_entries_none_when_loss_off_or_zero_weight(mb_path_cpu, integrate_gradient):
    """Test 5. Without a TS loss, and with one whose weights are all 0, the TS
    entries are None and ``param.grad`` is the path gradient alone. With
    ``track_loss`` off, ``path`` and ``total`` are None too."""
    device = mb_path_cpu.device
    losses_off, grad_off = _step(mb_path_cpu, _integrator(device, integrate_gradient))
    losses_zero, grad_zero = _step(
        mb_path_cpu,
        _integrator(device, integrate_gradient),
        ts_time_loss_names=["E", "F_mag"],
        ts_time_loss_scales=[0.0, 0.0],
    )
    assert mb_path_cpu.ts_time is not None, "the test needs a path with a TS"
    for losses in (losses_off, losses_zero):
        assert losses.ts is None
        assert losses.ts_grad_norm is None
        assert losses.path is None
        assert losses.total is None
    assert torch.equal(grad_zero, grad_off)


def test_ts_loss_needs_track_ts(mb_path_cpu):
    """Test 6. A TS loss in a stage with track_ts off raises when the stage
    is built."""
    with pytest.raises(ValueError, match="ts_time_loss_names needs the TS search"):
        _optimizer(mb_path_cpu, track_ts=False, ts_time_loss_names=["F_mag"])


@pytest.mark.parametrize(
    ("kwargs", "error", "match"),
    [
        ({"ts_time_loss_scales": [1.0]}, ValueError, "without ts_time_loss_names"),
        ({"ts_time_loss_names": ["nope"]}, ValueError, "Unknown integrand"),
        (
            {"ts_time_loss_names": ["E", "F_mag"], "ts_time_loss_scales": [1.0]},
            ValueError,
            "does not match",
        ),
        ({"ts_time_loss_scheduler": {}}, TypeError, "unexpected keyword"),
        ({"ts_time_loss_schedulers": {}}, TypeError, "unexpected keyword"),
        ({"ts_time_loss_kwargs": {}}, TypeError, "unexpected keyword"),
    ],
    ids=[
        "scales_only",
        "unknown_name",
        "count_mismatch",
        "scheduler",
        "schedulers",
        "kwargs",
    ],
)
def test_ts_loss_config_errors(mb_path_cpu, kwargs, error, match):
    """Test 6. Bad TS-loss settings raise when the optimizer is built."""
    with pytest.raises(error, match=match):
        _optimizer(mb_path_cpu, **kwargs)


def test_ts_loss_refuses_a_stale_ts(mb_path_cpu):
    """Test 6. An integrator without samples runs no TS search, so the TS
    loss would read a TS left over from an earlier step: it raises."""
    integrator = _integrator(mb_path_cpu.device, True, track_ts=False)
    optimizer = _optimizer(mb_path_cpu, ts_time_loss_names=["F_mag"])
    with pytest.raises(ValueError, match="build it with track_ts=True"):
        optimizer.optimization_step(mb_path_cpu, integrator, update_path=False)


# ---------------------------------------------------------------------------
# Part 2: the flag and the logs through Popcornn
# ---------------------------------------------------------------------------


def _stage(integrator_params: dict, n_iter: int = 1, **keys) -> dict:
    """A Muller-Brown pvre stage dict, as a YAML config would give it.

    ``keys`` are extra stage keys (``track_ts``) or, under ``optimizer``,
    extra ``optimizer_params`` (the TS-loss keys).
    """
    optimizer_params = {"optimizer": {"name": "adam", "lr": 1e-3}}
    optimizer_params.update(keys.pop("optimizer", {}))
    return {
        "potential_params": {"name": "muller_brown"},
        "integrator_params": {**integrator_params, "path_integrand_names": "pvre"},
        "optimizer_params": optimizer_params,
        "num_optimizer_iterations": n_iter,
        **keys,
    }


def _popcornn(images=MB_ENDPOINTS, **kwargs) -> Popcornn:
    return Popcornn(
        images=images,
        path_params={"name": "mlp", "width": 8, "depth": 2, "activation": "gelu"},
        device="cpu",
        dtype="float64",
        **kwargs,
    )


def _record_constructions(monkeypatch, events: list) -> None:
    """Record the ``track_ts`` each stage passes to PathIntegrator and
    PathOptimizer, and every ts_search call, in order, in ``events``."""
    for name in ("PathIntegrator", "PathOptimizer"):
        cls = getattr(popcornn.popcornn, name)

        def build(*args, _cls=cls, _name=name, **kwargs):
            events.append((_name, kwargs["track_ts"]))
            return _cls(*args, **kwargs)

        monkeypatch.setattr(popcornn.popcornn, name, build)
    search = BasePath.ts_search

    def counted_search(self, samples):
        events.append("ts_search")
        return search(self, samples)

    monkeypatch.setattr(BasePath, "ts_search", counted_search)


def test_stage_flag_guards_every_ts_search(monkeypatch, cheap_integrator_params):
    """Test 7. A stage with track_ts off runs no TS search at all, not even at
    its end; a stage with it on runs one per iteration and one at the end."""
    events = []
    _record_constructions(monkeypatch, events)
    _popcornn(quiet=True).optimize_path(
        _stage(cheap_integrator_params, n_iter=2, track_ts=False),
        _stage(cheap_integrator_params, n_iter=2),
    )
    assert events == [
        ("PathIntegrator", False),
        ("PathOptimizer", False),
        ("PathIntegrator", True),
        ("PathOptimizer", True),
        "ts_search",
        "ts_search",
        "ts_search",
    ]


@pytest.mark.parametrize(
    ("constructor", "stage", "expected"),
    [
        ({}, {}, True),
        ({"track_ts": False}, {"track_ts": True}, True),
        ({"track_ts": True}, {"track_ts": False}, False),
        ({"track_ts": False}, {}, False),
    ],
    ids=["default", "stage_on", "stage_off", "constructor_off"],
)
def test_stage_track_ts_overrides_constructor(
    monkeypatch, cheap_integrator_params, constructor, stage, expected
):
    """Test 7. The constructor's track_ts defaults to True; a stage's value
    wins when given, and both PathIntegrator and PathOptimizer get it."""
    events = []
    _record_constructions(monkeypatch, events)
    mep = _popcornn(quiet=True, **constructor)
    assert mep.track_ts is constructor.get("track_ts", True)
    mep.optimize_path(_stage(cheap_integrator_params, **stage))
    assert events[:2] == [("PathIntegrator", expected), ("PathOptimizer", expected)]


@pytest.mark.parametrize("where", ["constructor", "stage"])
def test_track_ts_must_be_a_bool(cheap_integrator_params, where):
    """Test 7. A string such as "false" would be truthy; it raises instead."""
    mep = _popcornn(
        quiet=True, **({"track_ts": "false"} if where == "constructor" else {})
    )
    stage = _stage(
        cheap_integrator_params, **({"track_ts": "false"} if where == "stage" else {})
    )
    with pytest.raises(TypeError, match="track_ts must be True or False"):
        mep.optimize_path(stage)


def test_ts_loss_in_stage_with_flag_off_raises(cheap_integrator_params):
    """Test 6, through Popcornn: the stage is refused before it runs."""
    stage = _stage(
        cheap_integrator_params,
        track_ts=False,
        optimizer={"ts_time_loss_names": ["F_mag"]},
    )
    with pytest.raises(ValueError, match="track_ts is off"):
        _popcornn(quiet=True).optimize_path(stage)


def test_last_stage_without_track_ts_clears_the_ts(capsys, cheap_integrator_params):
    """Test 7. A stage with track_ts off clears the TS an earlier stage found,
    logs no barrier or |F| (neither in its rows, where the earlier TS is still
    on the path, nor at its end), and makes get_ts raise, naming track_ts. The
    flag comes from the stage in the first run and from the constructor in the
    second, so the rows' TS columns are checked to follow the stage's value."""
    mep = _popcornn(track_ts=False)
    mep.optimize_path(_stage(cheap_integrator_params, track_ts=True))
    assert mep.path.ts_time is not None, "the test needs a first stage with a TS"
    rows = _table_rows(capsys.readouterr().out.splitlines())
    assert all(math.isfinite(float(row[6])) for row in rows)  # barrier

    mep.optimize_path(_stage(cheap_integrator_params))
    screen = capsys.readouterr().out.splitlines()
    for row in _table_rows(screen):
        assert row[6:] == ["—"] * 4  # barrier, force, ts_time, peaks
    last_line = screen[-1]
    assert last_line.endswith("barrier=—  ts_force_norm=—"), last_line
    assert all(getattr(mep.path, field) is None for field in TS_FIELDS)
    with pytest.raises(ValueError, match="track_ts was off") as raised:
        mep.get_ts()
    assert NO_TS_MESSAGE in str(raised.value)


def test_example_interpolation_stages_turn_track_ts_off():
    """Test 7. Every geodesic interpolation stage of the example configs sets
    track_ts: false, and there is at least one (gg3.yaml). The last stage of
    every config has track_ts on (from the stage, else the constructor, whose
    default is True), since ``examples/run.py`` reads the TS with get_ts."""
    n_interpolation_stages = 0
    for config_path in sorted(EXAMPLE_CONFIGS.glob("*.yaml")):
        config = yaml.safe_load(config_path.read_text())
        stages = config.get("optimization_params", [])
        for stage in stages:
            names = stage["integrator_params"]["path_integrand_names"]
            if "geodesic" in ([names] if isinstance(names, str) else names):
                n_interpolation_stages += 1
                assert stage.get("track_ts") is False, config_path.name
        constructor = config.get("initialization_params", {}).get("track_ts", True)
        assert stages[-1].get("track_ts", constructor) is True, config_path.name
    assert n_interpolation_stages >= 1


def _metrics(log_path: Path, stage_idx: int) -> list[dict]:
    lines = (log_path / f"stage_{stage_idx}_metrics.jsonl").read_text().splitlines()
    return [json.loads(line) for line in lines]


def _table_rows(screen: list[str]) -> list[list[str]]:
    """The per-iteration rows of the progress table, split into columns:
    iter, step_s, loss, grad, ts_loss, ts_grad, barrier, force, ts_time, peaks."""
    return [
        line.split()
        for line in screen
        if line.split()[:1] and line.split()[0].isdigit()
    ]


def test_ts_loss_columns_and_metrics(tmp_path, capsys, cheap_integrator_params):
    """Test 8. With a TS loss the table and the metrics file show its value and
    gradient norm; without one they show "—" and null."""
    mep = _popcornn(log_path=str(tmp_path))
    mep.optimize_path(
        _stage(
            cheap_integrator_params,
            n_iter=2,
            optimizer={"ts_time_loss_names": ["F_mag"]},
        ),
        _stage(cheap_integrator_params, n_iter=2),
    )
    rows = _table_rows(capsys.readouterr().out.splitlines())
    assert len(rows) == 4
    for row in rows[:2]:
        assert math.isfinite(float(row[4]))  # ts_loss
        assert math.isfinite(float(row[5]))  # ts_grad
    for row in rows[2:]:
        assert row[4:6] == ["—", "—"]

    for row in _metrics(tmp_path, 0):
        assert isinstance(row["ts_loss"], float)
        assert isinstance(row["ts_grad_norm"], float)
        assert row["ts_loss_skips"] == 0
    for row in _metrics(tmp_path, 1):
        assert row["ts_loss"] is None
        assert row["ts_grad_norm"] is None
        assert row["ts_loss_skips"] == 0


def test_skips_warned_once_per_stage_and_counted(
    tmp_path, capsys, cheap_integrator_params
):
    """Test 8. On a path with no TS, each stage with a TS loss logs one
    warning and counts every skip in its metrics file."""
    stage = _stage(
        cheap_integrator_params, n_iter=2, optimizer={"ts_time_loss_names": ["F_mag"]}
    )
    stage["potential_params"]["name"] = "sphere"
    mep = _popcornn(images=NO_TS_IMAGES, log_path=str(tmp_path))
    mep.optimize_path(stage, stage)

    screen = capsys.readouterr().out.splitlines()
    assert sum(SKIP_WARNING in line for line in screen) == 2
    for stage_idx in (0, 1):
        rows = _metrics(tmp_path, stage_idx)
        assert [row["ts_loss_skips"] for row in rows] == [1, 2]
        assert all(row["ts_loss"] is None for row in rows)
