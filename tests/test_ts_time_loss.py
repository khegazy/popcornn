"""The transition-state (TS) loss and the per-stage ``track_ts`` flag.

The TS loss is a weighted sum of path losses evaluated at the TS time found by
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
from popcornn.loss import TSLossResult
from popcornn.optimization.optimizer import StepLosses
from popcornn.path.base_path import BasePath
from tests import (
    ADDITION_ROUNDING_LIMIT,
    CHEAP_TOLERANCES,
    NO_TS_IMAGES,
    NO_TS_MESSAGE,
    REFERENCE_TOL,
    TS_LOSS_SKIP_WARNING,
    flat_grad,
    loss_reference,
    make_path,
    mb_popcornn,
    mb_stage,
    progress_table_rows,
    stage_metrics,
    step_without_update,
    ts_integrator,
    ts_optimizer,
)

EXAMPLE_CONFIGS = Path(__file__).parents[1] / "examples" / "configs"
TS_FIELDS = (
    "ts_time",
    "ts_energy",
    "ts_force",
    "ts_force_mag",
    "barrier",
    "endpoint_energies",
    "n_peaks",
)


# ---------------------------------------------------------------------------
# Part 1: PathOptimizer and PathIntegrator directly
# ---------------------------------------------------------------------------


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
    time held fixed. It, ``losses.ts_time_loss.value`` and
    ``losses.ts_time_loss.grad_norm`` match a reference taken by hand. Runs on CUDA and in float32 too: the TS time
    must stay on the path's device and in its dtype. Measured worst in
    float32 over starting_mesh(0..9), both modes, CPU and A100: 0
    (2026-11-30), as in float64."""
    integrator = ts_integrator(
        device, integrate_gradient, pvre_scale=0.0, norm=norm, dtype=dtype
    )
    losses, grad = step_without_update(
        mb_path,
        integrator,
        ts_time_loss={"names": names, "scales": scales},
    )
    assert mb_path.ts_time is not None, "the test needs a path with a TS"
    value, reference = loss_reference(mb_path, names, scales)
    reference_norm = reference.norm() if norm == "2" else reference.abs().max()

    tol = REFERENCE_TOL[dtype]
    assert (grad - reference).abs().max() <= tol * reference.abs().max()
    assert losses.ts_time_loss.value.shape == ()
    assert abs(losses.ts_time_loss.value - value) <= tol * abs(value)
    assert abs(losses.ts_time_loss.grad_norm - reference_norm) <= tol * reference_norm


@pytest.mark.parametrize("integrate_gradient", [True, False])
def test_terms_add_and_path_entry_is_unchanged(mb_path_cpu, integrate_gradient):
    """Test 2. Adding the TS loss adds exactly its reference gradient to
    ``param.grad`` and leaves the path entries, the convergence signal among
    them, as they are without the loss. ``total`` is the path loss plus the TS
    loss."""
    device = mb_path_cpu.device
    integrator_off = ts_integrator(device, integrate_gradient, track_loss=True)
    integrator_on = ts_integrator(device, integrate_gradient, track_loss=True)
    losses_off, grad_off = step_without_update(mb_path_cpu, integrator_off)
    losses_on, grad_on = step_without_update(
        mb_path_cpu, integrator_on, ts_time_loss={"names": ["F_mag"]}
    )
    _, reference = loss_reference(mb_path_cpu, ["F_mag"], [1.0])

    grad_integral_on = integrator_on.integral_output.grad_integral
    assert torch.equal(grad_integral_on, integrator_off.integral_output.grad_integral)
    assert torch.equal(grad_integral_on, grad_off)
    assert torch.equal(losses_on.path_grad_norm, losses_off.path_grad_norm)
    assert torch.equal(losses_on.path, losses_off.path)
    assert torch.equal(losses_off.total, losses_off.path)
    assert torch.equal(losses_on.total, losses_on.path + losses_on.ts_time_loss.value)
    error = (grad_on - grad_off - reference).abs().max()
    assert error <= ADDITION_ROUNDING_LIMIT * grad_off.abs().max()


@pytest.mark.parametrize("integrate_gradient", [True, False])
def test_no_ts_skips_the_loss(caplog, integrate_gradient):
    """Test 3. On a path with no TS the loss adds nothing, its result is
    None, every skip is counted, and each stage (one optimizer) warns once.
    Checks wiring and compares two identical runs, so it uses the cheap
    tolerances: at rtol=1, atol=0 the sphere's pvre integral took minutes."""
    device = torch.device("cpu")
    path = make_path(NO_TS_IMAGES, "sphere", device, torch.float64)
    integrator_off = ts_integrator(device, integrate_gradient, **CHEAP_TOLERANCES)
    integrator_on = ts_integrator(device, integrate_gradient, **CHEAP_TOLERANCES)
    optimizer_off = ts_optimizer(path, integrator_off)
    optimizer_on = ts_optimizer(path, integrator_on, ts_time_loss={"names": ["F_mag"]})
    with caplog.at_level(logging.WARNING, logger="popcornn"):
        for _ in range(3):
            optimizer_off.optimization_step(update_path=False)
            grad_off = flat_grad(path)
            losses = optimizer_on.optimization_step(update_path=False)
            assert path.ts_time is None
            assert torch.equal(flat_grad(path), grad_off)
            assert losses.ts_time_loss is None
        assert optimizer_on.ts_loss_skips == 3
        assert optimizer_off.ts_loss_skips == 0

        next_stage = ts_optimizer(
            path, integrator_on, ts_time_loss={"names": ["F_mag"]}
        )
        next_stage.optimization_step(update_path=False)
        assert next_stage.ts_loss_skips == 1

    warnings = [r for r in caplog.records if TS_LOSS_SKIP_WARNING in r.getMessage()]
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
        optimizer = ts_optimizer(
            path,
            ts_integrator(device, integrate_gradient),
            threshold=threshold,
            patience=1,
            **ts_loss,
        )
        optimizer.optimization_step(update_path=False)
        return optimizer.converged

    # The path gradient alone, and the TS gradients of F_mag and E at weight 1.
    _, grad_path = step_without_update(path, ts_integrator(device, integrate_gradient))
    _, grad_f = loss_reference(path, ["F_mag"], [1.0])
    _, grad_e = loss_reference(path, ["E"], [1.0])
    # Total above, path below: F_mag at a weight whose gradient is 10 times
    # the path gradient's norm, so the total norm is at least 9 times larger.
    # Total below, path above: E at the weight w* that cancels the part of the
    # path gradient along the TS gradient of E.
    w_up = 10 * grad_path.norm().item() / grad_f.norm().item()
    w_star = -(grad_path @ grad_e).item() / (grad_e @ grad_e).item()
    for name, weight, total_is_larger in [("F_mag", w_up, True), ("E", w_star, False)]:
        ts_loss = {"ts_time_loss": {"names": [name], "scales": [weight]}}
        losses, grad = step_without_update(
            path, ts_integrator(device, integrate_gradient), **ts_loss
        )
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
    result is None and ``param.grad`` is the path gradient alone. With
    ``track_loss`` off, ``path`` and ``total`` are None too."""
    device = mb_path_cpu.device
    losses_off, grad_off = step_without_update(
        mb_path_cpu, ts_integrator(device, integrate_gradient)
    )
    losses_zero, grad_zero = step_without_update(
        mb_path_cpu,
        ts_integrator(device, integrate_gradient),
        ts_time_loss={"names": ["E", "F_mag"], "scales": [0.0, 0.0]},
    )
    assert mb_path_cpu.ts_time is not None, "the test needs a path with a TS"
    for losses in (losses_off, losses_zero):
        assert losses.ts_time_loss is None
        assert losses.path is None
        assert losses.total is None
    assert torch.equal(grad_zero, grad_off)


def test_ts_loss_needs_track_ts(mb_path_cpu):
    """Test 6. A TS loss in a stage with track_ts off raises when the stage
    is built."""
    with pytest.raises(ValueError, match="ts_time_loss needs the TS search"):
        ts_optimizer(mb_path_cpu, track_ts=False, ts_time_loss={"names": ["F_mag"]})


@pytest.mark.parametrize(
    ("kwargs", "error", "match"),
    [
        ({"scales": [1.0]}, TypeError, "missing required key.*'names'"),
        ({"names": ["nope"]}, ValueError, "Unknown loss"),
        ({"names": ["E", "F_mag"], "scales": [1.0]}, ValueError, "does not match"),
        ({"names": ["F_mag"], "scheduler": {}}, TypeError, "unknown key 'scheduler'"),
        (
            {"names": ["F_mag"], "schedulers": {"E": {"name": "anneal"}}},
            ValueError,
            "schedulers has keys that are not in the loss names",
        ),
        (
            {"names": ["F_mag"], "schedulers": {"F_mag": {"name": "nope"}}},
            ValueError,
            "Unknown scheduler",
        ),
        (["F_mag"], TypeError, "ts_time_loss must be a dict"),
    ],
    ids=[
        "scales_only",
        "unknown_name",
        "count_mismatch",
        "scheduler",
        "schedulers_stray_name",
        "schedulers_unknown_class",
        "not_a_dict",
    ],
)
def test_ts_loss_config_errors(mb_path_cpu, kwargs, error, match):
    """Test 6. Bad ``ts_time_loss`` settings raise when the optimizer is built."""
    with pytest.raises(error, match=match):
        ts_optimizer(mb_path_cpu, ts_time_loss=kwargs)


@pytest.mark.parametrize(
    "key",
    [
        "ts_time_loss_names",
        "ts_time_loss_scales",
        "ts_region_loss_names",
        "ts_region_loss_scales",
        "ts_region_loss_window",
        "ts_region_loss_rtol",
        "ts_region_loss_atol",
    ],
)
def test_flat_ts_loss_keys_are_rejected(mb_path_cpu, key):
    """Test 6. The flat TS-loss keys of popcornn 0.6.0 raise instead of being
    ignored: their settings now go in the ``ts_time_loss`` and
    ``ts_region_loss`` dicts."""
    with pytest.raises(TypeError, match="unexpected keyword"):
        ts_optimizer(mb_path_cpu, **{key: None})


def test_ts_loss_refuses_a_stale_ts(mb_path_cpu):
    """Test 6. An integrator without samples runs no TS search, so the TS
    loss would read a TS left over from an earlier step: it raises."""
    integrator = ts_integrator(mb_path_cpu.device, True, track_ts=False)
    optimizer = ts_optimizer(mb_path_cpu, integrator, ts_time_loss={"names": ["F_mag"]})
    with pytest.raises(ValueError, match="build it with track_ts=True"):
        optimizer.optimization_step(update_path=False)


# ---------------------------------------------------------------------------
# Part 2: the flag and the logs through Popcornn
# ---------------------------------------------------------------------------


def _record_constructions(monkeypatch, events: list) -> None:
    """Record the ``track_ts`` each stage passes to PathIntegrator and
    PathOptimizer, and every ts_search call, in order, in ``events``."""
    for name in ("PathIntegrator", "PathOptimizer"):
        cls = getattr(popcornn.popcornn, name)

        def build(*args, _cls=cls, _name=name, **kwargs):
            events.append((_name, kwargs["track_ts"]))
            return _cls(*args, **kwargs)

        build.KEY = getattr(cls, "KEY", None)  # PathIntegrator.KEY is read by Popcornn
        monkeypatch.setattr(popcornn.popcornn, name, build)
    search = BasePath.ts_search

    def counted_search(self, samples, **kwargs):
        events.append("ts_search")
        return search(self, samples, **kwargs)

    monkeypatch.setattr(BasePath, "ts_search", counted_search)


def test_stage_flag_guards_every_ts_search(monkeypatch, cheap_integrator_params):
    """Test 7. A stage with track_ts off runs no TS search at all, not even at
    its end; a stage with it on runs one per iteration and one at the end."""
    events = []
    _record_constructions(monkeypatch, events)
    mb_popcornn(quiet=True).optimize_path(
        mb_stage(cheap_integrator_params, n_iter=2, track_ts=False),
        mb_stage(cheap_integrator_params, n_iter=2),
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
    reaction_path = mb_popcornn(quiet=True, **constructor)
    assert reaction_path.track_ts is constructor.get("track_ts", True)
    reaction_path.optimize_path(mb_stage(cheap_integrator_params, **stage))
    assert events[:2] == [("PathIntegrator", expected), ("PathOptimizer", expected)]


@pytest.mark.parametrize("where", ["constructor", "stage"])
def test_track_ts_must_be_a_bool(cheap_integrator_params, where):
    """Test 7. A string such as "false" would be truthy; it raises instead."""
    reaction_path = mb_popcornn(
        quiet=True, **({"track_ts": "false"} if where == "constructor" else {})
    )
    stage = mb_stage(
        cheap_integrator_params, **({"track_ts": "false"} if where == "stage" else {})
    )
    with pytest.raises(TypeError, match="track_ts must be True or False"):
        reaction_path.optimize_path(stage)


def test_ts_loss_in_stage_with_flag_off_raises(cheap_integrator_params):
    """Test 6, through Popcornn: the stage is refused before it runs, so the
    TS an earlier stage found is kept (a stage with track_ts off clears it
    only once the stage is built)."""
    reaction_path = mb_popcornn(quiet=True)
    reaction_path.optimize_path(mb_stage(cheap_integrator_params, track_ts=True))
    ts_time = reaction_path.path.ts_time
    assert ts_time is not None, "the test needs a first stage with a TS"
    stage = mb_stage(
        cheap_integrator_params,
        track_ts=False,
        optimizer={"ts_time_loss": {"names": ["F_mag"]}},
    )
    with pytest.raises(ValueError, match="track_ts is off"):
        reaction_path.optimize_path(stage)
    assert reaction_path.path.ts_time is ts_time


def test_last_stage_without_track_ts_clears_the_ts(capsys, cheap_integrator_params):
    """Test 7. A stage with track_ts off clears the TS an earlier stage found,
    logs no barrier or |F| (neither in its rows, where the earlier TS is still
    on the path, nor at its end), and makes get_ts raise, naming track_ts. The
    flag comes from the stage in the first run and from the constructor in the
    second, so the rows' TS columns are checked to follow the stage's value."""
    reaction_path = mb_popcornn(track_ts=False)
    reaction_path.optimize_path(mb_stage(cheap_integrator_params, track_ts=True))
    assert reaction_path.path.ts_time is not None, (
        "the test needs a first stage with a TS"
    )
    rows = progress_table_rows(capsys.readouterr().out.splitlines())
    assert all(math.isfinite(float(row["barrier"])) for row in rows)

    reaction_path.optimize_path(mb_stage(cheap_integrator_params))
    screen = capsys.readouterr().out.splitlines()
    for row in progress_table_rows(screen):
        assert [row[column] for column in ("barrier", "force", "ts_time", "peaks")] == [
            "—"
        ] * 4
    last_line = screen[-1]
    assert last_line.endswith("barrier=—  ts_force_norm=—"), last_line
    assert all(getattr(reaction_path.path, field) is None for field in TS_FIELDS)
    with pytest.raises(ValueError, match="track_ts was off") as raised:
        reaction_path.get_ts()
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
            names = stage["integrator_params"]["loss_names"]
            if "geodesic" in ([names] if isinstance(names, str) else names):
                n_interpolation_stages += 1
                assert stage.get("track_ts") is False, config_path.name
        constructor = config.get("initialization_params", {}).get("track_ts", True)
        assert stages[-1].get("track_ts", constructor) is True, config_path.name
    assert n_interpolation_stages >= 1


def test_ts_loss_columns_andstage_metrics(tmp_path, capsys, cheap_integrator_params):
    """Test 8. With a TS loss the table and the metrics file show its value and
    gradient norm; without one they show "—" and null."""
    reaction_path = mb_popcornn(log_path=str(tmp_path))
    reaction_path.optimize_path(
        mb_stage(
            cheap_integrator_params,
            n_iter=2,
            optimizer={"ts_time_loss": {"names": ["F_mag"]}},
        ),
        mb_stage(cheap_integrator_params, n_iter=2),
    )
    rows = progress_table_rows(capsys.readouterr().out.splitlines())
    assert len(rows) == 4
    for row in rows[:2]:
        assert math.isfinite(float(row["ts_loss"]))
        assert math.isfinite(float(row["ts_grad"]))
    for row in rows[2:]:
        assert [row["ts_loss"], row["ts_grad"]] == ["—", "—"]

    for row in stage_metrics(tmp_path, 0):
        assert isinstance(row["ts_loss"], float)
        assert isinstance(row["ts_grad_norm"], float)
        assert row["ts_loss_skips"] == 0
    for row in stage_metrics(tmp_path, 1):
        assert row["ts_loss"] is None
        assert row["ts_grad_norm"] is None
        assert row["ts_loss_skips"] == 0


def test_skips_warned_once_per_stage_and_counted(
    tmp_path, capsys, cheap_integrator_params
):
    """Test 8. On a path with no TS, each stage with a TS loss logs one
    warning and counts every skip in its metrics file."""
    stage = mb_stage(
        cheap_integrator_params,
        n_iter=2,
        optimizer={"ts_time_loss": {"names": ["F_mag"]}},
    )
    stage["potential_params"]["name"] = "sphere"
    reaction_path = mb_popcornn(images=NO_TS_IMAGES, log_path=str(tmp_path))
    reaction_path.optimize_path(stage, stage)

    screen = capsys.readouterr().out.splitlines()
    assert sum(TS_LOSS_SKIP_WARNING in line for line in screen) == 2
    for stage_idx in (0, 1):
        rows = stage_metrics(tmp_path, stage_idx)
        assert [row["ts_loss_skips"] for row in rows] == [1, 2]
        assert all(row["ts_loss"] is None for row in rows)


def test_metrics_name_each_value(mb_path_cpu):
    """Test 8. ``StepLosses.metrics()`` and ``BasePath.ts_metrics()`` put each
    value under its own metrics name, as a Python float or int that JSON
    accepts, and None where the value is None. The values are distinct and
    exact in float64, so a swapped or misnamed field fails."""

    def scalar(x):
        return torch.tensor(x, dtype=torch.float64)

    bounds = (scalar(0.25), scalar(0.75))
    losses = StepLosses(
        path=scalar(1.0),
        path_grad_norm=scalar(2.0),
        ts_time_loss=TSLossResult(value=scalar(3.0), grad_norm=scalar(4.0)),
        ts_region_loss=TSLossResult(
            value=scalar(5.0), grad_norm=scalar(6.0), bounds=bounds
        ),
    )
    assert losses.metrics() == {
        "loss": 1.0,
        "grad_norm": 2.0,
        "ts_loss": 3.0,
        "ts_grad_norm": 4.0,
        "tsr_loss": 5.0,
        "tsr_grad_norm": 6.0,
        "tsr_t_i": 0.25,
        "tsr_t_f": 0.75,
    }
    # track_loss off: no path or region value; no TS loss.
    untracked = StepLosses(
        path=None,
        path_grad_norm=scalar(2.0),
        ts_region_loss=TSLossResult(value=None, grad_norm=scalar(6.0), bounds=bounds),
    )
    metrics = untracked.metrics()
    assert [
        metrics[key] for key in ("loss", "ts_loss", "ts_grad_norm", "tsr_loss")
    ] == [None] * 4
    assert metrics["tsr_grad_norm"] == 6.0
    json.dumps(metrics)

    step_without_update(mb_path_cpu, ts_integrator(mb_path_cpu.device, True))
    assert mb_path_cpu.ts_time is not None, "the test needs a path with a TS"
    ts_metrics = mb_path_cpu.ts_metrics()
    assert ts_metrics == {
        "barrier": mb_path_cpu.barrier.item(),
        "ts_force_norm": mb_path_cpu.ts_force.norm().item(),
        "ts_time": mb_path_cpu.ts_time.item(),
        "n_peaks": mb_path_cpu.n_peaks,
    }
    assert type(ts_metrics["n_peaks"]) is int
    json.dumps(ts_metrics)
    mb_path_cpu.clear_ts()
    assert mb_path_cpu.ts_metrics() == dict.fromkeys(ts_metrics)
