"""Tests of the schedulers and of the growing-string weight of the path integral.

One mechanism (``popcornn.tools.scheduler``) schedules the learning rate, the
scale of every integrand in the path integral, the TS loss and the TS region
loss, and the parameters of the growing-string weight (``GrowingStringWeight``,
Hegazy et al., arXiv:2611.22272 (2026), Supplementary Note D).

1. Every torch scheduler class drives a ``ScheduledValue`` exactly as it drives
   the learning rate of a real optimizer, and popcornn's ``Anneal`` follows its
   closed form.
2. Bad scheduler settings raise, and settings are never changed.
3. The growing-string weight has its documented values and integral, and the
   path integrator integrates ``w(t) L(t)`` in both gradient modes.
4. ``PathOptimizer`` steps every schedule once per step, and step ``k`` uses
   the values at ``k``: the path scales, the growing-string strength, the TS
   loss (off, then on, as in the paper's example) and the learning rate.
5. The schedules work from a ``Popcornn`` config.
"""

from __future__ import annotations

import copy
import math

import pytest
import torch
from torch.optim import SGD, lr_scheduler

from popcornn.tools.integrand import GrowingStringWeight
from popcornn.tools.scheduler import SCHEDULERS, ScheduledValue, build_scheduler
from tests import (
    CPU,
    REFERENCE_TOL,
    flat_grad,
    gauss_legendre,
    integrand_reference,
    mb_popcornn,
    mb_stage,
    region_loss,
    stage_metrics,
    ts_integrator,
    ts_optimizer,
)

# Settings of every torch scheduler class, by its exact name. The values are
# chosen so that each changes within N_STEPS steps.
TORCH_CASES = {
    "ChainedScheduler": {
        "schedulers": [
            {"name": "StepLR", "step_size": 2, "gamma": 0.5},
            {"name": "ExponentialLR", "gamma": 0.9},
        ]
    },
    # factor 0 raises ZeroDivisionError in torch itself when it ends; inside
    # SequentialLR it is safe (test_ts_loss_off_then_on).
    "ConstantLR": {"factor": 0.25, "total_iters": 3},
    "CosineAnnealingLR": {"T_max": 4},
    "CosineAnnealingWarmRestarts": {"T_0": 3},
    "CyclicLR": {"base_lr": 0.0, "max_lr": 1.0, "step_size_up": 2},
    "ExponentialLR": {"gamma": 0.5},
    "LambdaLR": {"lr_lambda": lambda k: 1 / (k + 1)},
    "LinearLR": {"start_factor": 0.25, "total_iters": 3},
    "MultiplicativeLR": {"lr_lambda": lambda k: 0.5},
    "MultiStepLR": {"milestones": [2, 5], "gamma": 0.1},
    "OneCycleLR": {"max_lr": 1.0, "total_steps": 10},
    "PolynomialLR": {"total_iters": 4, "power": 2.0},
    "SequentialLR": {
        "milestones": [3],
        "schedulers": [
            {"name": "ConstantLR", "factor": 0.0, "total_iters": 3},
            {"name": "ExponentialLR", "gamma": 0.5},
        ],
    },
    "StepLR": {"step_size": 2, "gamma": 0.5},
}
N_STEPS = 9
BASE_VALUE = 0.7

# Limits on the growing-string path integral against the Gauss-Legendre
# reference (test 3): the largest entry of the gradient's difference relative
# to the reference's largest entry, and the loss's relative difference.
# Keyed by envelope and integrate_gradient; (gradient, loss). Each is the
# smallest {1, 2, 5} x 10^k at least 10 times the worst over
# starting_mesh(0..9), float64, rtol=1e-6, measured on two Perlmutter CPUs (a
# login node and a GPU node, 2026-12-01), whose worst differ by up to 4x; the
# larger worst is in the comment. "poly" with order 2 has a corner at the
# midpoint (s^2 with s = 1 - |2t - 1|), which the per-panel split cap
# (max_iter=5) keeps the quadrature from resolving, so its limits are far
# looser.
GROWING_STRING_CASES = {
    "sine": {"envelope": "sine", "strength": 10.0},
    "poly": {"envelope": "poly", "strength": 10.0, "order": 2.0},
    "gauss": {"envelope": "gauss", "strength": 10.0, "variance": 1.0},
    "sine_gauss": {"envelope": "sine_gauss", "strength": 10.0, "variance": 1.0},
}
GROWING_STRING_LIMIT = {
    "sine": {
        True: (1e-10, 1e-13),
        False: (2e-10, 2e-10),
    },  # 8.5e-12 8.4e-15, 2.0e-11 1.9e-11
    "poly": {True: (5e-6, 2e-7), False: (5e-4, 2e-5)},  # 4.2e-7 1.2e-8, 2.0e-5 1.1e-6
    "gauss": {
        True: (5e-10, 5e-14),
        False: (5e-9, 1e-9),
    },  # 2.3e-11 3.1e-15, 3.1e-10 6.0e-11
    "sine_gauss": {
        True: (2e-10, 5e-14),
        False: (5e-8, 1e-8),
    },  # 1.8e-11 4.6e-15, 3.2e-9 7.7e-10
}
# The path integrator's tolerances in test 3: tight, so the quadrature error
# is far below the effects the tests look for.
GROWING_STRING_TOLERANCES = {
    "rtol": 1e-6,
    "atol": 0.0,
    "track_loss": True,
    "loss_rtol": 0.0,
    "loss_atol": 1e-10,
}


def sine_weight(times: torch.Tensor, strength: float) -> torch.Tensor:
    """The "sine" growing-string weight on [0, 1], written independently of
    ``GrowingStringWeight``: there ``e = (1 - cos(pi s))/2`` with
    ``s = 1 - |2t - 1|``, which equals ``(1 - cos(2 pi t))/2``."""
    return 1 / (1 + strength * (1 - torch.cos(2 * math.pi * times)) / 2)


def torch_reference(optimizer, name: str, arguments: dict):
    """The torch scheduler ``name`` built directly, nested ones included."""
    arguments = dict(arguments)
    if "schedulers" in arguments:
        arguments["schedulers"] = [
            torch_reference(
                optimizer,
                inner["name"],
                {k: v for k, v in inner.items() if k != "name"},
            )
            for inner in arguments["schedulers"]
        ]
    return getattr(lr_scheduler, name)(optimizer=optimizer, **arguments)


# ---------------------------------------------------------------------------
# 1. Scheduler classes
# ---------------------------------------------------------------------------


def test_every_scheduler_is_covered():
    """Test 1. ``SCHEDULERS`` is popcornn's ``anneal`` plus every torch class
    of ``TORCH_CASES``, so a new torch class fails here until it is tested."""
    assert set(SCHEDULERS) == {"anneal"} | {name.lower() for name in TORCH_CASES}


@pytest.mark.parametrize("name", list(TORCH_CASES))
def test_scheduled_value_follows_torch(name):
    """Test 1. A ``ScheduledValue`` takes the values the torch scheduler gives
    the learning rate of a real optimizer, exactly, and they change."""
    value = ScheduledValue(BASE_VALUE, {"name": name, **TORCH_CASES[name]})
    optimizer = SGD([torch.zeros(1, requires_grad=True)], lr=BASE_VALUE)
    reference = torch_reference(optimizer, name, TORCH_CASES[name])
    got, expected = [], []
    for _ in range(N_STEPS):
        got.append(value.value)
        expected.append(optimizer.param_groups[0]["lr"])
        value.step()
        optimizer.step()
        reference.step()
    assert got == expected
    assert len(set(got)) > 1, "the case must change the value"


@pytest.mark.parametrize(
    ("start", "settings", "expected"),
    [
        (
            0.0,
            {"end_value": 1.0, "total_iters": 4},
            [0.0, 0.25, 0.5, 0.75, 1.0, 1.0, 1.0],
        ),
        (
            1000.0,
            {"end_value": 0.0, "total_iters": 4, "shape": "cosine"},
            # 500 (1 + cos(k pi / 4)) for k <= 4.
            [1000.0, 500 * (1 + 0.5**0.5), 500.0, 500 * (1 - 0.5**0.5), 0.0, 0.0, 0.0],
        ),
        (-2.0, {"end_value": 2.0, "total_iters": 1}, [-2.0, 2.0, 2.0]),
    ],
    ids=["linear-up-from-0", "cosine-down", "one-step-from-negative"],
)
def test_anneal_closed_form(start, settings, expected):
    """Test 1. ``Anneal`` goes from the starting value to ``end_value`` in
    ``total_iters`` steps, then holds; to rounding."""
    value = ScheduledValue(start, {"name": "anneal", **settings})
    got = []
    for _ in expected:
        got.append(value.value)
        value.step()
    assert got == pytest.approx(expected, rel=REFERENCE_TOL[torch.float64], abs=1e-12)


def test_constant_scheduled_value():
    """Test 1. Without a scheduler the value never changes, negative included."""
    value = ScheduledValue(-1.5)
    for _ in range(3):
        value.step()
    assert value.value == -1.5


# ---------------------------------------------------------------------------
# 2. Settings
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("settings", "error", "match"),
    [
        (["anneal"], TypeError, "must be a dict with a str 'name'"),
        ({"T_max": 4}, TypeError, "must be a dict with a str 'name'"),
        ({"name": "nope"}, ValueError, "Unknown scheduler 'nope'"),
        ({"name": "ReduceLROnPlateau"}, ValueError, "Unknown scheduler"),
        ({"name": "steplr", "step": 2}, TypeError, "unexpected keyword"),
        (
            {"name": "anneal", "end_value": math.nan, "total_iters": 2},
            ValueError,
            "end_value",
        ),
        (
            {"name": "anneal", "end_value": 0.0, "total_iters": 0},
            ValueError,
            "total_iters",
        ),
        (
            {"name": "anneal", "end_value": 0.0, "total_iters": 2.0},
            ValueError,
            "total_iters",
        ),
        (
            {"name": "anneal", "end_value": 0.0, "total_iters": True},
            ValueError,
            "total_iters",
        ),
        (
            {"name": "anneal", "end_value": 0.0, "total_iters": 2, "shape": "exp"},
            ValueError,
            "shape",
        ),
        (
            {"name": "sequentiallr", "milestones": [1], "schedulers": [{"name": "x"}]},
            ValueError,
            "Unknown scheduler 'x'",
        ),
        (
            {"name": "chainedscheduler", "schedulers": {"name": "steplr"}},
            TypeError,
            "schedulers must be a list",
        ),
        *(
            (
                {
                    "name": "sequentiallr",
                    "milestones": [1],
                    "schedulers": [
                        {"name": "exponentiallr", "gamma": 0.5},
                        {"name": inner, **TORCH_CASES[inner]},
                    ],
                },
                ValueError,
                f"cannot hold {inner} at position 1",
            )
            for inner in ("SequentialLR", "ChainedScheduler")
        ),
        (
            {
                "name": "chainedscheduler",
                "schedulers": [
                    {"name": "steplr", "step_size": 1},
                    {"name": "anneal", "end_value": 0.0, "total_iters": 2},
                ],
            },
            ValueError,
            "cannot hold Anneal at position 1",
        ),
    ],
)
def test_bad_scheduler_settings_raise(settings, error, match):
    """Test 2. Each raises when it is built. Without the checks in
    ``build_scheduler``, a later ``SequentialLR`` or ``ChainedScheduler`` in
    a ``SequentialLR`` raised ``TypeError`` only at its milestone, mid-stage,
    and ``Anneal`` in a ``ChainedScheduler`` undid the other schedulers."""
    with pytest.raises(error, match=match):
        ScheduledValue(1.0, settings)


@pytest.mark.parametrize("value", [math.nan, math.inf])
def test_scheduled_value_must_be_finite(value):
    """Test 2."""
    with pytest.raises(ValueError, match="must be finite"):
        ScheduledValue(value)


def test_settings_are_not_changed():
    """Test 2. Building a scheduler leaves its settings, nested ones included,
    unchanged, so one config builds every stage's schedulers."""
    settings = {"name": "SequentialLR", **TORCH_CASES["SequentialLR"]}
    before = copy.deepcopy(settings)
    for _ in range(2):
        optimizer = SGD([torch.zeros(1, requires_grad=True)], lr=1.0)
        build_scheduler(optimizer, settings)
    assert settings == before


# ---------------------------------------------------------------------------
# 3. The growing-string weight
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case", list(GROWING_STRING_CASES))
def test_growing_string_weight_values(case):
    """Test 3. On bounds other than [0, 1]: w = 1 at the bounds, 1/(1 + lambda)
    at their midpoint, symmetric about it, and in (1/(1 + lambda), 1] between;
    strength 0 weights every time by 1."""
    t_init = torch.tensor([0.2], dtype=torch.float64)
    t_final = torch.tensor([0.9], dtype=torch.float64)
    weight = GrowingStringWeight(**GROWING_STRING_CASES[case])
    strength = GROWING_STRING_CASES[case]["strength"]
    times = torch.linspace(0.2, 0.9, 15, dtype=torch.float64)[:, None]
    w = weight(times, t_init, t_final)
    tol = REFERENCE_TOL[torch.float64]
    assert w.shape == (15, 1)
    assert w[[0, -1], 0].tolist() == pytest.approx([1.0, 1.0], abs=tol)
    assert w[7, 0].item() == pytest.approx(1 / (1 + strength), rel=tol)
    assert torch.allclose(w, w.flip(0), rtol=tol, atol=0)
    assert bool((w >= 1 / (1 + strength) - tol).all() and (w <= 1 + tol).all())
    flat = GrowingStringWeight(**{**GROWING_STRING_CASES[case], "strength": 0.0})
    assert torch.equal(flat(times, t_init, t_final), torch.ones_like(times))


@pytest.mark.parametrize(
    ("case", "s", "envelope"),
    [
        ("sine", 0.5, 0.5),  # (1 - cos(pi/2))/2
        ("poly", 0.5, 0.25),  # 0.5**2
        ("gauss", 0.5, math.exp(-4.0) - 0.5 * math.exp(-16.0)),  # sigma = 1
    ],
)
def test_growing_string_envelope_at_quarter_time(case, s, envelope):
    """Test 3. At t = 1/4 on [0, 1], s = 1/2 and w = 1/(1 + lambda e(1/2))."""
    weight = GrowingStringWeight(**GROWING_STRING_CASES[case])
    t = torch.tensor([[0.25]], dtype=torch.float64)
    w = weight(
        t, torch.zeros(1, dtype=torch.float64), torch.ones(1, dtype=torch.float64)
    )
    w = w.item()
    assert w == pytest.approx(
        1 / (1 + 10.0 * envelope), rel=REFERENCE_TOL[torch.float64]
    )


@pytest.mark.parametrize("bounds", [(0.2, 0.9), (0.3, 0.8)])
def test_poly_weight_is_one_at_the_bounds(bounds):
    """Test 3. On these bounds, s rounds to just below 0 at t_init; a
    non-integer order must still give w = 1 there, not NaN."""
    t_init, t_final = (torch.tensor([b], dtype=torch.float64) for b in bounds)
    weight = GrowingStringWeight("poly", 10.0, order=1.5)
    times = torch.tensor([[bounds[0]], [bounds[1]]], dtype=torch.float64)
    assert weight(times, t_init, t_final).flatten().tolist() == [1.0, 1.0]


@pytest.mark.parametrize("strength", [0.0, 1.0, 10.0, 1000.0])
def test_sine_weight_integral_closed_form(mb_path_cpu, strength):
    """Test 3. With the "sine" envelope on [0, 1], e = (1 - cos 2 pi t)/2 and

        int_0^1 dt / (a - b cos 2 pi t) = 1 / sqrt(a^2 - b^2),  a > |b|,

    with a = 1 + lambda/2, b = lambda/2, so the integral of w is
    1/sqrt(1 + lambda). Gauss-Legendre of the weight matches it (measured
    worst 8.6e-14 relative, at lambda = 1000, 2026-12-01; limit 1e-12)."""
    times, gl = gauss_legendre([0.0, 0.5, 1.0], mb_path_cpu)
    w = GrowingStringWeight("sine", strength)(times, torch.zeros(1), torch.ones(1))
    exact = (1 + strength) ** -0.5
    assert abs((gl * w[:, 0]).sum().item() - exact) <= 1e-12 * exact


@pytest.mark.parametrize("integrate_gradient", [True, False])
@pytest.mark.parametrize("case", list(GROWING_STRING_CASES))
def test_growing_string_path_integral(mb_path_cpu, case, integrate_gradient):
    """Test 3. The path integrator's gradient and loss are those of
    int_0^1 w(t) E(t) dt, against Gauss-Legendre split at the midpoint."""
    path = mb_path_cpu
    gs = GROWING_STRING_CASES[case]
    integrator = ts_integrator(
        CPU,
        integrate_gradient,
        path_integrand_names=["E"],
        growing_string=gs,
        track_ts=False,
        **GROWING_STRING_TOLERANCES,
    )
    loss = integrator.integrate_path(path).loss
    times, gl = gauss_legendre([0.0, 0.5, 1.0], path)
    w = GrowingStringWeight(**gs)(times, torch.zeros(1), torch.ones(1))[:, 0]
    ref_loss, ref_grad = integrand_reference(path, ["E"], [1.0], times, gl * w)
    grad_limit, loss_limit = GROWING_STRING_LIMIT[case][integrate_gradient]
    grad = flat_grad(path)
    assert (grad - ref_grad).abs().max() <= grad_limit * ref_grad.abs().max()
    assert abs(loss.item() - ref_loss.item()) <= loss_limit * abs(ref_loss.item())


@pytest.mark.parametrize(
    ("settings", "match"),
    [
        ({"envelope": "butter", "strength": 1.0}, "envelope must be one of"),
        ({"envelope": "sine", "strength": 1.0, "order": 2.0}, "does not use order"),
        ({"envelope": "gauss", "strength": 1.0}, "needs variance"),
        (
            {"envelope": "poly", "strength": 1.0, "variance": 1.0},
            "does not use variance",
        ),
        ({"envelope": "sine", "strength": -1.0}, "strength must be >= 0"),
        ({"envelope": "poly", "strength": 1.0, "order": 0.0}, "order must be > 0"),
        (
            {"envelope": "gauss", "strength": 1.0, "variance": -1.0},
            "variance must be > 0",
        ),
        (
            {
                "envelope": "sine",
                "strength": 1.0,
                "schedulers": {"order": {"name": "anneal"}},
            },
            "not parameters of the 'sine' envelope",
        ),
    ],
)
def test_bad_growing_string_settings_raise(settings, match):
    """Test 3. Bad settings raise when the integrator is built."""
    with pytest.raises(ValueError, match=match):
        ts_integrator(CPU, True, growing_string=settings)


def test_scheduled_strength_below_zero_raises():
    """Test 3. A schedule that takes the strength below 0 raises when the
    weight is next evaluated, instead of weighting by a negative number."""
    weight = GrowingStringWeight(
        "sine",
        1.0,
        schedulers={
            "strength": {"name": "anneal", "end_value": -1.0, "total_iters": 1}
        },
    )
    weight.settings["strength"].step()
    with pytest.raises(ValueError, match=r"strength must be >= 0; it is -1\.0"):
        weight(torch.zeros(1, 1), torch.zeros(1), torch.ones(1))


# ---------------------------------------------------------------------------
# 4. PathOptimizer steps every schedule
# ---------------------------------------------------------------------------


def test_path_schedules_reach_the_integral(mb_path_cpu):
    """Test 4. Step k integrates scale_k * w_k(t) E(t), with the path scale
    and the growing-string strength each at their value at step k."""
    path = mb_path_cpu
    integrator = ts_integrator(
        CPU,
        False,  # the loss comes with the gradient
        path_integrand_names=["E"],
        path_integrand_schedulers={
            "E": {"name": "anneal", "end_value": 0.5, "total_iters": 2}
        },
        growing_string={
            "envelope": "sine",
            "strength": 10.0,
            "schedulers": {
                "strength": {"name": "anneal", "end_value": 0.0, "total_iters": 2}
            },
        },
        track_ts=False,
        **GROWING_STRING_TOLERANCES,
    )
    optimizer = ts_optimizer(path, integrator, track_ts=False)
    times, gl = gauss_legendre([0.0, 0.5, 1.0], path)
    for scale, strength in [(1.0, 10.0), (0.75, 5.0), (0.5, 0.0), (0.5, 0.0)]:
        losses = optimizer.optimization_step(path, update_path=False)
        weights = gl * sine_weight(times[:, 0], strength)
        reference, _ = integrand_reference(path, ["E"], [scale], times, weights)
        # The same quadrature of a sine-weighted E as test 3's; measured worst
        # here 1.4e-11 over starting_mesh(0..9) (GPU-node CPU, 2026-12-01).
        limit = GROWING_STRING_LIMIT["sine"][False][1]
        assert abs(losses.path.item() - reference.item()) <= limit * abs(
            reference.item()
        )


def test_ts_loss_off_then_on(mb_path_cpu):
    """Test 4. The paper's example (Supplementary Note D): the TS loss is off
    for the first steps, then on. Off steps report no TS loss; on steps report
    the loss at that step's weight, at that step's TS."""
    path = mb_path_cpu
    schedule = {
        "name": "SequentialLR",
        "milestones": [2],
        "schedulers": [
            {"name": "ConstantLR", "factor": 0.0, "total_iters": 2},
            {"name": "anneal", "end_value": 0.5, "total_iters": 2},
        ],
    }
    optimizer = ts_optimizer(
        path,
        ts_time_loss={
            "names": ["F_mag"],
            "scales": [2.0],
            "schedulers": {"F_mag": schedule},
        },
    )
    for weight in [0.0, 0.0, 2.0, 1.25, 0.5, 0.5]:
        losses = optimizer.optimization_step(path, update_path=False)
        if weight == 0.0:
            assert losses.ts_time_loss is None
            continue
        reference, _ = integrand_reference(path, ["F_mag"], [weight])
        assert losses.ts_time_loss.value.item() == pytest.approx(
            reference.item(), rel=REFERENCE_TOL[torch.float64]
        )


def test_every_schedule_steps_once_per_step(mb_path_cpu, cheap_integrator_params):
    """Test 4. One step advances the learning rate and every scheduled value
    by one: the path scale, the growing-string strength and both TS losses'
    scales."""
    anneal = {"name": "anneal", "end_value": 0.0, "total_iters": 4}
    integrator = ts_integrator(
        CPU,
        False,
        path_integrand_schedulers={"pvre": anneal},
        growing_string={
            "envelope": "sine",
            "strength": 8.0,
            "schedulers": {"strength": anneal},
        },
        **cheap_integrator_params,
    )
    optimizer = ts_optimizer(
        mb_path_cpu,
        integrator,
        lr_scheduler=anneal,
        ts_time_loss={"names": ["F_mag"], "schedulers": {"F_mag": anneal}},
        **region_loss("fixed", ["E"], [4.0], schedulers={"E": anneal}),
    )
    values = {
        "lr": lambda: optimizer.optimizer.param_groups[0]["lr"],
        "pvre": lambda: integrator.terms[0].scale.value,
        "strength": lambda: integrator.growing_string.settings["strength"].value,
        "ts_time_loss": lambda: optimizer.ts_time_loss.terms[0].scale.value,
        "ts_region_loss": lambda: optimizer.ts_region_loss.terms[0].scale.value,
    }
    starts = {
        "lr": 1e-3,
        "pvre": 1.0,
        "strength": 8.0,
        "ts_time_loss": 1.0,
        "ts_region_loss": 4.0,
    }
    for k in range(3):
        for name, value in values.items():
            assert value() == pytest.approx(
                starts[name] * (1 - k / 4), rel=REFERENCE_TOL[torch.float64]
            ), (name, k)
        optimizer.optimization_step(mb_path_cpu, update_path=False)
    assert len(optimizer.scheduled_values) == 4


# ---------------------------------------------------------------------------
# 5. Through Popcornn
# ---------------------------------------------------------------------------


def test_schedules_from_a_config(cheap_integrator_params, tmp_path):
    """Test 5. A config with every kind of schedule runs, and one stage dict
    used twice restarts its schedules (the dict is not changed): the second
    stage's learning rates are the first's."""
    anneal = {"name": "anneal", "end_value": 0.0, "total_iters": 2}
    stage = mb_stage(
        {
            **cheap_integrator_params,
            "path_integrand_schedulers": {"pvre": anneal},
            "growing_string": {
                "envelope": "sine",
                "strength": 10.0,
                "schedulers": {"strength": anneal},
            },
        },
        n_iter=2,
        optimizer={
            "lr_scheduler": {"name": "CosineAnnealingLR", "T_max": 2},
            "ts_time_loss": {"names": ["F_mag"], "schedulers": {"F_mag": anneal}},
        },
    )
    schedules = (stage["integrator_params"], stage["optimizer_params"])
    keys = (
        "path_integrand_schedulers",
        "growing_string",
        "lr_scheduler",
        "ts_time_loss",
    )
    before = {key: copy.deepcopy(d[key]) for d in schedules for key in keys if key in d}
    mb_popcornn(quiet=True, log_path=str(tmp_path)).optimize_path(stage, stage)
    assert {key: d[key] for d in schedules for key in keys if key in d} == before
    # CosineAnnealingLR with T_max 2 from 1e-3: 1e-3, then 5e-4, in each stage.
    for stage_idx in (0, 1):
        lrs = [row["lr"] for row in stage_metrics(tmp_path, stage_idx)]
        assert lrs == pytest.approx([1e-3, 5e-4], rel=REFERENCE_TOL[torch.float64])
