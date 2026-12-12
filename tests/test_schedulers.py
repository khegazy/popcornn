"""Tests of the schedulers and of the integration envelope of the path integral.

One mechanism (``popcornn.tools.scheduler``) schedules the learning rate, the
scale of every integrand in the path integral, the TS loss and the TS region
loss, and the parameters of the integration envelope (``IntegrationEnvelope``,
Hegazy et al., arXiv:2611.22272 (2026), Supplementary Note D).

Tests marked "old" remake, for the current code, the scheduler and
time-weighted-loss tests of popcornn before 0.2.0.

1. Every torch scheduler class, with every argument read from a YAML file,
   drives a ``ScheduledValue`` exactly as it drives the learning rate of a real
   optimizer; popcornn's ``Anneal`` follows its closed form; ``Anneal`` and
   torch reproduce the removed ``linear`` and ``cosine`` schedulers (old); and
   ``finish_step`` is the step from which each value stops changing.
2. Bad scheduler settings raise, settings are never changed, and a
   user-defined scheduler can be registered and used by name.
3. The integration envelope has its documented values and integral, the path
   integrator integrates ``w(t) L(t)`` in both gradient modes, and a
   user-defined envelope can be registered and used by name.
4. ``PathOptimizer`` steps every schedule once per step, and step ``k`` uses
   the values at ``k``: the path scales (also two terms ramped in opposite
   directions on Wolfe-Schlegel and Morse; old), the envelope strength,
   the TS loss (off, then on, as in the paper's example) and the learning
   rate. The convergence check starts once the schedules have settled, or at
   ``start_threshold_after``.
5. The schedules work from a ``Popcornn`` config, the metrics file logs every
   scheduled value, and every integration envelope runs on Wolfe-Schlegel
   and Morse (old).
6. Runs with two scheduled terms reproduce their stored trajectories (old,
   with new benchmarks).
"""

from __future__ import annotations

import copy
import inspect
import json
import logging
import math
from pathlib import Path

import pytest
import torch
from torch.optim import SGD, lr_scheduler

from popcornn.tools import integrand as integrand_module
from popcornn.tools import scheduler as scheduler_module
from popcornn.tools.configs import import_run_config
from popcornn.tools.integrand import IntegrationEnvelope, register_integration_envelope
from popcornn.tools.scheduler import (
    BUILTIN_SCHEDULERS,
    ScheduledValue,
    _finish_step,
    build_scheduler,
    register_scheduler,
)
from tests import (
    CPU,
    IMAGES_DIR,
    REFERENCE_TOL,
    cheap_integrator_settings,
    flat_grad,
    gauss_legendre,
    integrand_reference,
    make_path,
    mb_popcornn,
    mb_stage,
    progress_table_rows,
    region_loss,
    stage_metrics,
    ts_integrator,
    ts_optimizer,
)

# Settings of every torch scheduler class, by its exact name: those YAML can
# hold, read from a config file with popcornn's loader, and the two whose one
# argument is a Python function. The values are chosen so that each changes
# within N_STEPS steps.
TORCH_CASES = import_run_config(
    Path(__file__).parent / "configs" / "scheduler_arguments.yaml"
) | {
    "LambdaLR": {"lr_lambda": lambda k: 1 / (k + 1)},
    "MultiplicativeLR": {"lr_lambda": lambda k: 0.5},
}
# Constructor arguments the YAML cases leave out: those popcornn supplies or
# that resume a run (optimizer, last_epoch), Python functions (lr_lambda of
# the two Python cases, scale_fn of CyclicLR), and OneCycleLR's alternative to
# total_steps (epochs times steps_per_epoch, which cannot be given with it).
UNCONFIGURED_ARGUMENTS = {
    "self",
    "optimizer",
    "last_epoch",
    "lr_lambda",
    "scale_fn",
    "epochs",
    "steps_per_epoch",
}
N_STEPS = 9
BASE_VALUE = 0.7

# Limits on the enveloped path integral against the Gauss-Legendre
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
ENVELOPE_CASES = {
    "sine": {"name": "sine", "strength": 10.0},
    "poly": {"name": "poly", "strength": 10.0, "order": 2.0},
    "gauss": {"name": "gauss", "strength": 10.0, "variance": 1.0},
    "sine_gauss": {"name": "sine_gauss", "strength": 10.0, "variance": 1.0},
}
ENVELOPE_LIMIT = {
    "sine": {
        True: (1e-10, 1e-13),
        False: (2e-10, 2e-10),
    },  # 8.5e-12 8.4e-15, 2.0e-11 1.9e-11
    "poly": {True: (5e-6, 2e-7), False: (5e-4, 2e-5)},  # 4.2e-7 1.2e-8, 2.01e-5 1.1e-6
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
ENVELOPE_TOLERANCES = {
    "rtol": 1e-6,
    "atol": 0.0,
    "track_loss": True,
    "loss_rtol": 0.0,
    "loss_atol": 1e-10,
}


def sine_weight(times: torch.Tensor, strength: float) -> torch.Tensor:
    """The "sine" integration envelope on [0, 1], written independently of
    ``IntegrationEnvelope``: there ``e = (1 - cos(pi s))/2`` with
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
    """Test 1. The built-in schedulers are popcornn's ``anneal`` plus every
    torch class of ``TORCH_CASES``, so a new torch class fails here until it
    is tested."""
    expected = {"anneal"} | {name.lower() for name in TORCH_CASES}
    assert expected == BUILTIN_SCHEDULERS


@pytest.mark.parametrize("name", list(TORCH_CASES))
def test_every_argument_can_be_configured(name):
    """Test 1. Each case gives every argument of its class's constructor
    except ``UNCONFIGURED_ARGUMENTS``, so ``test_scheduled_value_follows_torch``
    shows that each argument, read from YAML, reaches the class. Numbers
    written like ``1e-2`` arrive as floats."""
    parameters = set(inspect.signature(getattr(lr_scheduler, name)).parameters)
    configured = set(TORCH_CASES[name]) - UNCONFIGURED_ARGUMENTS
    assert configured == parameters - UNCONFIGURED_ARGUMENTS
    for key in ("eta_min", "final_div_factor"):
        if key in TORCH_CASES[name]:
            assert isinstance(TORCH_CASES[name][key], float), key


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


# The removed schedulers' last_step N, the steps to compare (past N - 1, where
# they held their end value), and (start, end) values.
REMOVED_LAST_STEP = 100
REMOVED_STEPS = 130


@pytest.mark.parametrize(("start", "end"), [(1.0, 0.0), (0.0, 1.0), (0.5, 2.0)])
def test_removed_linear_and_cosine_schedulers(start, end):
    """Test 1 (old).
    The removed ``linear`` and ``cosine`` went from ``start`` to ``end`` in
    N - 1 steps, then held ``end``:

        linear_k = s + (e - s) min(k, N - 1)/(N - 1),
        cosine_k = e - (e - s)(1 + cos(pi min(k, N - 1)/(N - 1)))/2.

    ``anneal`` reproduces both at every step. torch's ``CosineAnnealingLR``
    reproduces ``cosine`` up to step N - 1 (then rises again), and torch's
    ``LinearLR`` reproduces ``linear`` at every step when s > 0 (from the
    configured value max(s, e)) and rejects s = 0. All to rounding (measured
    worst 1.8e-15, 2026-12-01)."""
    n = REMOVED_LAST_STEP

    def linear(k):
        return start + (end - start) * min(k, n - 1) / (n - 1)

    def cosine(k):
        return (
            end - (end - start) * (1 + math.cos(math.pi * min(k, n - 1) / (n - 1))) / 2
        )

    def run(value, settings):
        scheduled = ScheduledValue(value, settings)
        values = []
        for _ in range(REMOVED_STEPS):
            values.append(scheduled.value)
            scheduled.step()
        return values

    tol = {"rel": REFERENCE_TOL[torch.float64], "abs": 1e-12}
    anneal = {"name": "anneal", "end_value": end, "total_iters": n - 1}
    steps = range(REMOVED_STEPS)
    assert run(start, anneal) == pytest.approx([linear(k) for k in steps], **tol)
    assert run(start, {**anneal, "shape": "cosine"}) == pytest.approx(
        [cosine(k) for k in steps], **tol
    )
    torch_cosine = run(
        start, {"name": "CosineAnnealingLR", "T_max": n - 1, "eta_min": end}
    )
    assert torch_cosine[:n] == pytest.approx([cosine(k) for k in range(n)], **tol)
    top = max(start, end)
    torch_linear = {
        "name": "LinearLR",
        "start_factor": start / top,
        "end_factor": end / top,
        "total_iters": n - 1,
    }
    if start == 0:
        with pytest.raises(ValueError, match="Starting multiplicative factor"):
            run(top, torch_linear)
    else:
        assert run(top, torch_linear) == pytest.approx(
            [linear(k) for k in steps], **tol
        )


def test_constant_scheduled_value():
    """Test 1. Without a scheduler the value never changes, negative included."""
    value = ScheduledValue(-1.5)
    for _ in range(3):
        value.step()
    assert value.value == -1.5


# Scheduler settings and the step from which each value stops changing.
FINISH_CASES = [
    ({"name": "anneal", "end_value": 0.0, "total_iters": 7}, 7),
    ({"name": "constantlr"}, 5),  # torch's default total_iters
    ({"name": "LinearLR", "total_iters": 3}, 3),
    ({"name": "polynomiallr", "total_iters": 4}, 4),
    ({"name": "multisteplr", "milestones": [2, 9]}, 9),
    ({"name": "onecyclelr", "max_lr": 1.0, "total_steps": 10}, 9),
    ({"name": "onecyclelr", "max_lr": 1.0, "epochs": 2, "steps_per_epoch": 5}, 9),
    (
        {
            "name": "sequentiallr",
            "milestones": [4],
            "schedulers": [
                {"name": "constantlr", "factor": 1.0, "total_iters": 1},
                {"name": "anneal", "end_value": 0.1, "total_iters": 5},
            ],
        },
        9,
    ),
    (
        {
            "name": "chainedscheduler",
            "schedulers": [
                {"name": "multisteplr", "milestones": [5]},
                {"name": "linearlr", "total_iters": 3},
            ],
        },
        5,
    ),
    (
        {
            "name": "sequentiallr",
            "milestones": [],
            "schedulers": [{"name": "linearlr", "total_iters": 3}],
        },
        3,
    ),
    ({"name": "sequentiallr", **TORCH_CASES["SequentialLR"]}, None),
    ({"name": "cosineannealinglr", "T_max": 4}, None),
    ({"name": "cosineannealingwarmrestarts", "T_0": 3}, None),
    ({"name": "cycliclr", "base_lr": 0.0, "max_lr": 1.0}, None),
    ({"name": "steplr", "step_size": 2}, None),
    ({"name": "exponentiallr", "gamma": 0.5}, None),
    ({"name": "lambdalr", "lr_lambda": lambda k: 1.0}, None),
]


@pytest.mark.parametrize(
    ("settings", "expected"), FINISH_CASES, ids=[c[0]["name"] for c in FINISH_CASES]
)
def test_finish_step(settings, expected):
    """Test 1. ``finish_step`` is the step from which the value never changes
    again, and the value changes just before it; ``ScheduledValue`` stops
    stepping there, so ``onecyclelr`` holds its last value instead of raising
    past ``total_steps``. None for schedules that never settle (periodic or
    unbounded) or that popcornn cannot read (a Python function)."""
    assert _finish_step(settings) == expected
    value = ScheduledValue(1.0, settings)
    assert value.finish_step == expected
    if expected is None:
        return
    values = []
    for _ in range(expected + 20):
        values.append(value.value)
        value.step()
    assert len(set(values[expected:])) == 1
    assert values[expected - 1] != values[expected]


def test_constant_value_finishes_at_once():
    """Test 1. A value without a scheduler has settled from step 0."""
    assert ScheduledValue(3.0).finish_step == 0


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
        *(
            (
                {
                    "name": "chainedscheduler",
                    "schedulers": [
                        {"name": "steplr", "step_size": 1},
                        {"name": inner, **arguments},
                    ],
                },
                ValueError,
                f"cannot hold {inner} at position 1",
            )
            for inner, arguments in (
                ("Anneal", {"end_value": 0.0, "total_iters": 2}),
                *(
                    (inner, TORCH_CASES[inner])
                    for inner in (
                        "OneCycleLR",
                        "CyclicLR",
                        "CosineAnnealingWarmRestarts",
                        "LambdaLR",
                    )
                ),
            )
        ),
    ],
)
def test_bad_scheduler_settings_raise(settings, error, match):
    """Test 2. Each raises when it is built. Without the checks in
    ``build_scheduler``, a later ``SequentialLR`` or ``ChainedScheduler`` in
    a ``SequentialLR`` raised ``TypeError`` only at its milestone, mid-stage,
    and a scheduler that sets the value outright (``Anneal``, ``OneCycleLR``,
    ``CyclicLR``, ``CosineAnnealingWarmRestarts``, ``LambdaLR``) in a
    ``ChainedScheduler`` undid the other schedulers; ``OneCycleLR`` raised
    once they outlasted its ``total_steps``."""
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


class ExponentialRamp(lr_scheduler.LRScheduler):
    """The custom scheduler of the docs ("Custom schedulers"): from the
    configured value toward ``target``, closing a fraction ``rate`` per step."""

    def __init__(self, optimizer, target, rate):
        self.target, self.rate = target, rate
        super().__init__(optimizer)

    def get_lr(self):
        remaining = (1 - self.rate) ** self.last_epoch
        return [self.target + (b - self.target) * remaining for b in self.base_lrs]


@pytest.fixture
def scheduler_registry():
    """Undo the test's registrations, so no test sees another's schedulers."""
    saved = dict(scheduler_module.SCHEDULERS)
    yield
    scheduler_module.SCHEDULERS.clear()
    scheduler_module.SCHEDULERS.update(saved)


def test_registered_scheduler_is_used_by_name(
    scheduler_registry, mb_path_cpu, cheap_integrator_params
):
    """Test 2. A registered scheduler works by name, matched
    case-insensitively, with its own arguments, on a path scale."""
    register_scheduler("exponential_ramp", ExponentialRamp)
    integrator = ts_integrator(
        CPU,
        False,
        path_integrand_schedulers={
            "pvre": {"name": "Exponential_Ramp", "target": 0.2, "rate": 0.5}
        },
        **cheap_integrator_params,
    )
    optimizer = ts_optimizer(mb_path_cpu, integrator, track_ts=False)
    values = []
    for _ in range(4):
        values.append(optimizer.scheduled_values["path_scale_pvre"].value)
        optimizer.optimization_step(update_path=False)
    # 0.2 + 0.8 * 0.5**k
    assert values == pytest.approx(
        [1.0, 0.6, 0.4, 0.3], rel=REFERENCE_TOL[torch.float64]
    )


@pytest.mark.parametrize(
    ("name", "cls", "error", "match"),
    [
        ("anneal", ExponentialRamp, ValueError, "built-in scheduler's name"),
        ("StepLR", ExponentialRamp, ValueError, "built-in scheduler's name"),
        (3, ExponentialRamp, TypeError, "name must be a str"),
        ("mine", "ExponentialRamp", TypeError, "subclass"),
        ("mine", SGD, TypeError, "subclass"),
        ("mine", lr_scheduler.ReduceLROnPlateau, TypeError, "not ReduceLROnPlateau"),
    ],
    ids=["anneal", "torch-name", "name-not-str", "a-str", "not-a-scheduler", "plateau"],
)
def test_bad_registration_raises(scheduler_registry, name, cls, error, match):
    """Test 2."""
    with pytest.raises(error, match=match):
        register_scheduler(name, cls)


def test_registering_again_warns(scheduler_registry, caplog):
    """Test 2. Registering a user name again replaces it, with a warning."""
    register_scheduler("ramp", ExponentialRamp)
    register_scheduler("ramp", scheduler_module.Anneal)
    assert scheduler_module.SCHEDULERS["ramp"] is scheduler_module.Anneal
    assert caplog.record_tuples == [
        (
            "popcornn.tools.scheduler",
            logging.WARNING,
            "register_scheduler: 'ramp' named ExponentialRamp; it now names Anneal.",
        )
    ]


# ---------------------------------------------------------------------------
# 3. The integration envelope
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case", list(ENVELOPE_CASES))
def test_integration_envelope_weight_values(case):
    """Test 3. On bounds other than [0, 1]: w = 1 at the bounds, 1/(1 + lambda)
    at their midpoint, symmetric about it, and in (1/(1 + lambda), 1] between;
    strength 0 weights every time by 1."""
    t_init = torch.tensor([0.2], dtype=torch.float64)
    t_final = torch.tensor([0.9], dtype=torch.float64)
    weight = IntegrationEnvelope(**ENVELOPE_CASES[case])
    strength = ENVELOPE_CASES[case]["strength"]
    times = torch.linspace(0.2, 0.9, 15, dtype=torch.float64)[:, None]
    w = weight(times, t_init, t_final)
    tol = REFERENCE_TOL[torch.float64]
    assert w.shape == (15, 1)
    assert w[[0, -1], 0].tolist() == pytest.approx([1.0, 1.0], abs=tol)
    assert w[7, 0].item() == pytest.approx(1 / (1 + strength), rel=tol)
    assert torch.allclose(w, w.flip(0), rtol=tol, atol=0)
    assert bool((w >= 1 / (1 + strength) - tol).all() and (w <= 1 + tol).all())
    flat = IntegrationEnvelope(**{**ENVELOPE_CASES[case], "strength": 0.0})
    assert torch.equal(flat(times, t_init, t_final), torch.ones_like(times))


@pytest.mark.parametrize(
    ("case", "s", "envelope"),
    [
        ("sine", 0.5, 0.5),  # (1 - cos(pi/2))/2
        ("poly", 0.5, 0.25),  # 0.5**2
        ("gauss", 0.5, math.exp(-4.0) - 0.5 * math.exp(-16.0)),  # sigma = 1
    ],
)
def test_envelope_at_quarter_time(case, s, envelope):
    """Test 3. At t = 1/4 on [0, 1], s = 1/2 and w = 1/(1 + lambda e(1/2))."""
    weight = IntegrationEnvelope(**ENVELOPE_CASES[case])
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
    weight = IntegrationEnvelope("poly", 10.0, order=1.5)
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
    w = IntegrationEnvelope("sine", strength)(times, torch.zeros(1), torch.ones(1))
    exact = (1 + strength) ** -0.5
    assert abs((gl * w[:, 0]).sum().item() - exact) <= 1e-12 * exact


@pytest.mark.parametrize("integrate_gradient", [True, False])
@pytest.mark.parametrize("case", list(ENVELOPE_CASES))
def test_integration_envelope_path_integral(mb_path_cpu, case, integrate_gradient):
    """Test 3. The path integrator's gradient and loss are those of
    int_0^1 w(t) E(t) dt, against Gauss-Legendre split at the midpoint."""
    path = mb_path_cpu
    envelope_settings = ENVELOPE_CASES[case]
    integrator = ts_integrator(
        CPU,
        integrate_gradient,
        path_integrand_names=["E"],
        integration_envelope=envelope_settings,
        track_ts=False,
        **ENVELOPE_TOLERANCES,
    )
    loss = integrator.integrate_path(path).loss
    times, gl = gauss_legendre([0.0, 0.5, 1.0], path)
    w = IntegrationEnvelope(**envelope_settings)(times, torch.zeros(1), torch.ones(1))[
        :, 0
    ]
    ref_loss, ref_grad = integrand_reference(path, ["E"], [1.0], times, gl * w)
    grad_limit, loss_limit = ENVELOPE_LIMIT[case][integrate_gradient]
    grad = flat_grad(path)
    assert (grad - ref_grad).abs().max() <= grad_limit * ref_grad.abs().max()
    assert abs(loss.item() - ref_loss.item()) <= loss_limit * abs(ref_loss.item())


@pytest.mark.parametrize(
    ("settings", "match"),
    [
        ({"name": "butter", "strength": 1.0}, "name must be one of"),
        ({"name": "sine", "strength": 1.0, "order": 2.0}, "does not use order"),
        ({"name": "gauss", "strength": 1.0}, "needs variance"),
        (
            {"name": "poly", "strength": 1.0, "variance": 1.0},
            "does not use variance",
        ),
        ({"name": "sine", "strength": -1.0}, "strength must be >= 0"),
        ({"name": "poly", "strength": 1.0, "order": 0.0}, "order must be > 0"),
        (
            {"name": "gauss", "strength": 1.0, "variance": -1.0},
            "variance must be > 0",
        ),
        (
            {
                "name": "sine",
                "strength": 1.0,
                "schedulers": {"order": {"name": "anneal"}},
            },
            "not parameters of the 'sine' envelope",
        ),
    ],
)
def test_bad_integration_envelope_settings_raise(settings, match):
    """Test 3. Bad settings raise when the integrator is built."""
    with pytest.raises(ValueError, match=match):
        ts_integrator(CPU, True, integration_envelope=settings)


def test_scheduled_strength_below_zero_raises():
    """Test 3. A schedule that takes the strength below 0 raises when the
    weight is next evaluated, instead of weighting by a negative number."""
    weight = IntegrationEnvelope(
        "sine",
        1.0,
        schedulers={
            "strength": {"name": "anneal", "end_value": -1.0, "total_iters": 1}
        },
    )
    weight.settings["strength"].step()
    with pytest.raises(ValueError, match=r"strength must be >= 0; it is -1\.0"):
        weight(torch.zeros(1, 1), torch.zeros(1), torch.ones(1))


def smoothstep_envelope(s, sharpness=1.0):
    """A custom envelope for the tests: the smoothstep 3s^2 - 2s^3, raised to
    ``sharpness``; 0 at s = 0 and 1 at s = 1."""
    if sharpness <= 0:
        raise ValueError(f"sharpness must be > 0; it is {sharpness}.")
    return (3 * s**2 - 2 * s**3) ** sharpness


@pytest.fixture
def envelope_registry():
    """Undo the test's registrations, so no test sees another's envelopes."""
    saved = dict(integrand_module.INTEGRATION_ENVELOPES)
    yield
    integrand_module.INTEGRATION_ENVELOPES.clear()
    integrand_module.INTEGRATION_ENVELOPES.update(saved)


def test_registered_envelope_is_used_by_name(
    envelope_registry, mb_path_cpu, cheap_integrator_params
):
    """Test 3. A registered envelope works by name from the integrator's
    settings, its parameter has its default unless given, can be scheduled,
    and is logged in ``scheduled_values``."""
    register_integration_envelope("smoothstep", smoothstep_envelope)
    integrator = ts_integrator(
        CPU,
        False,
        integration_envelope={
            "name": "smoothstep",
            "strength": 3.0,
            "schedulers": {
                "sharpness": {"name": "anneal", "end_value": 2.0, "total_iters": 1}
            },
        },
        **cheap_integrator_params,
    )
    optimizer = ts_optimizer(mb_path_cpu, integrator, track_ts=False)
    weight = integrator.integration_envelope
    t = torch.tensor([[0.25]], dtype=torch.float64)
    bounds = (torch.zeros(1, dtype=torch.float64), torch.ones(1, dtype=torch.float64))
    # s = 1/2 at t = 1/4, where the smoothstep is 1/2.
    for sharpness in (1.0, 2.0):
        assert (
            optimizer.scheduled_values["integration_envelope_sharpness"].value
            == sharpness
        )
        assert weight(t, *bounds).item() == pytest.approx(
            1 / (1 + 3.0 * 0.5**sharpness), rel=REFERENCE_TOL[torch.float64]
        )
        optimizer.optimization_step(update_path=False)


@pytest.mark.parametrize(
    ("name", "envelope", "error", "match"),
    [
        (
            "sine",
            smoothstep_envelope,
            ValueError,
            "built-in integration envelope's name",
        ),
        (3, smoothstep_envelope, TypeError, "name must be a str"),
        ("mine", "smoothstep", TypeError, "must be a Python function"),
        ("mine", lambda: 1.0, TypeError, "must be a Python function"),
        ("mine", lambda s, strength: s, TypeError, "none named name, strength"),
        ("mine", lambda s, schedulers: s, TypeError, "none named name, strength"),
        ("mine", lambda s, **kw: s, TypeError, r"no \*args or \*\*kwargs"),
        ("mine", lambda s, *a: s, TypeError, r"no \*args or \*\*kwargs"),
        ("mine", lambda *, s: s, TypeError, "must be a Python function"),
    ],
    ids=[
        "builtin",
        "name-not-str",
        "a-str",
        "no-s",
        "strength",
        "schedulers",
        "kwargs",
        "args",
        "keyword-s",
    ],
)
def test_bad_envelope_registration_raises(
    envelope_registry, name, envelope, error, match
):
    """Test 3."""
    with pytest.raises(error, match=match):
        register_integration_envelope(name, envelope)


@pytest.mark.parametrize(
    ("envelope", "settings", "match"),
    [
        (lambda s: 1 - s, {}, "0 at s = 0 and 1 at s = 1"),
        (lambda s: 2 * s, {}, "0 at s = 0 and 1 at s = 1"),
        (lambda s: s[:, 0], {}, "must return a tensor of the shape of s"),
        (lambda s: 0.5, {}, "must return a tensor of the shape of s"),
        (smoothstep_envelope, {"sharpness": -1.0}, "sharpness must be > 0"),
        (smoothstep_envelope, {"width": 1.0}, "does not use width"),
    ],
    ids=[
        "reversed",
        "unnormalized",
        "drops-a-dimension",
        "not-a-tensor",
        "rejected-parameter",
        "unknown-parameter",
    ],
)
def test_bad_registered_envelope_raises(envelope_registry, envelope, settings, match):
    """Test 3. A registered envelope that is not 0 at s = 0 and 1 at s = 1,
    does not return a tensor of the shape of ``s`` (one of shape [N] would
    broadcast the weighted integrand to [N, N]), or whose parameters are
    wrong, raises when the weight is built."""
    register_integration_envelope("mine", envelope)
    with pytest.raises(ValueError, match=match):
        IntegrationEnvelope("mine", 1.0, **settings)


def test_an_envelope_without_a_module_name_registers(envelope_registry):
    """Test 3. A function made by ``exec`` in a namespace without ``__name__``
    has ``__module__`` None, and is registered like any other."""
    namespace = {}
    exec("def envelope(s):\n    return s", namespace)
    assert namespace["envelope"].__module__ is None
    register_integration_envelope("mine", namespace["envelope"])
    assert integrand_module.INTEGRATION_ENVELOPES["mine"] is namespace["envelope"]


def test_registering_an_envelope_again_warns(envelope_registry, caplog):
    """Test 3."""
    register_integration_envelope("mine", smoothstep_envelope)
    register_integration_envelope("mine", integrand_module.sine_envelope)
    assert caplog.record_tuples == [
        (
            "popcornn.tools.integrand",
            logging.WARNING,
            (
                "register_integration_envelope: 'mine' named smoothstep_envelope; "
                "it now names sine_envelope."
            ),
        )
    ]


# ---------------------------------------------------------------------------
# 4. PathOptimizer steps every schedule
# ---------------------------------------------------------------------------


def test_path_schedules_reach_the_integral(mb_path_cpu):
    """Test 4. Step k integrates scale_k * w_k(t) E(t), with the path scale
    and the envelope strength each at their value at step k."""
    path = mb_path_cpu
    integrator = ts_integrator(
        CPU,
        False,  # the loss comes with the gradient
        path_integrand_names=["E"],
        path_integrand_schedulers={
            "E": {"name": "anneal", "end_value": 0.5, "total_iters": 2}
        },
        integration_envelope={
            "name": "sine",
            "strength": 10.0,
            "schedulers": {
                "strength": {"name": "anneal", "end_value": 0.0, "total_iters": 2}
            },
        },
        track_ts=False,
        **ENVELOPE_TOLERANCES,
    )
    optimizer = ts_optimizer(path, integrator, track_ts=False)
    times, gl = gauss_legendre([0.0, 0.5, 1.0], path)
    for scale, strength in [(1.0, 10.0), (0.75, 5.0), (0.5, 0.0), (0.5, 0.0)]:
        losses = optimizer.optimization_step(update_path=False)
        weights = gl * sine_weight(times[:, 0], strength)
        reference, _ = integrand_reference(path, ["E"], [scale], times, weights)
        # The same quadrature of a sine-weighted E as test 3's; measured worst
        # here 1.4e-11 over starting_mesh(0..9) (GPU-node CPU, 2026-12-01).
        limit = ENVELOPE_LIMIT["sine"][False][1]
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
        losses = optimizer.optimization_step(update_path=False)
        if weight == 0.0:
            assert losses.ts_time_loss is None
            continue
        reference, _ = integrand_reference(path, ["F_mag"], [weight])
        assert losses.ts_time_loss.value.item() == pytest.approx(
            reference.item(), rel=REFERENCE_TOL[torch.float64]
        )


def test_every_schedule_steps_once_per_step(mb_path_cpu, cheap_integrator_params):
    """Test 4. One step advances the learning rate and every scheduled value
    by one: the path scale, the envelope strength and both TS losses'
    scales."""
    anneal = {"name": "anneal", "end_value": 0.0, "total_iters": 4}
    integrator = ts_integrator(
        CPU,
        False,
        path_integrand_schedulers={"pvre": anneal},
        integration_envelope={
            "name": "sine",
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
        "strength": lambda: integrator.integration_envelope.settings["strength"].value,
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
        optimizer.optimization_step(update_path=False)
    assert set(optimizer.scheduled_values) == {
        "path_scale_pvre",
        "ts_scale_F_mag",
        "tsr_scale_E",
        "integration_envelope_strength",
    }


# The potentials of the two ported tests below, with their images.
POTENTIAL_IMAGES = {
    "wolfe_schlegel": str(IMAGES_DIR / "wolfe.json"),
    "morse": str(IMAGES_DIR / "hard.xyz"),
}


@pytest.mark.parametrize("shape", ["linear", "cosine"])
@pytest.mark.parametrize("potential", list(POTENTIAL_IMAGES))
def test_two_scheduled_terms_reach_the_integrand(potential, shape):
    """Test 4 (old). pvre ramped from 1 to 0 and vre
    from 0 to 1 over 3 steps, with ``update_path=False``. At every step, the
    integrand values the integral recorded at its quadrature points equal
    s_pvre(k) |v.F| + s_vre(k) |F||v| computed by hand there, with the
    scales from the closed form; to rounding (measured worst 2.7e-16, both
    potentials, 2026-12-01; limit REFERENCE_TOL)."""
    torch.manual_seed(0)
    path = make_path(
        POTENTIAL_IMAGES[potential], potential, CPU, torch.float64, width=8
    )
    total = 3
    ramp = {"name": "anneal", "total_iters": total, "shape": shape}
    integrator = ts_integrator(
        CPU,
        False,  # the recorded values are the loss, not its gradient
        path_integrand_names=["pvre", "vre"],
        path_integrand_scales=[1.0, 0.0],
        path_integrand_schedulers={
            "pvre": {**ramp, "end_value": 0.0},
            "vre": {**ramp, "end_value": 1.0},
        },
        track_ts=False,
    )
    optimizer = ts_optimizer(path, integrator, track_ts=False)
    for k in range(total + 2):
        x = min(k, total) / total
        up = x if shape == "linear" else (1 - math.cos(math.pi * x)) / 2
        optimizer.optimization_step(update_path=False)
        result = integrator.integral_output
        out = path(result.nodes, return_velocities=True, return_forces=True)
        v, f = out.velocities, out.forces
        expected = (1 - up) * (v * f).sum(-1, keepdim=True).abs() + up * (
            f.norm(dim=-1, keepdim=True) * v.norm(dim=-1, keepdim=True)
        )
        error = (result.y - expected).abs().max()
        assert error <= REFERENCE_TOL[torch.float64] * expected.abs().max(), k


def converged_at(optimizer, path, n_iter: int = 8) -> int | None:
    """The first iteration after which ``optimizer`` reports convergence."""
    for k in range(n_iter):
        optimizer.optimization_step(update_path=False)
        if optimizer.converged:
            return k
    return None


@pytest.mark.parametrize(
    ("schedules", "start", "patience", "expected"),
    [
        ({}, None, 1, 0),
        ({"pvre": 3}, None, 1, 3),
        ({"pvre": 3, "strength": 5}, None, 1, 5),
        ({"pvre": 3, "F_mag": 4}, None, 2, 5),
        ({"pvre": 3}, 1, 1, 1),
        ({}, 2, 1, 2),
    ],
    ids=["no-schedule", "path", "latest", "ts-loss-patience", "given-earlier", "given"],
)
def test_threshold_starts_after_the_schedules(
    mb_path_cpu, cheap_integrator_params, schedules, start, patience, expected
):
    """Test 4. With a threshold every step passes (1e10), the stage converges
    at the first iteration counted, plus patience - 1: the latest finish step
    of the path scale, the envelope strength and the TS loss's scale,
    or ``start_threshold_after`` when given (which wins)."""

    def anneal(key):
        return {"name": "anneal", "end_value": 0.0, "total_iters": schedules[key]}

    integrator = ts_integrator(
        CPU,
        False,
        path_integrand_schedulers={"pvre": anneal("pvre")}
        if "pvre" in schedules
        else None,
        integration_envelope={
            "name": "sine",
            "strength": 1.0,
            "schedulers": {"strength": anneal("strength")},
        }
        if "strength" in schedules
        else None,
        **cheap_integrator_params,
    )
    optimizer = ts_optimizer(
        mb_path_cpu,
        integrator,
        threshold=1e10,
        patience=patience,
        start_threshold_after=start,
        ts_time_loss={"names": ["F_mag"], "schedulers": {"F_mag": anneal("F_mag")}}
        if "F_mag" in schedules
        else None,
    )
    assert converged_at(optimizer, mb_path_cpu) == expected


@pytest.mark.parametrize(
    "schedule",
    [
        {"name": "cosineannealinglr", "T_max": 4},
        {"name": "steplr", "step_size": 2},
        {"name": "lambdalr", "lr_lambda": lambda k: 1.0},
    ],
    ids=["cosine", "step", "lambda"],
)
def test_open_schedule_needs_start_threshold_after(mb_path_cpu, schedule):
    """Test 4. A schedule with no finish step needs ``start_threshold_after``
    when the threshold is set, and only then."""
    settings = {"names": ["F_mag"], "schedulers": {"F_mag": schedule}}
    with pytest.raises(ValueError, match=r"\['ts_scale_F_mag'\] have no step after"):
        ts_optimizer(mb_path_cpu, threshold=1.0, ts_time_loss=settings)
    ts_optimizer(mb_path_cpu, threshold=None, ts_time_loss=settings)
    optimizer = ts_optimizer(
        mb_path_cpu, threshold=1.0, start_threshold_after=50, ts_time_loss=settings
    )
    assert optimizer.start_threshold_after == 50


# The part of Popcornn's warning that names a threshold that can never fire.
NEVER_FIRES_WARNING = "can never end it early"


@pytest.mark.parametrize(
    ("keys", "warns"),
    [
        ({"threshold": 1.0, "start_threshold_after": 3}, True),
        ({"threshold": 1.0, "start_threshold_after": 5}, True),
        ({"threshold": 1.0, "start_threshold_after": 2}, False),
        ({"threshold": None, "start_threshold_after": 5}, False),
        ({"threshold": 1.0}, True),  # the pvre schedule settles at step 3
    ],
    ids=["at-n_iter", "after", "last-iteration", "no-threshold", "from-schedule"],
)
def test_threshold_that_can_never_fire_warns(
    caplog, cheap_integrator_params, keys, warns
):
    """Test 4. A stage of 3 iterations (0 to 2) warns when its convergence
    check starts at iteration 3 or later, given or from the schedules, and
    only when a threshold is set."""
    integrator_params = {**cheap_integrator_params, "integrate_gradient": False}
    if "start_threshold_after" not in keys:
        integrator_params["path_integrand_schedulers"] = {
            "pvre": {"name": "anneal", "end_value": 0.5, "total_iters": 3}
        }
    stage = mb_stage(integrator_params, n_iter=3, track_ts=False, optimizer=keys)
    with caplog.at_level(logging.WARNING, logger="popcornn"):
        mb_popcornn(quiet=True).optimize_path(stage)
    found = [r for r in caplog.records if NEVER_FIRES_WARNING in r.getMessage()]
    assert len(found) == (1 if warns else 0)


def test_learning_rate_schedule_does_not_delay_the_threshold(mb_path_cpu):
    """Test 4. The learning-rate scheduler changes the step size, not the
    gradient norm the threshold reads: it neither needs
    ``start_threshold_after`` nor delays the check."""
    optimizer = ts_optimizer(
        mb_path_cpu,
        threshold=1.0,
        lr_scheduler={"name": "cosineannealinglr", "T_max": 100},
    )
    assert optimizer.start_threshold_after == 0


@pytest.mark.parametrize("start", [-1, 1.5, True, "3"])
def test_bad_start_threshold_after_raises(mb_path_cpu, start):
    """Test 4."""
    with pytest.raises(ValueError, match="start_threshold_after must be an integer"):
        ts_optimizer(mb_path_cpu, threshold=1.0, start_threshold_after=start)


# ---------------------------------------------------------------------------
# 5. Through Popcornn
# ---------------------------------------------------------------------------


def test_schedules_from_a_config(cheap_integrator_params, tmp_path):
    """Test 5. A config with every kind of schedule runs, the metrics file logs
    every scheduled value each iteration used, and one stage dict used twice
    restarts its schedules (the dict is not changed): the second stage's
    values are the first's."""
    anneal = {"name": "anneal", "end_value": 0.0, "total_iters": 2}
    stage = mb_stage(
        {
            **cheap_integrator_params,
            "path_integrand_schedulers": {"pvre": anneal},
            "integration_envelope": {
                "name": "sine",
                "strength": 10.0,
                "schedulers": {"strength": anneal},
            },
        },
        n_iter=3,
        optimizer={
            "lr_scheduler": {"name": "CosineAnnealingLR", "T_max": 2},
            "ts_time_loss": {"names": ["F_mag"], "schedulers": {"F_mag": anneal}},
            **region_loss(
                "fixed", ["E", "F_mag"], [2.0, 1.0], schedulers={"E": anneal}
            ),
        },
    )
    schedules = (stage["integrator_params"], stage["optimizer_params"])
    keys = (
        "path_integrand_schedulers",
        "integration_envelope",
        "lr_scheduler",
        "ts_time_loss",
        "ts_region_loss",
    )
    before = {key: copy.deepcopy(d[key]) for d in schedules for key in keys if key in d}
    mb_popcornn(quiet=True, log_path=str(tmp_path)).optimize_path(stage, stage)
    assert {key: d[key] for d in schedules for key in keys if key in d} == before
    # Each iteration's row logs the values that iteration used: CosineAnnealingLR
    # with T_max 2 from 1e-3 (1e-3, 5e-4, 0, rising again after T_max), each
    # anneal from its configured value to 0 in 2 steps, and the constant
    # tsr_scale_F_mag; the same in each stage.
    expected = {
        "lr": [1e-3, 5e-4, 0.0],
        "path_scale_pvre": [1.0, 0.5, 0.0],
        "integration_envelope_strength": [10.0, 5.0, 0.0],
        "ts_scale_F_mag": [1.0, 0.5, 0.0],
        "tsr_scale_E": [2.0, 1.0, 0.0],
        "tsr_scale_F_mag": [1.0, 1.0, 1.0],
    }
    for stage_idx in (0, 1):
        rows = stage_metrics(tmp_path, stage_idx)
        for key, values in expected.items():
            assert [row[key] for row in rows] == pytest.approx(
                values, rel=REFERENCE_TOL[torch.float64], abs=1e-15
            ), (stage_idx, key)


@pytest.mark.parametrize(
    ("threshold", "start", "shown", "converged_at"),
    [
        (1e10, None, "1.0e+10 from iter 2", 2),
        (1e10, 1, "1.0e+10 from iter 1", 1),
        (None, 1, "—", None),
    ],
    ids=["from-the-schedule", "given", "no-threshold"],
)
def test_start_threshold_after_from_a_config(
    capsys, cheap_integrator_params, threshold, start, shown, converged_at
):
    """Test 5. ``start_threshold_after`` reaches the stage from its
    ``optimizer_params``, or comes from the path scale's schedule (2 steps);
    the stage-start line shows it only when the stage has a threshold. With a
    threshold every step passes (1e10), the stage converges at the check's
    first iteration."""
    stage = mb_stage(
        {
            **cheap_integrator_params,
            "integrate_gradient": False,
            "path_integrand_schedulers": {
                "pvre": {"name": "anneal", "end_value": 0.5, "total_iters": 2}
            },
        },
        n_iter=4,
        track_ts=False,
        optimizer={"threshold": threshold, "start_threshold_after": start},
    )
    flags = mb_popcornn().optimize_path(stage)
    screen = capsys.readouterr().out.splitlines()
    header = next(line for line in screen if "── stage 0 ──" in line)
    assert f"threshold={shown}   n_iter=4" in header
    assert flags == [converged_at is not None]
    rows = progress_table_rows(screen)
    assert len(rows) == (4 if converged_at is None else converged_at + 1)


@pytest.mark.parametrize("case", list(ENVELOPE_CASES))
@pytest.mark.parametrize("potential", list(POTENTIAL_IMAGES))
def test_integration_envelope_runs_on_each_potential(
    potential, case, cheap_integrator_params, tmp_path
):
    """Test 5 (old). Each envelope,
    its strength annealed to 0, runs a short stage on Wolfe-Schlegel and on
    Morse, with finite gradient norms and the logged strength on schedule."""
    stage = mb_stage(
        {
            **cheap_integrator_params,
            "integrate_gradient": False,
            "integration_envelope": {
                **ENVELOPE_CASES[case],
                "schedulers": {
                    "strength": {"name": "anneal", "end_value": 0.0, "total_iters": 2}
                },
            },
        },
        n_iter=3,
        potential=potential,
        track_ts=False,
    )
    mb_popcornn(
        images=POTENTIAL_IMAGES[potential], quiet=True, log_path=str(tmp_path)
    ).optimize_path(stage)
    rows = stage_metrics(tmp_path, 0)
    assert all(math.isfinite(row["grad_norm"]) for row in rows)
    assert [row["integration_envelope_strength"] for row in rows] == pytest.approx(
        [10.0, 5.0, 0.0], rel=REFERENCE_TOL[torch.float64], abs=1e-15
    )


# ---------------------------------------------------------------------------
# 6. Trajectory benchmarks
# ---------------------------------------------------------------------------

# The stored results of benchmark_run, one file per (shape, potential).
BENCHMARK_DIR = Path(__file__).parent / "benchmarks"
BENCHMARK_CASES = [
    (shape, potential)
    for shape in ("linear", "cosine")
    for potential in POTENTIAL_IMAGES
]

# Limits on each quantity's difference from the stored benchmark, relative to
# the stored quantity's largest entry (the times: absolute). On one machine the
# runs (float64, CPU, fixed seed and starting mesh) are bit-identical, at any
# thread count. A rounding-level change grows little over the 150 steps:
# multiplying every starting weight by 1 + 1e-15 * N(0, 1) (three draws, every
# case, 2026-12-02; the wolfe_schlegel cases again on the 0.3x surface, three
# other draws, 2026-12-07) changed each quantity by at most the value in the
# comment.
# Each limit is the smallest {1, 2, 5} x 10^k at least 10 times that; time is
# exact. A change that flips one of padaquad's accept-or-split decisions would
# move a run by more, so a machine whose rounding does that fails here too.
BENCHMARK_LIMIT = {
    "time": 0.0,  # 0
    "positions": 1e-14,  # 5.2e-16 (wolfe_schlegel, linear)
    "velocities": 2e-14,  # 1.7e-15
    "energies": 1e-14,  # 1.0e-15
    "forces": 5e-14,  # 2.3e-15
    "ts_time": 5e-15,  # 2.2e-16
    "ts_positions": 2e-13,  # 1.6e-14
    "ts_energies": 2e-13,  # 1.5e-14 (wolfe_schlegel, linear)
    "ts_velocities": 5e-15,  # 3.6e-16
    "ts_forces": 1e-13,  # 6.4e-15
}


def benchmark_run(shape: str, potential: str) -> dict[str, list]:
    """One run of the trajectory benchmark (old, with new stored results).

    pvre is ramped from 1 to 0 and vre from 0 to 1 with ``anneal`` of
    ``shape`` over 124 steps (the removed schedulers' ``last_step: 125``),
    then held, for 150 Adam steps on ``potential``, in float64 on the CPU
    with a fixed seed and starting mesh. The integrator has the coarse
    ``cheap_integrator_settings()``: the benchmark checks that the trajectory
    does not change, not that its integrals are accurate. Returns the final
    path at 101 times
    (time, positions, velocities, energies, forces) and its TS
    (``Popcornn.get_ts``), as lists.
    """
    ramp = {"name": "anneal", "total_iters": 124, "shape": shape}
    mep = mb_popcornn(images=POTENTIAL_IMAGES[potential], seed=2025, quiet=True)
    mep.optimize_path(
        mb_stage(
            {
                **cheap_integrator_settings(),
                "path_integrand_names": ["pvre", "vre"],
                "path_integrand_scales": [1.0, 0.0],
                "path_integrand_schedulers": {
                    "pvre": {**ramp, "end_value": 0.0},
                    "vre": {**ramp, "end_value": 1.0},
                },
            },
            n_iter=150,
            potential=potential,
        )
    )
    time = torch.linspace(0.0, 1.0, 101, dtype=torch.float64)
    out = mep.path(
        time, return_velocities=True, return_energies=True, return_forces=True
    )
    return {
        "time": time.tolist(),
        "positions": out.positions.tolist(),
        "velocities": out.velocities.tolist(),
        "energies": out.energies.tolist(),
        "forces": out.forces.tolist(),
        **mep.get_ts(output_ase_atoms=False),
    }


@pytest.mark.slow
@pytest.mark.parametrize(("shape", "potential"), BENCHMARK_CASES)
def test_trajectory_matches_benchmark(shape, potential):
    """Test 6. ``benchmark_run`` reproduces its stored result.

    Every quantity is compared relative to its stored largest entry (the TS
    time absolutely) against ``BENCHMARK_LIMIT``. A failure means the code's
    results changed, or padaquad's; regenerate the stored files with
    ``python -m tests.test_schedulers`` only for an intended change.
    """
    with (BENCHMARK_DIR / f"scheduler_{shape}_{potential}.json").open() as file:
        stored = json.load(file)
    result = benchmark_run(shape, potential)
    assert result.keys() == stored.keys()
    for key, values in stored.items():
        got = torch.tensor(result[key], dtype=torch.float64)
        expected = torch.tensor(values, dtype=torch.float64)
        assert got.shape == expected.shape, key
        scale = 1.0 if key in ("time", "ts_time") else expected.abs().max().item()
        assert (got - expected).abs().max() <= BENCHMARK_LIMIT[key] * scale, key


if __name__ == "__main__":
    # Regenerate the stored benchmarks, after an intended change of results.
    BENCHMARK_DIR.mkdir(exist_ok=True)
    for shape, potential in BENCHMARK_CASES:
        with (BENCHMARK_DIR / f"scheduler_{shape}_{potential}.json").open("w") as file:
            json.dump(benchmark_run(shape, potential), file)
