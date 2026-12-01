"""The transition-state (TS) region loss.

The TS region loss is the integral of weighted integrands over a window
``[t_i, t_f]`` around the TS time found by each step's ``ts_search`` (Hegazy et
al., arXiv:2611.22272 (2026), Supplementary Note B.5, Eq. B48). A second
``PathIntegrator``, owned by the ``TSRegionLoss`` that ``PathOptimizer`` builds
from the ``ts_region_loss`` setting, integrates it. Adam steps on its gradient
plus the others', but only the path integral's gradient norm decides
convergence. ``StepLosses.ts_region`` holds its value, gradient norm and
window.

The tests are numbered 1-9 in their docstrings. They
build ``PathOptimizer`` and ``PathIntegrator`` directly on Muller-Brown, with
the main pvre integral at popcornn's shipped tolerances (``rtol=1``,
``atol=0``) and the region integral at ``REGION_TOLERANCES``, except test 9,
which runs ``Popcornn`` with YAML-style stage dicts and conftest's
``cheap_integrator_params``. The tests on a converged path are marked slow:
converging takes about 10 s of CPU on one core.
"""

from __future__ import annotations

import logging
import math
from types import SimpleNamespace
from typing import TYPE_CHECKING

import numpy as np
import pytest
import torch

from popcornn.optimization.ts_losses import TSRegionLoss
from popcornn.paths.base_path import BasePath
from popcornn.tools import PathIntegrator
from popcornn.tools.integrator import SamplesCache
from tests import (
    ADDITION_ROUNDING_LIMIT,
    CHEAP_TOLERANCES,
    MB_IMAGES,
    NO_TS_IMAGES,
    REFERENCE_TOL,
    TEST_SEED,
    TS_LOSS_SKIP_WARNING,
    flat_grad,
    integrand_reference,
    make_path,
    mb_popcornn,
    mb_stage,
    progress_table_rows,
    stage_metrics,
    starting_mesh,
    step_without_update,
    trainable_params,
    ts_integrator,
    ts_optimizer,
)

if TYPE_CHECKING:
    from popcornn.optimization.optimizer import StepLosses

CPU = torch.device("cpu")

# One window of each definition. delta_energy = 5 is about 4% of the fresh
# path's barrier and 1% of the converged path's.
WINDOWS = {
    "fixed": {"name": "fixed", "half_width": 0.02},
    "samples": {"name": "samples", "n_samples": 3},
    "energy": {"name": "energy", "delta_energy": 5.0},
    "barrier_fraction": {"name": "barrier_fraction", "fraction": 0.5},
}
# The region integral's tolerances: popcornn's defaults, explicit.
REGION_TOLERANCES = {"rtol": 1e-2, "atol": 0.0}
# Gauss-Legendre nodes of the reference on each side of the TS.
GL_NODES = 200

# Test 1, fresh path: (window, names, scales, norm) per case.
FRESH_CASES = {
    "fixed": ("fixed", ["F_mag"], [1.0], "2"),
    "samples": ("samples", ["F_mag"], [1.0], "2"),
    "energy": ("energy", ["F_mag"], [1.0], "2"),
    "barrier_fraction": ("barrier_fraction", ["F_mag"], [1.0], "2"),
    "fixed-E+F_mag-max_norm": ("fixed", ["E", "F_mag"], [0.5, 2.0], "max"),
}
# Limits on the region gradient's quadrature error against the Gauss-Legendre
# reference (test 1): the largest entry of the difference relative to the
# reference's largest entry, and the error of the gradient norm relative to
# the reference's norm, whichever is larger. Keyed by case and
# integrate_gradient. Each is the smallest {1, 2, 5} x 10^k at least 10 times
# the worst over starting_mesh(0..9), CPU and A100 (2026-11-30; the worst is
# in the comment). With integrate_gradient=False padaquad's error test is on
# the scalar integral, not on the gradient, so the gradient is less accurate.
FRESH_GRADIENT_LIMIT = {
    "fixed": {True: 5e-8, False: 5e-8},  # 3.8e-9, 3.8e-9
    "samples": {True: 5e-7, False: 1e-5},  # 3.9e-8, 7.8e-7
    "energy": {True: 5e-7, False: 5e-5},  # 3.0e-8, 2.7e-6
    "barrier_fraction": {True: 5e-7, False: 2e-3},  # 4.2e-8, 1.9e-4
    "fixed-E+F_mag-max_norm": {True: 1e-7, False: 1e-7},  # 5.2e-9, 5.2e-9
}
# The same on the converged path, F_mag with each window, CPU. |F| has a
# corner at the TS, which the per-panel split cap (max_iter=5) keeps the
# region integral from resolving, so these limits are far looser: they check
# that the loss runs and is roughly right there, not its accuracy.
CONVERGED_GRADIENT_LIMIT = {
    "fixed": {True: 5e-1, False: 2.0},  # 3.1e-2, 1.6e-1
    "samples": {True: 5e-1, False: 5e-1},  # 2.0e-2, 4.7e-2
    "energy": {True: 1e-1, False: 5e-1},  # 8.7e-3, 4.1e-2
    "barrier_fraction": {True: 1e-1, False: 5e-1},  # 6.9e-3, 2.9e-2
}


def region_loss(
    window: str = "fixed", names: list[str] | None = None, scales=None
) -> dict:
    """The ``optimizer_params`` key ``ts_region_loss`` for a region loss with
    one of ``WINDOWS``."""
    settings = {
        "names": names if names is not None else ["F_mag"],
        "window": WINDOWS[window],
        **REGION_TOLERANCES,
    }
    if scales is not None:
        settings["scales"] = scales
    return {"ts_region_loss": settings}


def region_reference(
    path: BasePath, losses: StepLosses, names: list[str], scales: list[float]
) -> tuple[torch.Tensor, torch.Tensor]:
    """The region loss and its gradient over the step's window, by hand.

    Gauss-Legendre quadrature with ``GL_NODES`` nodes on each of ``[t_i,
    t_TS]`` and ``[t_TS, t_f]``, with the bounds the step reports. Splitting at
    the TS puts the corner of |F| on a converged path at a boundary.
    """
    t_i, t_f = (t.item() for t in losses.ts_region.bounds)
    t_ts = path.ts_time.item()
    x, w = np.polynomial.legendre.leggauss(GL_NODES)
    times, weights = [], []
    for lo, hi in ((t_i, t_ts), (t_ts, t_f)):
        times.append(0.5 * (hi - lo) * x + 0.5 * (hi + lo))
        weights.append(0.5 * (hi - lo) * w)
    as_tensor = {"dtype": path.dtype, "device": path.device}
    return integrand_reference(
        path,
        names,
        scales,
        torch.tensor(np.concatenate(times), **as_tensor)[:, None],
        torch.tensor(np.concatenate(weights), **as_tensor),
    )


def region_step(
    path: BasePath, integrator: PathIntegrator, **optimizer_kwargs
) -> tuple[StepLosses, torch.Tensor, torch.Tensor]:
    """One step of a fresh optimizer that leaves the path unchanged.

    Returns the step's losses, the flat ``param.grad`` it left, and the
    region integrator's gradient integral.
    """
    optimizer = ts_optimizer(path, **optimizer_kwargs)
    losses = optimizer.optimization_step(path, integrator, update_path=False)
    region = optimizer.ts_region_loss.integrator.integral_output
    return losses, flat_grad(path), region.grad_integral


@pytest.fixture(scope="module")
def converged_weights() -> dict[str, torch.Tensor]:
    """The weights of the Muller-Brown path of ``mb_path_cpu`` after Adam
    (``lr=1e-2``) on pvre at the shipped tolerances has reached the threshold
    0.1 (136 steps on 2026-11-30)."""
    torch.manual_seed(TEST_SEED)
    path = make_path(MB_IMAGES, "muller_brown", CPU, torch.float64)
    integrator = ts_integrator(CPU, True)
    optimizer = ts_optimizer(
        path, optimizer={"name": "adam", "lr": 1e-2}, threshold=0.1
    )
    for _ in range(1000):
        optimizer.optimization_step(path, integrator)
        if optimizer.converged:
            break
    assert optimizer.converged, "the converged path did not converge"
    return {name: value.clone() for name, value in path.state_dict().items()}


@pytest.fixture
def converged_path(mb_path_cpu, converged_weights) -> BasePath:
    mb_path_cpu.load_state_dict(converged_weights)
    return mb_path_cpu


def _check_region_gradient(
    path: BasePath,
    integrate_gradient: bool,
    case: tuple,
    limit: float,
) -> None:
    """Test 1's check: with pvre at scale 0, ``param.grad`` is the region
    term alone, and it and the entry's norm match the reference."""
    window, names, scales, norm = case
    integrator = ts_integrator(
        path.device, integrate_gradient, pvre_scale=0.0, norm=norm
    )
    losses, grad = step_without_update(
        path, integrator, **region_loss(window, names, scales)
    )
    assert path.ts_time is not None, "the test needs a path with a TS"
    _, reference = region_reference(path, losses, names, scales)
    reference_norm = reference.norm() if norm == "2" else reference.abs().max()

    assert (grad - reference).abs().max() <= limit * reference.abs().max()
    assert abs(losses.ts_region.grad_norm - reference_norm) <= limit * reference_norm


@pytest.mark.parametrize("dtype", [torch.float64])
@pytest.mark.parametrize("integrate_gradient", [True, False])
@pytest.mark.parametrize("case", FRESH_CASES)
def test_region_gradient_matches_reference(mb_path, integrate_gradient, case):
    """Tests 1 and 10. On a fresh path, for each window, the gradient the
    region loss adds is the integral over the step's window, with the TS time
    held fixed; on the CPU and, when available, on CUDA."""
    _check_region_gradient(
        mb_path,
        integrate_gradient,
        FRESH_CASES[case],
        FRESH_GRADIENT_LIMIT[case][integrate_gradient],
    )


@pytest.mark.slow
@pytest.mark.parametrize("integrate_gradient", [True, False])
@pytest.mark.parametrize("window", WINDOWS)
def test_region_gradient_matches_reference_on_converged_path(
    converged_path, integrate_gradient, window
):
    """Test 1 on a converged path, where |F| has a corner at the TS."""
    _check_region_gradient(
        converged_path,
        integrate_gradient,
        (window, ["F_mag"], [1.0], "2"),
        CONVERGED_GRADIENT_LIMIT[window][integrate_gradient],
    )


@pytest.mark.parametrize("with_ts_loss", [True, False], ids=["both", "region"])
@pytest.mark.parametrize("integrate_gradient", [True, False])
def test_terms_add_and_path_entry_is_unchanged(
    mb_path_cpu, integrate_gradient, with_ts_loss
):
    """Tests 2 and 7. With the region loss on, and the TS loss on or off,
    ``param.grad`` is the path gradient plus the TS gradient plus the region
    entry's gradient, and the path entry, the convergence signal, is as it is
    without them. With the region loss alone, the region integral adds onto
    the path entry's own memory (integrate_gradient=True), so an in-place
    addition would change the entry. ``total`` is the sum of the losses."""
    path = mb_path_cpu
    integrator_off = ts_integrator(CPU, integrate_gradient)
    integrator_on = ts_integrator(CPU, integrate_gradient, track_loss=True)
    losses_off, grad_off = step_without_update(path, integrator_off)
    ts_loss = {"ts_time_loss": {"names": ["F_mag"]}} if with_ts_loss else {}
    losses_on, grad_on, g_region = region_step(
        path, integrator_on, **ts_loss, **region_loss("fixed")
    )
    _, g_ts = integrand_reference(path, ["F_mag"], [1.0 if with_ts_loss else 0.0])

    assert torch.equal(
        integrator_on.integral_output.grad_integral,
        integrator_off.integral_output.grad_integral,
    )
    assert torch.equal(losses_on.path_grad_norm, losses_off.path_grad_norm)
    ts = losses_on.ts.value if with_ts_loss else 0.0
    assert torch.equal(losses_on.total, losses_on.path + ts + losses_on.ts_region.value)
    error = (grad_on - grad_off - g_ts - g_region).abs().max()
    scale = torch.stack([grad_off, g_ts, g_region]).abs().max()
    assert error <= ADDITION_ROUNDING_LIMIT * scale


def test_window_follows_the_one_ts_search(mb_path_cpu, monkeypatch):
    """Test 3. The window is centred on the TS of the step's one ts_search:
    with the search's TS replaced by a sentinel, the window follows it."""
    sentinel = 0.4
    calls = []
    search = BasePath.ts_search

    def sentinel_search(self, samples):
        calls.append(samples)
        search(self, samples)
        self.ts_time = torch.tensor(sentinel, dtype=self.dtype, device=self.device)

    monkeypatch.setattr(BasePath, "ts_search", sentinel_search)
    losses, _ = step_without_update(
        mb_path_cpu, ts_integrator(CPU, True), **region_loss("fixed")
    )
    assert len(calls) == 1
    h = WINDOWS["fixed"]["half_width"]
    expected = torch.tensor(sentinel, dtype=torch.float64)
    t_i, t_f = losses.ts_region.bounds
    assert torch.equal(t_i, expected - h)
    assert torch.equal(t_f, expected + h)


def _window_step(path: BasePath, window: dict) -> tuple[StepLosses, SamplesCache]:
    """One step with an F_mag region loss over ``window`` (pvre at scale 0).

    Returns the step's losses and the samples its TS search read.
    """
    integrator = ts_integrator(path.device, True, pvre_scale=0.0)
    losses, _ = step_without_update(
        path,
        integrator,
        ts_region_loss={"names": ["F_mag"], "window": window, **REGION_TOLERANCES},
    )
    return losses, integrator.integral_output.samples


@pytest.mark.parametrize("half_width", [0.02, 0.9])
def test_fixed_window_bounds(mb_path_cpu, half_width):
    """Test 4. ``fixed`` is ``t_TS -+ h``, clipped to the endpoints."""
    losses, _ = _window_step(mb_path_cpu, {"name": "fixed", "half_width": half_width})
    t_ts = mb_path_cpu.ts_time
    expected = (max(t_ts - half_width, 0.0), min(t_ts + half_width, 1.0))
    assert [t.item() for t in losses.ts_region.bounds] == [float(t) for t in expected]


def test_window_is_copied(mb_path_cpu):
    """Test 4. The region loss keeps a copy of its checked window, so a
    caller that changes its settings dict afterwards cannot change it."""
    window = dict(WINDOWS["fixed"])
    optimizer = ts_optimizer(
        mb_path_cpu, ts_region_loss={"names": ["E"], "window": window}
    )
    window["half_width"] = -1.0
    assert optimizer.ts_region_loss.window == WINDOWS["fixed"]


@pytest.mark.parametrize("n_samples", [3, 1000])
def test_samples_window_bounds(mb_path_cpu, n_samples):
    """Test 4. ``samples`` runs from the k-th sample below the TS to the k-th
    above it, and to an endpoint when a side has fewer than k samples."""
    losses, samples = _window_step(
        mb_path_cpu, {"name": "samples", "n_samples": n_samples}
    )
    time = samples.time
    t_ts = mb_path_cpu.ts_time
    below, above = time[time < t_ts], time[time > t_ts]
    t_i, t_f = losses.ts_region.bounds
    if n_samples == 3:
        assert torch.equal(t_i, below[-3])
        assert torch.equal(t_f, above[2])
    else:
        assert below.numel() < n_samples
        assert above.numel() < n_samples
        assert [t_i.item(), t_f.item()] == [0.0, 1.0]


def _endpoint_energies(path: BasePath) -> torch.Tensor:
    """The path's energies at t = 0 and t = 1, from a fresh evaluation."""
    t = torch.tensor([[0.0], [1.0]], dtype=path.dtype, device=path.device)
    return path(t, return_energies=True).energies.detach().cpu()


def _check_energy_window(
    path: BasePath, losses: StepLosses, samples: SamplesCache, threshold: float
):
    """Test 4's two-sided check of an ``energy`` or ``barrier_fraction`` window.

    On each side, with the points ordered outward from the TS (the TS, then
    the samples): every sample between the TS and the bound is at or above
    ``threshold`` (the window is not too wide), the first sample beyond the
    bound is below it (not too narrow), and linear interpolation between the
    last point inside and that sample gives ``threshold`` at the bound.
    """
    time, energy = samples.time, samples.energies[:, 0]
    t_ts = path.ts_time
    e_ts = path.ts_energy.item()
    for bound, side, outward in (
        (losses.ts_region.bounds[0], time < t_ts, -1.0),
        (losses.ts_region.bounds[1], time > t_ts, 1.0),
    ):
        distance = (time - t_ts) * outward
        bound_distance = (bound - t_ts) * outward
        inside = side & (distance < bound_distance)
        beyond = side & (distance > bound_distance)
        assert (energy[inside] >= threshold).all()
        assert beyond.any(), "the window must end before an endpoint here"
        first_beyond = torch.nonzero(beyond).flatten()[0 if outward > 0 else -1]
        assert energy[first_beyond] < threshold
        if inside.any():
            last_inside = torch.nonzero(inside).flatten()[-1 if outward > 0 else 0]
            t_a, e_a = time[last_inside].item(), energy[last_inside].item()
        else:
            t_a, e_a = t_ts.item(), e_ts
        t_b, e_b = time[first_beyond].item(), energy[first_beyond].item()
        e_at_bound = e_a + (e_b - e_a) * (bound.item() - t_a) / (t_b - t_a)
        assert abs(e_at_bound - threshold) <= REFERENCE_TOL[torch.float64] * abs(
            threshold
        )


def test_energy_window_bounds(mb_path_cpu):
    """Test 4. ``energy`` is the stretch around the TS where E >= E_TS - dE."""
    window = WINDOWS["energy"]
    losses, samples = _window_step(mb_path_cpu, window)
    threshold = mb_path_cpu.ts_energy.item() - window["delta_energy"]
    _check_energy_window(mb_path_cpu, losses, samples, threshold)


def test_barrier_fraction_window_bounds(mb_path_cpu):
    """Test 4. ``barrier_fraction`` is ``energy`` with dE a fraction of the
    smaller barrier, here from a fresh evaluation of the endpoints."""
    window = WINDOWS["barrier_fraction"]
    losses, samples = _window_step(mb_path_cpu, window)
    e_ts = mb_path_cpu.ts_energy.item()
    gap = e_ts - _endpoint_energies(mb_path_cpu).max().item()
    _check_energy_window(mb_path_cpu, losses, samples, e_ts - window["fraction"] * gap)


def test_wide_energy_window_reaches_the_endpoints(mb_path_cpu):
    """Test 4. With no sample below E* on a side, the bound is that side's
    endpoint: with dE far above both barriers, the window is [0, 1]."""
    losses, _ = _window_step(mb_path_cpu, {"name": "energy", "delta_energy": 1e4})
    assert [t.item() for t in losses.ts_region.bounds] == [0.0, 1.0]


# Hand-built samples for test 4's exact bounds: times 0.05, 0.10, ..., 0.95 and
# their energies, around a TS at t = 0.32 with E = 10. The energy has a second
# peak (8 at t = 0.65) behind a dip (1 at t = 0.5), and endpoint energies -5
# and -1, so the smaller barrier is 11.
HAND_TIMES = [0.05 * k for k in range(1, 20)]
HAND_ENERGIES = [-3, 2, 4, 6, 8, 9.5, 9, 7, 4, 1, 3, 6, 8, 6, 3, 0, -1, -2, -4]
# (window, TS time, expected bounds), each worked out by hand by linear
# interpolation to E* = E_TS - dE between the two samples that straddle it:
# t = t_{j-1} + (E* - E_{j-1}) (t_j - t_{j-1}) / (E_j - E_{j-1}).
HAND_CASES = {
    "fixed-clipped-at-0": ({"name": "fixed", "half_width": 0.35}, 0.32, (0.0, 0.67)),
    "fixed-clipped-at-1": ({"name": "fixed", "half_width": 0.05}, 0.98, (0.93, 1.0)),
    "samples-3": ({"name": "samples", "n_samples": 3}, 0.32, (0.2, 0.45)),
    # 6 samples below the TS: the lower bound is the endpoint.
    "samples-7": ({"name": "samples", "n_samples": 7}, 0.32, (0.0, 0.65)),
    # No sample above the TS.
    "samples-near-1": ({"name": "samples", "n_samples": 2}, 0.98, (0.9, 1.0)),
    # E* = 8, reached at a sample (t = 0.25) on the lower side.
    "energy-2": ({"name": "energy", "delta_energy": 2.0}, 0.32, (0.25, 0.375)),
    # E* = 3: the window stops at the dip; the second peak, also above E*, is
    # a separate stretch and is left out.
    "energy-7": ({"name": "energy", "delta_energy": 7.0}, 0.32, (0.125, 0.45 + 1 / 60)),
    # E* = 0.5: the dip (E = 1) is above E*, so the window runs past it.
    "energy-9.5": (
        {"name": "energy", "delta_energy": 9.5},
        0.32,
        (0.085, 0.75 + 0.125 / 3),
    ),
    # E* = -90: no sample is below it on either side.
    "energy-100": ({"name": "energy", "delta_energy": 100.0}, 0.32, (0.0, 1.0)),
    # E* = 10 - 0.5 * 11 = 4.5.
    "barrier_fraction-0.5": (
        {"name": "barrier_fraction", "fraction": 0.5},
        0.32,
        (0.1625, 0.4 + 0.125 / 3),
    ),
    # E* = -1, the higher endpoint's energy, reached at a sample (t = 0.85).
    "barrier_fraction-1": (
        {"name": "barrier_fraction", "fraction": 1.0},
        0.32,
        (0.07, 0.85),
    ),
}
# Limit on the hand-built bounds' error, which is the rounding of the inputs
# and of eq. (1) to the dtype: the smallest {1, 2, 5} x 10^k at least 10 times
# the worst over HAND_CASES, CPU and A100 (2026-11-30; the worst in the
# comment).
HAND_BOUNDS_LIMIT = {torch.float64: 2e-15, torch.float32: 5e-7}  # 1.1e-16, 4.3e-8


@pytest.mark.parametrize("case", HAND_CASES)
def test_window_bounds_on_hand_built_samples(mb_path_cpu, device, dtype, case):
    """Test 4. Each window's bounds on hand-built samples, worked out by hand:
    clipping at both endpoints, a TS near t = 1, too few samples on a side,
    and an energy with a second stretch above E* that the window must leave
    out, on every device and dtype."""
    window, ts_time, expected = HAND_CASES[case]
    optimizer = ts_optimizer(
        mb_path_cpu, ts_region_loss={"names": ["E"], "window": window}
    )
    on_device = {"dtype": dtype, "device": device}
    times = torch.tensor(HAND_TIMES, **on_device)
    path = SimpleNamespace(
        ts_time=torch.tensor(ts_time, **on_device),
        ts_energy=torch.tensor([10.0], dtype=dtype),
        endpoint_energies=torch.tensor([[-5.0], [-1.0]], dtype=dtype),
        t_init=torch.tensor([[0.0]], **on_device),
        t_final=torch.tensor([[1.0]], **on_device),
    )
    samples = SamplesCache(
        time=times,
        energies=torch.tensor(HAND_ENERGIES, **on_device)[:, None],
        dEdt=torch.zeros_like(times),
    )
    t_i, t_f = optimizer.ts_region_loss.bounds(path, samples)
    for bound in (t_i, t_f):
        assert bound.shape == ()
        assert (bound.dtype, bound.device.type) == (dtype, device.type)
    torch.testing.assert_close(
        torch.stack([t_i, t_f]).cpu(),
        torch.tensor(expected, dtype=dtype),
        rtol=0.0,
        atol=HAND_BOUNDS_LIMIT[dtype],
    )


def test_endpoint_energies(mb_path_cpu):
    """Test 4. ``ts_search`` keeps the endpoint energies it compared the TS
    with; ``clear_ts`` clears them."""
    _window_step(mb_path_cpu, WINDOWS["fixed"])
    kept = mb_path_cpu.endpoint_energies
    fresh = _endpoint_energies(mb_path_cpu)
    assert kept.shape == (2, 1)
    assert kept.device == CPU
    assert (kept - fresh).abs().max() <= REFERENCE_TOL[
        torch.float64
    ] * fresh.abs().max()
    mb_path_cpu.clear_ts()
    assert mb_path_cpu.endpoint_energies is None


@pytest.mark.parametrize("integrate_gradient", [True, False])
def test_no_ts_skips_both_losses_once_per_step(caplog, integrate_gradient):
    """Test 5. On a path with no TS, both TS losses add nothing, their results
    are None, and each step counts one skip, however many losses are set. It
    checks wiring and compares two identical runs, so it uses the cheap
    tolerances (as test 3 of test_ts_time_loss.py does)."""
    path = make_path(NO_TS_IMAGES, "sphere", CPU, torch.float64)
    integrator_off = ts_integrator(CPU, integrate_gradient, **CHEAP_TOLERANCES)
    integrator_on = ts_integrator(CPU, integrate_gradient, **CHEAP_TOLERANCES)
    optimizer_off = ts_optimizer(path)
    optimizer_on = ts_optimizer(
        path, ts_time_loss={"names": ["F_mag"]}, **region_loss("fixed")
    )
    with caplog.at_level(logging.WARNING, logger="popcornn"):
        for _ in range(3):
            optimizer_off.optimization_step(path, integrator_off, update_path=False)
            grad_off = flat_grad(path)
            losses = optimizer_on.optimization_step(
                path, integrator_on, update_path=False
            )
            assert path.ts_time is None
            assert path.endpoint_energies is None
            assert torch.equal(flat_grad(path), grad_off)
            assert losses.ts is None
            assert losses.ts_region is None
    assert optimizer_on.ts_loss_skips == 3
    warnings = [r for r in caplog.records if TS_LOSS_SKIP_WARNING in r.getMessage()]
    assert [r.levelno for r in warnings] == [logging.WARNING]


@pytest.mark.parametrize("integrate_gradient", [True, False])
def test_zero_weight_region_loss_is_off(mb_path_cpu, integrate_gradient):
    """Test 5. With every region weight 0, the result is None and
    ``param.grad`` is the path gradient alone."""
    losses_off, grad_off = step_without_update(
        mb_path_cpu, ts_integrator(CPU, integrate_gradient)
    )
    losses_zero, grad_zero = step_without_update(
        mb_path_cpu,
        ts_integrator(CPU, integrate_gradient),
        **region_loss("fixed", ["E", "F_mag"], [0.0, 0.0]),
    )
    assert mb_path_cpu.ts_time is not None, "the test needs a path with a TS"
    assert losses_off.ts_region is None
    assert losses_zero.ts_region is None
    assert torch.equal(grad_zero, grad_off)


def test_zero_width_window_raises(mb_path_cpu, monkeypatch):
    """Test 5. A window that is not increasing is a bug: it raises, naming
    the window and the bounds, before padaquad is called."""
    point = torch.tensor(0.5, dtype=torch.float64)
    monkeypatch.setattr(
        TSRegionLoss, "bounds", lambda self, path, samples: (point, point)
    )
    with pytest.raises(
        ValueError,
        match=r"TS region window \{'name': 'fixed'.*\} gave the bounds \[0\.5, 0\.5\]",
    ):
        step_without_update(
            mb_path_cpu, ts_integrator(CPU, True), **region_loss("fixed")
        )


def _check_convergence_ignores_region(path: BasePath, integrate_gradient: bool):
    """Test 6's check. The threshold is put between the path norm and the
    total norm (path + region) in both orders; the stage converges exactly
    when the path norm is below it. Each threshold is set from probe steps,
    then checked on a fresh, identical step."""

    def integrator() -> PathIntegrator:
        return ts_integrator(path.device, integrate_gradient)

    def step_converged(threshold: float, **region) -> bool:
        optimizer = ts_optimizer(path, threshold=threshold, patience=1, **region)
        optimizer.optimization_step(path, integrator(), update_path=False)
        return optimizer.converged

    # The path gradient alone, and the region gradients of F_mag and E at
    # weight 1. With atol = 0, the region integral's mesh does not depend on
    # the weight, so its gradient scales with the weight.
    _, grad_path = step_without_update(path, integrator())
    _, _, grad_f = region_step(path, integrator(), **region_loss("fixed"))
    _, _, grad_e = region_step(path, integrator(), **region_loss("fixed", ["E"]))
    # Total above, path below: F_mag at a weight whose gradient is 10 times
    # the path gradient's norm. Total below, path above: E at the weight w*
    # that cancels the part of the path gradient along its region gradient.
    w_up = 10 * grad_path.norm().item() / grad_f.norm().item()
    w_star = -(grad_path @ grad_e).item() / (grad_e @ grad_e).item()
    for name, weight, total_is_larger in [("F_mag", w_up, True), ("E", w_star, False)]:
        region = region_loss("fixed", [name], [weight])
        losses, grad = step_without_update(path, integrator(), **region)
        path_norm, total_norm = losses.path_grad_norm.item(), grad.norm().item()
        assert (total_norm > path_norm) is total_is_larger, (
            name,
            path_norm,
            total_norm,
        )
        converged = step_converged(math.sqrt(path_norm * total_norm), **region)
        assert converged is total_is_larger, name


@pytest.mark.parametrize("integrate_gradient", [True, False])
def test_convergence_reads_only_the_path_norm(mb_path_cpu, integrate_gradient):
    """Test 6 on a fresh path."""
    _check_convergence_ignores_region(mb_path_cpu, integrate_gradient)


@pytest.mark.slow
@pytest.mark.parametrize("integrate_gradient", [True, False])
def test_convergence_reads_only_the_path_norm_on_converged_path(
    converged_path, integrate_gradient
):
    """Test 6 on a converged path, whose path norm is below the threshold."""
    _check_convergence_ignores_region(converged_path, integrate_gradient)


@pytest.mark.parametrize("integrate_gradient", [True, False])
def test_integrator_reports_its_own_gradient(mb_path_cpu, integrate_gradient):
    """Test 7. With ``param.grad`` already holding a gradient G, a call of
    ``integrate_path`` reports the same gradient and norm as on empty
    ``param.grad``, and leaves G plus that gradient in ``param.grad``."""
    path = mb_path_cpu
    params = trainable_params(path)

    def integrate():
        return PathIntegrator(
            path_integrand_names=["F_mag"],
            rtol=1e-2,
            atol=0.0,
            max_batch=500,
            runtime_checks=True,
            initial_mesh=starting_mesh(TEST_SEED),
            integrate_gradient=integrate_gradient,
            device=CPU,
            dtype=torch.float64,
        ).integrate_path(path, t_init=0.3, t_final=0.4)

    for p in params:
        p.grad = None
    alone = integrate()
    generator = torch.Generator().manual_seed(TEST_SEED)
    earlier = [torch.randn(p.shape, generator=generator, dtype=p.dtype) for p in params]
    for p, g in zip(params, earlier, strict=True):
        p.grad = g.clone()
    after = integrate()

    assert torch.equal(after.grad_integral, alone.grad_integral)
    assert torch.equal(after.grad_norm, alone.grad_norm)
    expected = torch.cat([g.reshape(-1) for g in earlier]) + alone.grad_integral
    assert torch.equal(flat_grad(path), expected)


@pytest.mark.parametrize("integrate_gradient", [True, False])
def test_integrator_keeps_the_earlier_gradient_when_padaquad_raises(
    mb_path_cpu, monkeypatch, integrate_gradient
):
    """Test 7. When padaquad raises partway through a call of
    ``integrate_path`` (here the integrand, on its second call), ``param.grad``
    is left holding the earlier gradient G: not lost, and without the call's
    partial gradient. With ``integrate_gradient=False`` the first call's
    backward pass has already added to ``param.grad`` when the second call
    raises (one gk7 panel per call, ``max_batch=7``, over [0, 1], whose
    starting mesh has 11 panels)."""
    path = mb_path_cpu
    params = trainable_params(path)
    integrator = PathIntegrator(
        path_integrand_names=["F_mag"],
        rtol=1e-2,
        atol=0.0,
        max_batch=7,
        runtime_checks=True,
        initial_mesh=starting_mesh(TEST_SEED),
        integrate_gradient=integrate_gradient,
        device=CPU,
        dtype=torch.float64,
    )
    integrate = integrator._solver.integrate
    partial_gradient = []

    def failing_integrate(f, **kwargs):
        calls = []

        def failing_f(t):
            calls.append(t)
            if len(calls) == 2:
                partial_gradient.append(
                    any(p.grad is not g for p, g in zip(params, earlier, strict=True))
                )
                raise ValueError("the integrand failed")
            return f(t)

        return integrate(failing_f, **kwargs)

    monkeypatch.setattr(integrator._solver, "integrate", failing_integrate)
    generator = torch.Generator().manual_seed(TEST_SEED)
    earlier = [torch.randn(p.shape, generator=generator, dtype=p.dtype) for p in params]
    for p, g in zip(params, earlier, strict=True):
        p.grad = g
    with pytest.raises(ValueError, match="the integrand failed"):
        integrator.integrate_path(path)

    assert partial_gradient == [not integrate_gradient]
    assert all(p.grad is g for p, g in zip(params, earlier, strict=True))


@pytest.mark.parametrize(
    ("keys", "match"),
    [
        (region_loss(), "ts_region_loss needs the TS"),
        (
            {"ts_time_loss": {"names": ["F_mag"]}, **region_loss()},
            "ts_time_loss and ts_region_loss need the TS",
        ),
    ],
    ids=["region", "both"],
)
def test_region_loss_needs_track_ts(mb_path_cpu, keys, match):
    """Test 8. A region loss in a stage with track_ts off raises when the
    stage is built, from the one check of every TS loss."""
    with pytest.raises(ValueError, match=match):
        ts_optimizer(mb_path_cpu, track_ts=False, **keys)


def test_region_loss_in_stage_with_flag_off_raises(cheap_integrator_params):
    """Test 8, through Popcornn: the stage is refused before it runs."""
    stage = mb_stage(cheap_integrator_params, track_ts=False, optimizer=region_loss())
    with pytest.raises(ValueError, match="track_ts is off"):
        mb_popcornn(quiet=True).optimize_path(stage)


_FORMS = r"ts_region_loss\.window must be one of"


@pytest.mark.parametrize(
    ("keys", "error", "match"),
    [
        ({"names": ["nope"]}, ValueError, "Unknown integrand"),
        ({"names": ["E", "F_mag"], "scales": [1.0]}, ValueError, "does not match"),
        ({"window": {"name": "nope"}}, ValueError, _FORMS),
        ({"window": {"name": ["fixed"]}}, ValueError, _FORMS),
        ({"window": None}, ValueError, _FORMS),
        ({"window": "fixed"}, ValueError, _FORMS),
        ({"window": {"name": "fixed"}}, ValueError, _FORMS),
        (
            {"window": {**WINDOWS["fixed"], "n_samples": 3}},
            ValueError,
            _FORMS,
        ),
        *[
            (
                {"window": {"name": name, parameter: value}},
                ValueError,
                f"needs {parameter} to be",
            )
            for name, parameter, value in [
                ("fixed", "half_width", 0.0),
                ("fixed", "half_width", -0.1),
                ("fixed", "half_width", math.inf),
                ("fixed", "half_width", True),
                ("fixed", "half_width", "0.1"),
                ("samples", "n_samples", 0),
                ("samples", "n_samples", 2.0),
                ("samples", "n_samples", True),
                ("energy", "delta_energy", 0.0),
                ("energy", "delta_energy", math.nan),
                ("barrier_fraction", "fraction", 0.0),
                ("barrier_fraction", "fraction", 1.5),
            ]
        ],
        *[
            (
                {key: value},
                ValueError,
                rf"ts_region_loss\.{key} must be a finite number >= 0",
            )
            for key in ("rtol", "atol")
            for value in (-1e-2, math.nan, math.inf, True, "1e-2", None)
        ],
        ({"schedulers": {}}, TypeError, "unexpected keyword"),
        ({"ts_range_loss_names": ["E"]}, TypeError, "unexpected keyword"),
    ],
)
def test_region_loss_config_errors(mb_path_cpu, keys, error, match):
    """Test 8. Bad ``ts_region_loss`` settings raise when the optimizer is built."""
    settings = {**region_loss("fixed")["ts_region_loss"], **keys}
    with pytest.raises(error, match=match):
        ts_optimizer(mb_path_cpu, ts_region_loss=settings)


def test_region_loss_must_be_a_dict(mb_path_cpu):
    """Test 8. A ``ts_region_loss`` that is not a dict raises, naming the key."""
    with pytest.raises(TypeError, match="ts_region_loss must be a dict"):
        ts_optimizer(mb_path_cpu, ts_region_loss="fixed")


@pytest.mark.parametrize(
    ("settings", "missing"),
    [
        ({"scales": [1.0], "window": WINDOWS["fixed"]}, "names"),
        ({"names": ["F_mag"]}, "window"),
    ],
    ids=["names", "window"],
)
def test_region_settings_missing_a_required_key_raise(mb_path_cpu, settings, missing):
    """Test 8. A ``ts_region_loss`` without its names or its window raises,
    naming the missing key."""
    with pytest.raises(
        TypeError, match=f"missing 1 required positional argument: '{missing}'"
    ):
        ts_optimizer(mb_path_cpu, ts_region_loss=settings)


def test_region_loss_refuses_a_stale_ts(mb_path_cpu):
    """Test 8. An integrator without samples runs no TS search, so the region
    loss would read a TS left over from an earlier step: the shared check
    raises."""
    integrator = ts_integrator(CPU, True, track_ts=False)
    optimizer = ts_optimizer(mb_path_cpu, **region_loss("fixed"))
    with pytest.raises(ValueError, match="build it with track_ts=True"):
        optimizer.optimization_step(mb_path_cpu, integrator, update_path=False)


@pytest.mark.parametrize("integrate_gradient", [True, False])
def test_region_integrator_settings(mb_path_cpu, integrate_gradient):
    """The region integrator has the
    region's integrands and tolerances, ``track_ts`` off, and every other
    setting from the main integrator, including the batch size the main
    integrator used. Each copied setting differs from ``PathIntegrator``'s
    default here, so leaving one out fails. Its terms are the loss's own term
    objects, not a second set built from the same settings. It is built once
    per optimizer."""
    main = ts_integrator(
        CPU,
        integrate_gradient,
        method="gk15",
        norm="max",
        max_batch=300,
        max_iter=6,
        trade_speed_for_memory=False,
        evaluation_buffer=2**20,
        result_device=None,
        record_evaluations=False,
        track_loss=True,
        loss_rtol=1e-3,
        loss_atol=1e-6,
    )
    optimizer = ts_optimizer(
        mb_path_cpu, **region_loss("fixed", ["E", "F_mag"], [0.5, 2.0])
    )
    optimizer.optimization_step(mb_path_cpu, main, update_path=False)
    region = optimizer.ts_region_loss.integrator
    for setting in (
        "method",
        "integrate_gradient",
        "norm",
        "max_iter",
        "trade_speed_for_memory",
        "evaluation_buffer",
        "result_device",
        "record_evaluations",
        "runtime_checks",
        "track_loss",
        "loss_rtol",
        "loss_atol",
        "device",
        "dtype",
    ):
        assert getattr(region, setting) == getattr(main, setting), setting
    assert torch.equal(region.initial_mesh, main.initial_mesh)
    assert region._state.max_batch == main._state.max_batch == 300
    assert region._terms is optimizer.ts_region_loss.terms
    assert [(t.name, t.scale) for t in region._terms] == [("E", 0.5), ("F_mag", 2.0)]
    assert (region.rtol, region.atol, region.track_ts) == (1e-2, 0.0, False)
    optimizer.optimization_step(mb_path_cpu, main, update_path=False)
    assert optimizer.ts_region_loss.integrator is region


@pytest.mark.parametrize("track_loss", [True, False])
def test_region_columns_and_metrics(
    tmp_path, capsys, cheap_integrator_params, track_loss
):
    """Test 9. In a two-stage run with the region loss in stage 0 only, stage
    0's table rows and metrics show the region's gradient norm and window,
    and its value when track_loss is on; stage 1 shows "—" and null."""
    mep = mb_popcornn(log_path=str(tmp_path), track_loss=track_loss)
    mep.optimize_path(
        mb_stage(cheap_integrator_params, n_iter=2, optimizer=region_loss("fixed")),
        mb_stage(cheap_integrator_params, n_iter=2),
    )
    rows = progress_table_rows(capsys.readouterr().out.splitlines())
    assert len(rows) == 4
    for row in rows[:2]:
        assert math.isfinite(float(row["tsr_grad"]))
        assert 0.0 <= float(row["tsr_t_i"]) < float(row["tsr_t_f"]) <= 1.0
        assert (row["tsr_loss"] != "—") is track_loss
    for row in rows[2:]:
        assert [row[c] for c in ("tsr_loss", "tsr_grad", "tsr_t_i", "tsr_t_f")] == [
            "—"
        ] * 4

    for row in stage_metrics(tmp_path, 0):
        assert isinstance(row["tsr_grad_norm"], float)
        assert 0.0 <= row["tsr_t_i"] < row["tsr_t_f"] <= 1.0
        assert isinstance(row["tsr_loss"], float) is track_loss
        assert row["ts_loss_skips"] == 0
    for row in stage_metrics(tmp_path, 1):
        assert [
            row[f] for f in ("tsr_loss", "tsr_grad_norm", "tsr_t_i", "tsr_t_f")
        ] == [None] * 4
