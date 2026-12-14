"""``BasePath.ts_search``: the transition state (TS) is the highest peak of E(t)
strictly between the endpoints that is strictly higher than both endpoints;
otherwise ``path.ts.found`` is False and its other fields, ``n_peaks`` aside,
are ``None``.

Part 1 runs ``ts_search`` on samples built by hand from a straight-line path, so
every case is exact or off only by rounding. Part 2 runs it on the samples of a
real ``PathIntegrator`` call.
"""

from __future__ import annotations

import dataclasses
import math
from typing import TYPE_CHECKING

import numpy as np
import pytest
import torch
from ase.constraints import FixAtoms
from ase.io import read
from scipy.optimize import brentq

from popcornn import Popcornn
from popcornn.integrator import PathIntegrator
from popcornn.path import SamplesCache, TSResult, get_path
from popcornn.path.base_path import BasePath
from popcornn.potential import get_potential
from popcornn.potential.base_potential import BasePotential, PotentialOutput
from popcornn.tools import process_images
from popcornn.tools.images import Images
from tests import IMAGES_DIR, TEST_SEED, starting_mesh, ts_integrator

if TYPE_CHECKING:
    from collections.abc import Callable

# Gauss-Kronrod-like sample times: none at t = 0 or t = 1.
INTERIOR_TIMES = [0.05 + 0.1 * k for k in range(10)]
NEAR_END = 0.005  # distance of the near-end profile's peak from s = 0
FORWARD = [[0.0, 0.0], [1.0, 0.0]]  # a straight line from these images has s = t
REVERSED = [[1.0, 0.0], [0.0, 0.0]]  # and from these, s = 1 - t


class ProfilePotential(BasePotential):
    """E = profile(s), where s is the sum of the coordinates."""

    def __init__(self, profile: Callable[[torch.Tensor], torch.Tensor], **kwargs):
        super().__init__(**kwargs)
        self.profile = profile

    def forward(self, positions: torch.Tensor) -> PotentialOutput:
        positions = positions.requires_grad_(True)
        energies = self.profile(positions.sum(dim=-1, keepdim=True))
        forces = self.calculate_conservative_forces(energies, positions)
        return PotentialOutput(energies=energies, forces=forces)


def near_end_profile(s: torch.Tensor) -> torch.Tensor:
    """Minima-like ends, f(0) = 0 and f(1) = -1, and a peak at s ≈ NEAR_END."""
    a = s / NEAR_END
    return -(1 - torch.cos(math.pi * s)) / 2 + 0.2 * a**2 * torch.exp(1 - a**2)


def _line_path(
    profile: Callable[[torch.Tensor], torch.Tensor],
    images: list[list[float]],
    device: torch.device,
    dtype: torch.dtype = torch.float64,
) -> BasePath:
    """A straight-line ``BasePath`` between the two ``images`` on ``profile``."""
    positions = torch.tensor(images, device=device, dtype=dtype)
    start, end = positions
    built = Images(image_type=dtype, positions=positions, fix_positions=None)
    path = BasePath(images=built, device=device, dtype=dtype)
    path.set_potential(
        ProfilePotential(profile, images=built, device=device, dtype=dtype)
    )
    path.get_positions = lambda t: start + (end - start) * t
    return path


def _samples(path: BasePath, times: list[float]) -> SamplesCache:
    """Samples at ``times`` from the path's own ``forward``, with
    dE/dt = -(F · v), the integrator's definition."""
    time = torch.tensor(times, device=path.device, dtype=path.dtype)
    out = path.forward(
        time, return_velocities=True, return_energies=True, return_forces=True
    )
    dEdt = SamplesCache.energy_slope(out.forces, out.velocities)
    return SamplesCache(time=time, energies=out.energies.detach(), dEdt=dEdt.detach())


def _search(
    path: BasePath, samples: SamplesCache, max_batch: int | None = None
) -> TSResult:
    """Run ``ts_search`` after setting ``path.ts`` to a sentinel, so a search
    that does not replace it fails the checks; check that it returned the
    object it stored."""
    path.ts = TSResult(found=True, n_peaks=-1)
    sentinel = path.ts
    ts = path.ts_search(samples, max_batch=max_batch)
    assert ts is path.ts
    assert ts is not sentinel
    return ts


def _assert_no_ts(path: BasePath, n_peaks: int) -> None:
    ts = path.ts
    assert not ts.found
    for field in dataclasses.fields(ts):
        if field.name not in ("found", "n_peaks"):
            assert getattr(ts, field.name) is None, field.name
    assert ts.n_peaks == n_peaks


# ---- Part 1: hand-built samples ------------------------------------------------


@pytest.mark.parametrize(
    ("degree", "ts_time", "ts_energy"),
    [(2, 0.5, 0.5), (3, 0.5 + (-1.0 / 3) / 2.0, 8.0 / 27), (4, 0.5, 0.375)],
)
def test_legendre_profiles(degree, ts_time, ts_energy, device):
    """Peaks of Legendre-like profiles on 13 samples including t = 0 and t = 1."""
    profiles = {
        2: lambda s: -1 * (3 * s**2 - 1) / 2.0,
        3: lambda s: (5 * s**3 - 2 * s**2 - 3 * s) / 2.0,
        4: lambda s: (35 * s**4 - 30 * s**2 + 3) / 8.0 - 0.75 * s**2,
    }
    # s = sum(x) runs from -1 to 1.
    path = _line_path(profiles[degree], [[-1.5, 1, -0.5], [-0.25, 0.25, 1]], device)
    _search(path, _samples(path, torch.linspace(0, 1, 13).tolist()))

    assert np.isclose(ts_time, path.ts.time.item(), atol=1e-2, rtol=1e-4)
    assert np.isclose(ts_energy, path.ts.energy.item(), atol=1e-3)
    assert path.ts.force_mag.item() < 1e-3
    if degree in (2, 4):
        # The sample at t = 0.5 (s = 0 exactly) lies on the peak, where dE/dt = 0;
        # the interpolation returns that sample's time up to rounding.
        assert abs(path.ts.time.item() - 0.5) <= 2 * torch.finfo(path.dtype).eps * 0.5


@pytest.mark.parametrize(
    "profile",
    [lambda s: s, lambda s: -s, lambda s: (s - 0.5) ** 2],
    ids=["rising", "falling", "dip"],
)
def test_no_peak_gives_no_ts(profile, device):
    path = _line_path(profile, FORWARD, device)
    _search(path, _samples(path, INTERIOR_TIMES))
    _assert_no_ts(path, n_peaks=0)


@pytest.mark.parametrize(
    "images", [FORWARD, REVERSED], ids=["below_start", "between_start_and_end"]
)
def test_peak_below_an_endpoint_gives_no_ts(images, device):
    """f has a dip at s ≈ 0.276 and a peak at s ≈ 0.724 with f = 0.724, between
    f(1) = 0 and f(0) = 1: forward the peak is below the start; reversed it is
    above the start and below the end."""
    path = _line_path(lambda s: 1 - 6 * s + 15 * s**2 - 10 * s**3, images, device)
    _search(path, _samples(path, INTERIOR_TIMES))
    _assert_no_ts(path, n_peaks=1)


def test_peak_level_with_an_endpoint_gives_no_ts(device):
    """f = -s (s - 1/2)^2: f(0) = 0 and a peak at s = 1/2 with f = 0, both exact.
    The sample at t = 1/2 has dE/dt = 0, and with dyadic times the interpolation
    returns exactly t = 1/2, so the peak's energy equals the start's exactly."""
    path = _line_path(lambda s: -s * (s - 0.5) ** 2, FORWARD, device)
    _search(path, _samples(path, [k / 8 for k in range(1, 8)]))
    _assert_no_ts(path, n_peaks=1)
    energies = path.forward(
        torch.tensor([0.0, 0.5], device=device, dtype=path.dtype),
        return_energies=True,
    ).energies
    assert energies[0, 0] == energies[1, 0]


@pytest.mark.parametrize(
    "images", [FORWARD, REVERSED], ids=["end_higher", "start_higher"]
)
def test_peak_above_both_endpoints_is_the_ts(images, device):
    """f = sin(pi s) + s/2: f(0) = 0, f(1) = 0.5, and a peak near s = 0.55."""
    path = _line_path(lambda s: torch.sin(math.pi * s) + s / 2, images, device)
    _search(path, _samples(path, INTERIOR_TIMES))
    assert path.ts.n_peaks == 1
    assert 0.0 < path.ts.time.item() < 1.0
    ends = path.forward(
        torch.tensor([0.0, 1.0], device=device, dtype=path.dtype),
        return_energies=True,
    ).energies[:, 0]
    assert path.ts.energy.item() > ends.max().item()
    assert path.ts.barrier.item() > 0
    assert path.ts.barrier.item() == path.ts.energy.item() - ends[0].item()


@pytest.mark.parametrize("max_batch", [None, 1, 3])
def test_higher_of_two_peaks_is_the_ts(max_batch, device):
    """f = (1 + s) sin^2(2 pi s): peaks near s = 0.25 (f ≈ 1.25) and s = 0.75
    (f ≈ 1.75), with a dip at s = 0.5 between them. The search evaluates 4
    points (both ends and both peaks); in calls of ``max_batch`` points it gives
    exactly the TS of one call, since the profile is evaluated point by point."""
    path = _line_path(
        lambda s: (1 + s) * torch.sin(2 * math.pi * s) ** 2, FORWARD, device
    )
    samples = _samples(path, INTERIOR_TIMES)
    path.ts_search(samples)
    one_call = path.ts_search(samples)
    _search(path, samples, max_batch=max_batch)
    assert path.ts.n_peaks == 2
    assert 0.5 < path.ts.time.item() < 1.0
    for field in ("time", "positions", "velocities", "energy", "force", "force_mag"):
        assert torch.equal(getattr(path.ts, field), getattr(one_call, field)), field


def test_peak_between_the_first_two_samples_is_found(device):
    """With no sample at t = 0 (as with Gauss-Kronrod), a peak between the first
    two samples is bracketed. The search before this rule skipped that segment
    and reported t = 0 instead."""
    path = _line_path(near_end_profile, FORWARD, device)
    _search(path, _samples(path, [0.002, 0.01, *INTERIOR_TIMES]))
    assert path.ts.n_peaks == 1
    assert 0.002 < path.ts.time.item() < 0.01


@pytest.mark.parametrize(
    ("profile", "index", "noise"),
    [(lambda s: s, -1, -1e-12), (lambda s: -s, 0, 1e-12)],
    ids=["rising_noise_at_t1", "falling_noise_at_t0"],
)
def test_sign_noise_at_an_endpoint_sample_is_ignored(profile, index, noise, device):
    """Samples at t = 0 and t = 1 (as with Clenshaw-Curtis and Runge-Kutta). A
    dE/dt of the wrong sign at an endpoint (negative at t = 1 on a rising path,
    positive at t = 0 on a falling one) is rounding noise at a minimum, not a
    peak: samples at the endpoints are not scanned. The TS fields alone cannot
    show this (a candidate at an endpoint is not above its energy), so n_peaks
    does."""
    path = _line_path(profile, FORWARD, device)
    samples = _samples(path, torch.linspace(0, 1, 9).tolist())
    samples.dEdt[index] = noise
    _search(path, samples)
    _assert_no_ts(path, n_peaks=0)


@pytest.mark.parametrize(
    ("profile", "bad_dEdt", "match"),
    [
        (lambda s: torch.sin(math.pi * s), float("nan"), "dEdt has NaN or inf"),
        (lambda s: torch.sin(math.pi * s), float("inf"), "dEdt has NaN or inf"),
        (  # NaN only at s = 0, so the samples are finite and E(t=0) is not
            lambda s: torch.sin(math.pi * s) + torch.where(s == 0, math.nan, 0.0),
            None,
            "energy at t=0, t=1 or a peak is NaN or inf",
        ),
    ],
    ids=["nan_dEdt", "inf_dEdt", "nan_energy"],
)
def test_bad_input_raises(profile, bad_dEdt, match, device):
    """A NaN must not read as "no TS", so it raises instead of returning."""
    path = _line_path(profile, FORWARD, device)
    samples = _samples(path, INTERIOR_TIMES)
    if bad_dEdt is not None:
        samples.dEdt[0] = bad_dEdt  # far from the peak near t = 0.5
    with pytest.raises(ValueError, match=match):
        path.ts_search(samples)


# ---- Part 2: samples from PathIntegrator ---------------------------------------

# Limits on |t_TS - t_ref| for the near-end TS: the smallest {1,2,5}x10^k at least
# 10 times the worst error over starting_mesh(0..9), measured 2026-11-29 on CPU
# with padaquad 2.0.0. The error is that of the
# linear interpolation within a bracket, so it grows with the width of the panel
# that rtol=1.0 leaves near the end; float32 accepts much wider panels there. In
# float32 gk7 with the TS near the start, starting_mesh(5) finds no TS (the
# interpolation lands past the peak, below E(0)), so that limit comes from the
# other nine meshes.
NEAR_END_TIME_LIMIT = {
    (torch.float32, "gk7", "start"): 0.1,  # worst 6.9e-3
    (torch.float32, "gk7", "end"): 0.1,  # worst 9.4e-3
    (torch.float32, "gk21", "start"): 1e-2,  # worst 9.6e-4
    (torch.float32, "gk21", "end"): 1e-2,  # worst 7.9e-4
    (torch.float64, "gk7", "start"): 5e-3,  # worst 4.73e-4
    (torch.float64, "gk7", "end"): 5e-3,  # worst 4.73e-4
    (torch.float64, "gk21", "start"): 2e-3,  # worst 1.64e-4
    (torch.float64, "gk21", "end"): 5e-4,  # worst 3.85e-5
}


def _near_end_peak() -> float:
    """The peak s of ``near_end_profile``: the root of df/ds, by autograd of the
    profile itself in float64."""

    def slope(s: float) -> float:
        s_t = torch.tensor(s, dtype=torch.float64, requires_grad=True)
        return float(torch.autograd.grad(near_end_profile(s_t), s_t)[0])

    return brentq(slope, 0.5 * NEAR_END, 1.5 * NEAR_END, xtol=1e-15)


@pytest.mark.parametrize("end", ["start", "end"])
@pytest.mark.parametrize("method", ["gk7", "gk21"])
def test_ts_near_an_end_through_the_integrator(end, method, dtype):
    """A TS 0.005 from an end, at the examples' tolerances, is found strictly
    inside (0, 1) and near the true peak."""
    images = process_images(
        FORWARD if end == "start" else REVERSED, device="cpu", dtype=dtype
    )
    path = get_path("mlp", images=images, device="cpu", dtype=dtype)
    path.set_potential(
        ProfilePotential(near_end_profile, images=images, device="cpu", dtype=dtype)
    )
    with torch.no_grad():  # zero weights give the straight line: s = t or 1 - t
        for p in path.parameters():
            p.zero_()
    integrator = PathIntegrator(
        method=method,
        loss_names="pvre",
        rtol=1.0,
        atol=0.0,
        max_batch=500,
        runtime_checks=True,
        initial_mesh=starting_mesh(TEST_SEED),
        track_ts=True,
        device="cpu",
        dtype=dtype,
    )
    path.ts_search(integrator.integrate_path(path).samples)

    s_ref = _near_end_peak()
    t_ref = s_ref if end == "start" else 1 - s_ref
    assert path.ts.found
    t_ts = path.ts.time.item()
    assert 0.0 < t_ts < 1.0
    assert abs(t_ts - t_ref) <= NEAR_END_TIME_LIMIT[(dtype, method, end)], (
        f"t_TS = {t_ts}, reference {t_ref}"
    )


@pytest.mark.parametrize("method", ["gk7", "gk21", "cc9", "dopri5", "adaptive_heun"])
def test_no_peak_through_the_integrator(method, dtype, cheap_integrator_params):
    """The sphere from its minimum at the origin to (1, 1) rises all the way: no
    TS with any quadrature method, with or without samples at t = 0 and t = 1."""
    images = process_images([[0.0, 0.0], [1.0, 1.0]], device="cpu", dtype=dtype)
    path = get_path("mlp", images=images, device="cpu", dtype=dtype)
    path.set_potential(
        get_potential("sphere", images=images, device="cpu", dtype=dtype)
    )
    # Precondition: E(t) strictly increases, so the path has no peak.
    grid = torch.linspace(0, 1, 10001, dtype=dtype)
    energies = path(grid, return_energies=True).energies[:, 0].detach()
    assert (energies[1:] > energies[:-1]).all()

    integrator = PathIntegrator(
        **{
            **cheap_integrator_params,
            "method": method,
            "loss_names": "pvre",
            "integrate_gradient": False,
            "track_ts": True,
            "device": "cpu",
            "dtype": dtype,
        }
    )
    _search(path, integrator.integrate_path(path).samples)
    _assert_no_ts(path, n_peaks=0)


def test_ts_force_metrics_leave_out_fixed_atoms(capsys, cheap_integrator_params):
    """2.5: ``ts_force_norm`` and ``ts.force_mag`` are those of ``ts_to_atoms(path.ts).get_forces()``, which zeroes fixed atoms.

    The path cannot move atoms fixed by ``FixAtoms``, so the force on them
    can stay large; ASE, NEB and Sella leave them out. Before, the progress
    table, the stage-end line, the metrics file and ``ts.force_mag`` included
    them (``ts_force_norm`` 310 instead of 203 on this run).
    """
    fixed = [0, 1, 2, 3, 4]
    frames = read(str(IMAGES_DIR / "hard.xyz"), index=":")
    frames[-1].positions[fixed] = frames[0].positions[fixed]
    for atoms in frames:
        atoms.set_constraint(FixAtoms(indices=fixed))
    reaction_path = Popcornn(
        images=frames,
        path_params={"name": "mlp", "width": 8, "depth": 2},
        device="cpu",
        dtype="float64",
    )
    reaction_path.optimize_path(
        {
            "potential_params": {"name": "morse"},
            "integrator_params": {
                **cheap_integrator_params,
                "integrate_gradient": False,
                "loss_names": ["pvre"],
            },
            "optimizer_params": {"optimizer": {"name": "adam", "lr": 0.01}},
            "num_optimizer_iterations": 2,
            "track_ts": True,
        }
    )
    path = reaction_path.path
    raw = path.ts.force.numpy().reshape(-1, 3)
    # The fixed atoms carry a large force, so the check below means something.
    assert np.linalg.norm(raw[fixed], axis=1).max() > 1.0

    atoms = reaction_path.ts_to_atoms(path.ts)
    # Without a calculator, the Atoms freeze the search's own values: the path
    # is not evaluated again. ASE stores velocities as momenta, so they come
    # back to within rounding.
    n_atoms = len(atoms)
    np.testing.assert_array_equal(
        atoms.positions, path.ts.positions.numpy().reshape(n_atoms, 3)
    )
    np.testing.assert_allclose(
        atoms.get_velocities(),
        path.ts.velocities.numpy().reshape(n_atoms, 3),
        rtol=1e-12,
        atol=0,
    )
    assert atoms.get_potential_energy() == path.ts.energy.item()
    np.testing.assert_array_equal(atoms.calc.results["forces"], raw)
    forces = atoms.get_forces()
    assert np.array_equal(forces[fixed], np.zeros((len(fixed), 3)))
    norm = np.linalg.norm(forces)
    fmax = np.linalg.norm(forces, axis=1).max()
    # ts_to_atoms freezes the search's own energy and force, so the two agree
    # up to the rounding of the sum.
    tol = {"rtol": 1e-12, "atol": 0}
    np.testing.assert_allclose(path.ts.metrics()["ts_force_norm"], norm, **tol)
    np.testing.assert_allclose(path.ts.force_mag.item(), fmax, **tol)
    assert path.ts.metrics()["ts_force_norm"] < np.linalg.norm(raw)

    # The stage-end line is written after a last TS search on the final path;
    # the progress table and the metrics file read the same ts.metrics() on
    # each iteration's path.
    screen = capsys.readouterr().out.splitlines()
    assert screen[-1].endswith(f"ts_force_norm={norm:.4f}"), screen[-1]


# ---- Part 3: the TSResult, and ts_search(time=...) ----------------------------

# Limit on the relative difference between the TS found from the integrator's
# samples and from ts_search(time=those sample times): the path is evaluated in
# batches of a different size than in the integral, so the rounding differs. The
# smallest {1, 2, 5} x 10^k at least 10 times the worst over starting_mesh(0..9)
# and the TSResult fields below, A100, 2026-12-13: 1.3e-16 (float64) and, in
# float32, 2.2e-6 (the force, the worst over meshes 0-9; the energy 1.5e-6).
# The same on the CPU in float64: 0.
TIME_MODE_LIMIT = {torch.float64: 2e-15, torch.float32: 5e-5}
TS_ARRAYS = ("time", "positions", "velocities", "energy", "force", "force_mag")


@pytest.mark.parametrize("max_batch", [None, 7])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_time_mode_finds_the_ts_of_the_samples_mode(seed, max_batch, mb_path):
    """``ts_search(time=integrator's sample times)`` finds the TS of
    ``ts_search(integrator's samples)``, in one call or in batches."""
    path = mb_path
    integrator = ts_integrator(path.device, False, mesh_seed=seed, dtype=path.dtype)
    samples = integrator.integrate_path(path).samples
    from_samples = path.ts_search(samples)
    assert from_samples.found
    from_time = path.ts_search(time=samples.time, max_batch=max_batch)
    assert path.ts is from_time
    assert from_time.found
    assert from_time.n_peaks == from_samples.n_peaks
    for field in TS_ARRAYS:
        expected, got = getattr(from_samples, field), getattr(from_time, field)
        assert got.shape == expected.shape, field
        assert got.device == expected.device, field
        torch.testing.assert_close(
            got,
            expected,
            rtol=TIME_MODE_LIMIT[path.dtype],
            atol=0.0,
            msg=lambda message, field=field: f"{field}: {message}",
        )


def test_time_mode_sorts_its_points_and_needs_no_integrator(device):
    """Points in any order give the TS of the sorted points; a profile of one
    peak is found from a plain grid."""
    path = _line_path(lambda s: torch.sin(math.pi * s) + s / 2, FORWARD, device)
    grid = torch.linspace(0, 1, 11, dtype=path.dtype, device=device)
    ts = path.ts_search(time=grid)
    shuffled = path.ts_search(time=grid[torch.randperm(len(grid))])
    assert ts.found
    for field in TS_ARRAYS:
        assert torch.equal(getattr(shuffled, field), getattr(ts, field)), field
    # The peak of sin(pi s) + s/2 is at cos(pi s) = -1/(2 pi), s = 0.5 + 0.0507.
    assert abs(ts.time.item() - 0.5507) < 1e-2


def test_a_ts_result_holds_the_state_at_the_ts(device):
    """``positions`` and ``velocities`` are the path's at the TS time, with the
    shapes, devices and detached state the fields promise, and no TS gives
    ``found=False`` with every other field but ``n_peaks`` None."""
    path = _line_path(lambda s: torch.sin(math.pi * s) + s / 2, FORWARD, device)
    _assert_no_ts(path, n_peaks=None)
    assert path.ts.metrics() == dict.fromkeys(
        ("barrier", "ts_force_norm", "ts_time", "n_peaks")
    )
    ts = path.ts_search(time=torch.linspace(0, 1, 11, dtype=path.dtype, device=device))
    assert ts is path.ts
    assert ts.found
    at_ts = path.forward(ts.time.reshape(1), return_velocities=True)
    # The straight line has exactly x = x0 + t (x1 - x0), v = x1 - x0.
    assert ts.positions.shape == ts.velocities.shape == ts.force.shape == (2,)
    for field, expected in (
        ("positions", at_ts.positions[0]),
        ("velocities", at_ts.velocities[0]),
    ):
        value = getattr(ts, field)
        assert value.device.type == "cpu"
        assert not value.requires_grad
        torch.testing.assert_close(value, expected.detach().cpu(), rtol=1e-14, atol=0.0)
    assert ts.energy.shape == ts.barrier.shape == (1,)
    assert ts.endpoint_energies.shape == (2, 1)
    assert ts.force_mag.shape == ts.force_norm.shape == ()
    assert ts.time.device == path.t_init.device
    assert ts.time.shape == ()
    assert ts.metrics() == {
        "barrier": ts.barrier.item(),
        "ts_force_norm": ts.force.norm().item(),
        "ts_time": ts.time.item(),
        "n_peaks": ts.n_peaks,
    }

    flat = _line_path(lambda s: s, FORWARD, device)
    no_ts = flat.ts_search(
        time=torch.linspace(0, 1, 11, dtype=flat.dtype, device=device)
    )
    assert no_ts is flat.ts
    _assert_no_ts(flat, n_peaks=0)


def test_a_search_replaces_the_previous_ts_and_an_error_keeps_it(device):
    """Each search stores a new ``TSResult``; one that raises leaves the
    previous result as it was."""
    path = _line_path(lambda s: torch.sin(math.pi * s) + s / 2, FORWARD, device)
    first = path.ts_search(
        time=torch.linspace(0, 1, 11, dtype=path.dtype, device=device)
    )
    assert (
        path.ts_search(time=torch.linspace(0, 1, 21, dtype=path.dtype, device=device))
        is not first
    )
    kept = path.ts
    with pytest.raises(ValueError, match="at least 2"):
        path.ts_search(time=torch.tensor([0.5], dtype=path.dtype, device=device))
    assert path.ts is kept


def test_a_failure_while_building_the_ts_keeps_the_previous_ts(monkeypatch, device):
    """The result is built whole and stored last: when the velocity at the TS
    fails (for example out of memory), ``path.ts`` is still the previous object
    and not a half-filled ``found=True`` one."""
    path = _line_path(lambda s: torch.sin(math.pi * s) + s / 2, FORWARD, device)
    samples = _samples(path, INTERIOR_TIMES)
    previous = path.ts_search(samples)

    def out_of_memory(*args, **kwargs):
        raise RuntimeError("CUDA out of memory (simulated)")

    monkeypatch.setattr(path, "calculate_velocities", out_of_memory)
    with pytest.raises(RuntimeError, match="out of memory"):
        path.ts_search(samples)
    assert path.ts is previous
    assert previous.found
    assert previous.velocities is not None


@pytest.mark.parametrize("call", ["samples", "time"])
def test_ts_search_refuses_inference_mode(call, device):
    """Under ``torch.inference_mode()`` the autograd Jacobian that gives the
    velocities returns zeros, so the search would report no TS; it raises and
    keeps ``path.ts``."""
    path = _line_path(lambda s: torch.sin(math.pi * s) + s / 2, FORWARD, device)
    samples = _samples(path, INTERIOR_TIMES)
    kwargs = {"samples": samples} if call == "samples" else {"time": samples.time}
    kept = path.ts
    with torch.inference_mode(), pytest.raises(ValueError, match="inference_mode"):
        path.ts_search(**kwargs)
    assert path.ts is kept
    assert path.ts_search(**kwargs).found


def test_a_time_that_requires_grad_gives_a_detached_ts(device):
    """``TSResult`` promises detached tensors, also for a ``time`` with a graph."""
    path = _line_path(lambda s: torch.sin(math.pi * s) + s / 2, FORWARD, device)
    grid = torch.linspace(0, 1, 11, dtype=path.dtype, device=device)
    ts = path.ts_search(time=grid.requires_grad_(True))
    assert ts.found
    for field in (*TS_ARRAYS, "force_norm", "barrier", "endpoint_energies"):
        value = getattr(ts, field)
        assert not value.requires_grad, field
        assert value.grad_fn is None, field


def test_two_ts_results_compare_by_identity(device):
    """Comparing results must not try to turn a tensor comparison into a bool."""
    path = _line_path(lambda s: torch.sin(math.pi * s) + s / 2, FORWARD, device)
    grid = torch.linspace(0, 1, 11, dtype=path.dtype, device=device)
    first = path.ts_search(time=grid)
    second = path.ts_search(time=grid)
    assert first.found
    assert second.found
    assert first == first
    assert first != second


@pytest.mark.parametrize("call", ["samples", "time"])
@pytest.mark.parametrize("max_batch", [0, -1, 2.0, True, "3"])
def test_ts_search_rejects_a_bad_max_batch(max_batch, call, device):
    """``max_batch`` is None or an integer >= 1; 0 used to mean "all points"
    and -1 raised a ``RuntimeError`` from ``torch.split``."""
    path = _line_path(lambda s: torch.sin(math.pi * s), FORWARD, device)
    samples = _samples(path, INTERIOR_TIMES)
    kwargs = {"samples": samples} if call == "samples" else {"time": samples.time}
    kept = path.ts
    with pytest.raises(ValueError, match=r"max_batch must be None or an integer >= 1"):
        path.ts_search(max_batch=max_batch, **kwargs)
    assert path.ts is kept


def _times(values, path: BasePath) -> torch.Tensor:
    return torch.tensor(values, dtype=path.dtype, device=path.device)


@pytest.mark.parametrize(
    ("make_time", "match"),
    [
        (lambda path: _times([[0.2, 0.4], [0.6, 0.8]], path), "1-D .* at least 2"),
        (lambda path: _times([0.5], path), "1-D .* at least 2"),
        (lambda path: _times([], path), "1-D .* at least 2"),
        (lambda path: _times([0.2, math.nan, 0.8], path), "NaN or inf"),
        (lambda path: _times([0.2, math.inf], path), "NaN or inf"),
        (lambda path: _times([-0.1, 0.5], path), r"must lie in \[0, 1\]"),
        (lambda path: _times([0.5, 1.1], path), r"must lie in \[0, 1\]"),
    ],
    ids=["2d", "one_point", "empty", "nan", "inf", "below_t_init", "above_t_final"],
)
def test_ts_search_rejects_a_bad_time(make_time, match, device):
    path = _line_path(lambda s: torch.sin(math.pi * s), FORWARD, device)
    with pytest.raises(ValueError, match=match):
        path.ts_search(time=make_time(path))


def test_ts_search_rejects_a_bad_call(device):
    path = _line_path(lambda s: torch.sin(math.pi * s), FORWARD, device)
    samples = _samples(path, INTERIOR_TIMES)
    time = _times(INTERIOR_TIMES, path)
    with pytest.raises(ValueError, match=r"exactly one of samples.*got neither"):
        path.ts_search()
    with pytest.raises(ValueError, match=r"exactly one of samples.*got both"):
        path.ts_search(samples, time=time)
    with pytest.raises(ValueError, match="same length; got 10, 9 and 10"):
        path.ts_search(SamplesCache(samples.time, samples.energies[:-1], samples.dEdt))
    with pytest.raises(ValueError, match="same length; got 9, 10 and 10"):
        path.ts_search(SamplesCache(samples.time[:-1], samples.energies, samples.dEdt))


@pytest.mark.parametrize("call", ["samples", "time"])
def test_ts_search_without_a_potential_raises(call, device):
    """Without a potential there are no energies to search: both modes refuse,
    and the message says to attach one."""
    path = _line_path(lambda s: torch.sin(math.pi * s), FORWARD, device)
    samples = _samples(path, INTERIOR_TIMES)
    path.potential = None
    kwargs = {"samples": samples} if call == "samples" else {"time": samples.time}
    with pytest.raises(ValueError, match=r"set_potential"):
        path.ts_search(**kwargs)
