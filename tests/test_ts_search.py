"""``BasePath.ts_search``: the transition state (TS) is the highest peak of E(t)
strictly between the endpoints that is strictly higher than both endpoints;
otherwise the path has no TS and the five TS fields are ``None``.

Part 1 runs ``ts_search`` on samples built by hand from a straight-line path, so
every case is exact or off only by rounding. Part 2 runs it on the samples of a
real ``PathIntegrator`` call.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import pytest
import torch
from ase.constraints import FixAtoms
from ase.io import read
from scipy.optimize import brentq

from popcornn import Popcornn
from popcornn.integrator import PathIntegrator, SamplesCache
from popcornn.path import get_path
from popcornn.path.base_path import BasePath
from popcornn.potential import get_potential
from popcornn.potential.base_potential import BasePotential, PotentialOutput
from popcornn.tools import process_images
from popcornn.tools.images import Images
from tests import IMAGES_DIR, TEST_SEED, starting_mesh

if TYPE_CHECKING:
    from collections.abc import Callable

TS_FIELDS = ("ts_time", "ts_energy", "ts_force", "ts_force_mag", "barrier")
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
        forces = self.calculate_conservative_forces(
            energies, positions, create_graph=False
        )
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
    dEdt = -(out.forces * out.velocities).sum(dim=-1)
    return SamplesCache(time=time, energies=out.energies.detach(), dEdt=dEdt.detach())


def _search(
    path: BasePath, samples: SamplesCache, max_batch: int | None = None
) -> None:
    """Run ``ts_search`` after setting every field to a sentinel, so a field the
    search leaves unset fails the checks."""
    for name in (*TS_FIELDS, "n_peaks"):
        setattr(path, name, "unset")
    path.ts_search(samples, max_batch=max_batch)


def _assert_no_ts(path: BasePath, n_peaks: int) -> None:
    for name in TS_FIELDS:
        assert getattr(path, name) is None, f"{name} = {getattr(path, name)}"
    assert path.n_peaks == n_peaks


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

    assert np.isclose(ts_time, path.ts_time.item(), atol=1e-2, rtol=1e-4)
    assert np.isclose(ts_energy, path.ts_energy.item(), atol=1e-3)
    assert path.ts_force_mag.item() < 1e-3
    if degree in (2, 4):
        # The sample at t = 0.5 (s = 0 exactly) lies on the peak, where dE/dt = 0;
        # the interpolation returns that sample's time up to rounding.
        assert abs(path.ts_time.item() - 0.5) <= 2 * torch.finfo(path.dtype).eps * 0.5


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
    assert path.n_peaks == 1
    assert 0.0 < path.ts_time.item() < 1.0
    ends = path.forward(
        torch.tensor([0.0, 1.0], device=device, dtype=path.dtype),
        return_energies=True,
    ).energies[:, 0]
    assert path.ts_energy.item() > ends.max().item()
    assert path.barrier.item() > 0
    assert path.barrier.item() == path.ts_energy.item() - ends[0].item()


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
    one_call = {name: getattr(path, name) for name in TS_FIELDS}
    _search(path, samples, max_batch=max_batch)
    assert path.n_peaks == 2
    assert 0.5 < path.ts_time.item() < 1.0
    for name, value in one_call.items():
        assert torch.equal(getattr(path, name), value), name


def test_peak_between_the_first_two_samples_is_found(device):
    """With no sample at t = 0 (as with Gauss-Kronrod), a peak between the first
    two samples is bracketed. The search before this rule skipped that segment
    and reported t = 0 instead."""
    path = _line_path(near_end_profile, FORWARD, device)
    _search(path, _samples(path, [0.002, 0.01, *INTERIOR_TIMES]))
    assert path.n_peaks == 1
    assert 0.002 < path.ts_time.item() < 0.01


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


def _two_columns(s: torch.Tensor) -> torch.Tensor:
    return torch.cat([torch.sin(math.pi * s), 2 * torch.sin(math.pi * s)], dim=-1)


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
        (_two_columns, None, "one energy column"),
    ],
    ids=["nan_dEdt", "inf_dEdt", "nan_energy", "two_energy_columns"],
)
def test_bad_input_raises(profile, bad_dEdt, match, device):
    """A NaN must not read as "no TS", and more than one energy column has no
    single TS, so both raise instead of returning."""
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
    assert path.ts_time is not None
    t_ts = path.ts_time.item()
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
    """2.5: ``ts_force_norm`` and ``ts_force_mag`` are those of ``get_ts().get_forces()``, which zeroes fixed atoms.

    The path cannot move atoms fixed by ``FixAtoms``, so the force on them
    can stay large; ASE, NEB and Sella leave them out. Before, the progress
    table, the stage-end line, the metrics file and ``ts_force_mag`` included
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
    raw = path.ts_force.numpy().reshape(-1, 3)
    # The fixed atoms carry a large force, so the check below means something.
    assert np.linalg.norm(raw[fixed], axis=1).max() > 1.0

    forces = reaction_path.get_ts().get_forces()
    assert np.array_equal(forces[fixed], np.zeros((len(fixed), 3)))
    norm = np.linalg.norm(forces)
    fmax = np.linalg.norm(forces, axis=1).max()
    # get_ts evaluates the potential again at the TS, so the two agree up to
    # the rounding of that second evaluation.
    tol = {"rtol": 1e-12, "atol": 0}
    np.testing.assert_allclose(path.ts_metrics()["ts_force_norm"], norm, **tol)
    np.testing.assert_allclose(path.ts_force_mag.item(), fmax, **tol)
    assert path.ts_metrics()["ts_force_norm"] < np.linalg.norm(raw)

    # The stage-end line is written after a last TS search on the final path;
    # the progress table and the metrics file read the same ts_metrics on
    # each iteration's path.
    screen = capsys.readouterr().out.splitlines()
    assert screen[-1].endswith(f"ts_force_norm={norm:.4f}"), screen[-1]
