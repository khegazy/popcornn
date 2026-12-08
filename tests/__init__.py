"""popcornn test suite: shared constants and helpers for the test modules."""

from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes

from popcornn import Popcornn
from popcornn.optimization.optimizer import PathOptimizer
from popcornn.paths import get_path
from popcornn.potentials import get_potential
from popcornn.potentials.lennard_jones import LennardJones
from popcornn.tools import Images, PathIntegrator, process_images

if TYPE_CHECKING:
    from popcornn.optimization.optimizer import StepLosses
    from popcornn.paths.base_path import BasePath

# Test data, found relative to this package so tests run from any directory.
IMAGES_DIR = Path(__file__).parent / "images"

# PathIntegrator tolerances for tests that check wiring (shapes, flags, call
# arguments, batch sizes), not accuracy; far too loose for numerical checks.
# Used by conftest.cheap_integrator_params and by test-specific settings.
CHEAP_TOLERANCES = {"rtol": 1e-2, "atol": 1e-2}

# Seed of torch's global generator at the start of every test (conftest.py).
TEST_SEED = 0

# Limit for comparing a computation with an independent closed-form or explicit
# reference that differs from it only by rounding, relative to the reference's
# largest value. Used by test_potentials.py (pair potentials against a pair loop),
# test_integrator_gradient.py (the sphere's exact pvre loss and gradient) and
# test_ts_time_loss.py (the TS loss's gradient against autograd by hand; measured
# worst 0 in float64 and float32 over starting_mesh(0..9), CPU and A100, 2026-11-30)
# and test_custom_integrands.py (a barrier TS loss against the TS search's barrier;
# measured 0 in float64 and float32, CPU and A100, 2026-12-01).
# Measured worst for the pair potentials, CPU and A100 (2026-11-14): float64
# 1.7e-15, float32 1.4e-6. The float32 value assumes coordinates within a few
# Angstrom of the origin.
REFERENCE_TOL = {torch.float64: 1e-10, torch.float32: 2e-5}

# Limit on the difference between param.grad with the TS losses on, and
# param.grad without them plus the losses' own gradients, in float64, relative
# to the largest entry of the path gradient (test_ts_time_loss.py) or of all
# the terms (test_ts_region_loss.py). The two runs compute the path
# integral identically, so the only error is the rounding of the additions and
# subtractions. Measured worst over starting_mesh(0..9), both gradient modes,
# CPU (2026-11-30): 5.4e-17 in test_ts_time_loss.py (the TS loss) and 9.9e-17
# in test_ts_region_loss.py (the region loss, with and without the TS loss).
ADDITION_ROUNDING_LIMIT = 1e-15

# Images for the sphere potential from its minimum at the origin: the energy
# rises all the way along the path, so the path has no TS. Used by
# test_ts_end_to_end.py and test_ts_time_loss.py.
NO_TS_IMAGES = [[0.0, 0.0], [1.0, 1.0]]
# The part of Popcornn.get_ts's message that names a path without a peak.
NO_TS_MESSAGE = "no peak between its endpoints that is higher than both endpoints"
# The part of PathOptimizer's warning on the first step of a stage whose path
# has no TS, when a TS loss is set.
TS_LOSS_SKIP_WARNING = "the path has no transition state, so the TS losses are skipped"

# Muller-Brown: the 2-image file of make_path's tests, and the endpoints of the
# 2-image Popcornn runs of mb_popcornn.
MB_IMAGES = str(IMAGES_DIR / "muller_brown.json")
MB_ENDPOINTS = [[-0.558, 1.442], [0.623, 0.028]]


def make_path(
    images: str,
    potential: str,
    device: torch.device,
    dtype: torch.dtype,
    name: str = "mlp",
    **path_kwargs,
) -> BasePath:
    """A path between the images in ``images``, with its potential attached.

    The same three steps as ``Popcornn`` (``process_images``, ``get_path``,
    ``set_potential``), without the optimizer around them. The path's weights
    come from torch's global generator, which the conftest seeds per test.

    Parameters
    ----------
    images : str
        Image file, normally ``str(IMAGES_DIR / "<file>")``.
    potential : str
        Potential name for ``get_potential``.
    device, dtype
        Where and in what precision to build everything.
    name : str, default "mlp"
        Path name for ``get_path``.
    **path_kwargs
        Further ``get_path`` arguments, for example ``width``.

    Returns
    -------
    BasePath
        The path, with ``set_potential`` already called.
    """
    processed = process_images(images, device=device, dtype=dtype)
    path = get_path(name, images=processed, device=device, dtype=dtype, **path_kwargs)
    path.set_potential(
        get_potential(potential, images=processed, device=device, dtype=dtype)
    )
    return path


def starting_mesh(seed: int) -> torch.Tensor:
    """A fixed, irregular starting mesh on [0, 1] for ``PathIntegrator(initial_mesh=...)``.

    It is exactly the mesh padaquad 2.0 draws for itself after
    ``torch.manual_seed(seed)`` (``_setup_initial_mesh`` with its default
    ``N_init_steps=13``; ``tests/test_conftest.py`` checks this), but drawn from
    a local generator, so torch's global generator is never touched: 3 equal
    segments, each with 4 sorted random points; the first segment is shifted
    to start at 0 and the last to end at 1, giving 12 points (11 subintervals).
    Irregular on purpose: an evenly spaced mesh can put a corner of the
    integrand (for example t = 0.5 on the sphere path) on a panel boundary and
    integrate it exactly, which hides quadrature errors.

    Parameters
    ----------
    seed : int
        Seed of the local generator; each seed gives a different mesh.

    Returns
    -------
    torch.Tensor
        Strictly increasing times, shape [12, 1], float64, on the CPU.
    """
    generator = torch.Generator().manual_seed(seed)
    n_segments, points_per_segment = 3, 4
    lo = torch.zeros(1, dtype=torch.float64)
    hi = torch.ones(1, dtype=torch.float64)
    # Same operations, in the same order, as padaquad's fresh mesh, so the
    # result is bit-identical (padaquad draws float32 numbers with torch.rand).
    dt = (hi - lo) / n_segments
    mesh = lo + dt * torch.arange(n_segments)[:, None, None]
    offsets = dt * torch.rand((n_segments, points_per_segment, 1), generator=generator)
    mesh = mesh + torch.sort(offsets, dim=1)[0]
    mesh[0] += lo - mesh[0, 0]
    mesh[-1] += hi - mesh[-1, -1]
    mesh = torch.flatten(mesh, start_dim=0, end_dim=1)
    mesh[0] = lo
    mesh[-1] = hi
    if not torch.all(mesh[1:] > mesh[:-1]):
        msg = f"starting_mesh({seed}) is not strictly increasing; choose another seed."
        raise ValueError(msg)
    return mesh


def cheap_integrator_settings() -> dict:
    """The settings of the ``cheap_integrator_params`` fixture (conftest.py,
    whose docstring explains each), for code outside a test function. A new
    dict on every call."""
    return {
        **CHEAP_TOLERANCES,
        "max_batch": 500,
        "runtime_checks": True,
        "initial_mesh": starting_mesh(TEST_SEED),
    }


def progress_table_rows(screen: list[str]) -> list[dict[str, str]]:
    """The per-iteration rows of ``Popcornn``'s progress table.

    Parameters
    ----------
    screen : list of str
        Captured log lines, for example ``capsys.readouterr().out.splitlines()``.

    Returns
    -------
    list of dict
        One dict per row (a line that starts with an iteration number), from
        each column's name in the table's header line (the line that starts
        with ``iter``) to the value printed under it, "—" when empty.
    """
    header = next(line.split() for line in screen if line.split()[:1] == ["iter"])
    return [
        dict(zip(header, line.split(), strict=True))
        for line in screen
        if line.split()[:1] and line.split()[0].isdigit()
    ]


def stage_metrics(log_path: Path, stage_idx: int) -> list[dict]:
    """The rows of stage ``stage_idx``'s metrics file in ``log_path``, one per iteration."""
    lines = (log_path / f"stage_{stage_idx}_metrics.jsonl").read_text().splitlines()
    return [json.loads(line) for line in lines]


# ---------------------------------------------------------------------------
# Helpers of the TS-loss tests (test_ts_time_loss.py, test_ts_region_loss.py,
# test_custom_integrands.py)
# ---------------------------------------------------------------------------

CPU = torch.device("cpu")

# One TS region window of each definition. delta_energy = 5 is about 4% of the
# fresh Muller-Brown path's barrier and 1% of the converged path's.
WINDOWS = {
    "fixed": {"name": "fixed", "half_width": 0.02},
    "samples": {"name": "samples", "n_samples": 3},
    "energy": {"name": "energy", "delta_energy": 5.0},
    "barrier_fraction": {"name": "barrier_fraction", "fraction": 0.5},
}
# The region integral's tolerances: popcornn's defaults, explicit.
REGION_TOLERANCES = {"rtol": 1e-2, "atol": 0.0}


def region_loss(
    window: str = "fixed", names: list[str] | None = None, scales=None, **settings
) -> dict:
    """The ``optimizer_params`` key ``ts_region_loss`` for a region loss with
    one of ``WINDOWS`` (F_mag by default); ``settings`` adds keys such as
    ``kwargs``."""
    loss = {
        "names": names if names is not None else ["F_mag"],
        "window": WINDOWS[window],
        **REGION_TOLERANCES,
        **settings,
    }
    if scales is not None:
        loss["scales"] = scales
    return {"ts_region_loss": loss}


def ts_integrator(
    device: torch.device,
    integrate_gradient: bool,
    pvre_scale: float = 1.0,
    mesh_seed: int = TEST_SEED,
    **kwargs,
) -> PathIntegrator:
    """A pvre integrator at the shipped tolerances, with ``track_ts`` on.

    float64, ``max_batch=500``, ``runtime_checks=True`` and the fixed starting
    mesh ``starting_mesh(mesh_seed)``; ``kwargs`` add or replace settings.
    """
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


def ts_optimizer(
    path: BasePath, integrator: PathIntegrator | None = None, **kwargs
) -> PathOptimizer:
    """Adam on ``path`` with ``track_ts`` on; ``kwargs`` add or replace settings.

    ``integrator`` defaults to ``ts_integrator(path.device, True)``, for tests
    that only build the optimizer.
    """
    if integrator is None:
        integrator = ts_integrator(path.device, True)
    return PathOptimizer(
        **{
            "path": path,
            "integrator": integrator,
            "optimizer": {"name": "adam", "lr": 1e-3},
            "track_ts": True,
            **kwargs,
        }
    )


def trainable_params(path: BasePath) -> list[torch.Tensor]:
    """The parameters the integrators and the TS losses differentiate."""
    return [p for p in path.parameters() if p.requires_grad]


def flat_grad(path: BasePath) -> torch.Tensor:
    """``param.grad`` of every parameter, flattened into one ``[D]`` vector."""
    return torch.cat([p.grad.reshape(-1) for p in trainable_params(path)])


def step_without_update(
    path: BasePath, integrator: PathIntegrator, **optimizer_kwargs
) -> tuple[StepLosses, torch.Tensor]:
    """One step of a fresh optimizer that leaves the path unchanged.

    Returns the step's losses and the flat ``param.grad`` it left.
    """
    losses = ts_optimizer(path, integrator, **optimizer_kwargs).optimization_step(
        update_path=False
    )
    return losses, flat_grad(path)


def integrand_reference(
    path: BasePath,
    names: list[str],
    scales: list[float],
    times: torch.Tensor | None = None,
    weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``sum_k weights_k sum_j scales_j l_j(x(times_k))`` and its flat gradient, by hand.

    Independent of the integrand classes, ``evaluate_integrand_sum``, the
    integrators and the optimizer: ``E`` is the energy and ``F_mag`` the norm
    of the force, both read from one ``path`` call, and the gradient comes
    from ``torch.autograd.grad``. Without ``times`` it is the TS loss: the
    sum at ``path.ts_time`` with weight 1. With quadrature nodes and weights
    it is a quadrature of the integral of the weighted integrands.

    Parameters
    ----------
    path : BasePath
        The path; its TS fields are read when ``times`` is None.
    names, scales : list
        Integrand names (``E`` or ``F_mag``) and their weights.
    times : torch.Tensor, optional
        Times, shape ``[K, 1]``; default ``path.ts_time``.
    weights : torch.Tensor, optional
        Weights of the times, shape ``[K]``; default ones.

    Returns
    -------
    tuple of torch.Tensor
        The detached value (0-d) and the flat ``[D]`` gradient.
    """
    if times is None:
        times = path.ts_time.detach().reshape(1, 1)
    if weights is None:
        weights = torch.ones(times.shape[0], dtype=times.dtype, device=times.device)
    out = path(times, return_energies=True, return_forces=True)
    per_name = {
        "E": out.energies[:, 0],
        "F_mag": torch.linalg.norm(out.forces, dim=-1),
    }
    value = sum(
        w * (weights * per_name[name]).sum()
        for name, w in zip(names, scales, strict=True)
    )
    grads = torch.autograd.grad(value, trainable_params(path))
    return value.detach(), torch.cat([g.reshape(-1) for g in grads])


# Gauss-Legendre nodes per interval of gauss_legendre.
GL_NODES = 200


def gauss_legendre(
    edges: list[float], path: BasePath
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gauss-Legendre nodes and weights, ``GL_NODES`` on each interval between
    consecutive ``edges``, in the path's dtype and device: the ``times``
    (``[K, 1]``) and ``weights`` (``[K]``) of ``integrand_reference``."""
    x, w = np.polynomial.legendre.leggauss(GL_NODES)
    times, weights = [], []
    for lo, hi in itertools.pairwise(edges):
        times.append(0.5 * (hi - lo) * x + 0.5 * (hi + lo))
        weights.append(0.5 * (hi - lo) * w)
    as_tensor = {"dtype": path.dtype, "device": path.device}
    return (
        torch.tensor(np.concatenate(times), **as_tensor)[:, None],
        torch.tensor(np.concatenate(weights), **as_tensor),
    )


def mb_stage(
    integrator_params: dict, n_iter: int = 1, potential: str = "muller_brown", **keys
) -> dict:
    """A stage dict on ``potential`` (Muller-Brown by default), as a YAML
    config would give it; pvre unless ``integrator_params`` names integrands.

    ``keys`` are extra stage keys (``track_ts``) or, under ``optimizer``,
    extra ``optimizer_params`` (the TS-loss keys).
    """
    optimizer_params = {"optimizer": {"name": "adam", "lr": 1e-3}}
    optimizer_params.update(keys.pop("optimizer", {}))
    return {
        "potential_params": {"name": potential},
        "integrator_params": {"path_integrand_names": "pvre", **integrator_params},
        "optimizer_params": optimizer_params,
        "num_optimizer_iterations": n_iter,
        **keys,
    }


def mb_popcornn(images=MB_ENDPOINTS, **kwargs) -> Popcornn:
    """A small ``Popcornn`` (MLP width 8, depth 2) on CPU in float64."""
    return Popcornn(
        images=images,
        path_params={"name": "mlp", "width": 8, "depth": 2, "activation": "gelu"},
        device="cpu",
        dtype="float64",
        **kwargs,
    )


class PopcornnLennardJonesCalculator(Calculator):
    """An ASE calculator that computes popcornn's own ``lennard_jones`` energies and forces, in float64.

    popcornn takes only calculators whose PyTorch model it runs itself (UMA,
    MACE and NewtonNet), none of which CI can run. The
    ``native_lennard_jones`` fixture registers this calculator as one, with
    :class:`NativeLennardJones` as its potential, so that tests of calculator
    stages, ``get_ts`` and ``find_ts`` run anywhere. Both compute the same
    function, so popcornn's check of a native calculator passes, as it does
    for a real one. ``cutoff`` is ``lennard_jones``'s, which a periodic
    structure needs.
    """

    implemented_properties = ("energy", "forces")

    def __init__(self, cutoff=None, **kwargs):
        super().__init__(**kwargs)
        self.cutoff = cutoff

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        n_atoms = len(self.atoms)
        images = Images(
            image_type=Atoms,
            positions=torch.tensor(
                self.atoms.positions.reshape(1, -1), dtype=torch.float64
            ),
            fix_positions=torch.zeros(3 * n_atoms, dtype=torch.bool),
            atomic_numbers=torch.tensor(self.atoms.numbers),
            pbc=torch.tensor(self.atoms.pbc),
            cell=torch.tensor(self.atoms.cell.array, dtype=torch.float64),
            tags=torch.tensor(self.atoms.get_tags()),
            charge=torch.tensor(0),
            spin=torch.tensor(0),
        )
        potential = LennardJones(
            cutoff=self.cutoff, images=images, device=CPU, dtype=torch.float64
        )
        with torch.enable_grad():
            output = potential(images.positions.clone().requires_grad_())
        self.results = {
            "energy": output.energies.item(),
            "forces": output.forces.detach().numpy().reshape(n_atoms, 3),
        }


class NativeLennardJones(LennardJones):
    """popcornn's ``lennard_jones`` built from a :class:`PopcornnLennardJonesCalculator`, as a native potential is."""

    def __init__(self, calculator, **kwargs):
        super().__init__(cutoff=calculator.cutoff, **kwargs)
        object.__setattr__(self, "calculator", calculator)
