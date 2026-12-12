"""User-defined path losses.

A user writes a ``PathLoss`` subclass and registers it with
``register_loss``; its name then works as a path-integral term, a TS-loss
term and a TS-region-loss term, with constructor arguments from ``kwargs``.
The TS loss gives its path losses two extra variables, ``reactant_energy`` and
``product_energy``. These tests check each piece on Muller-Brown (and the
docs' ``BondLength`` example on 13 Lennard-Jones atoms), with the TS-loss
helpers of ``tests/__init__.py`` (pinned ``max_batch``, ``runtime_checks``, a
fixed starting mesh). Every comparison is with ``torch.equal``, where each
one compares two computations that do the same floating-point operations,
except the endpoint-energy values, which compare two evaluations of the
potential in batches of different sizes (``REFERENCE_TOL``).
"""

from __future__ import annotations

import pytest
import torch

from popcornn.loss import (
    LOSS_VARIABLES,
    Energy,
    PathLoss,
    build_loss_terms,
    evaluate_loss_sum,
    register_loss,
)
from popcornn.loss.terms import _resolve_variables
from tests import (
    CHEAP_TOLERANCES,
    CPU,
    IMAGES_DIR,
    MB_IMAGES,
    REFERENCE_TOL,
    REGION_TOLERANCES,
    make_path,
    region_loss,
    step_without_update,
    trainable_params,
    ts_integrator,
)

# Every test registers losses in the registry: restore it after each.
pytestmark = pytest.mark.usefixtures("loss_registry")


class SquaredPositions(PathLoss):
    """``‖x‖²``: reads ``positions``."""

    requires = ("positions",)

    def evaluate(self, variables):
        return (variables["positions"] ** 2).sum(-1, keepdim=True)


class ScaledEnergy(PathLoss):
    """``factor * E``: takes a constructor argument."""

    requires = ("energies",)

    def __init__(self, factor):
        self.factor = factor

    def evaluate(self, variables):
        return self.factor * variables["energies"]


class Barrier(PathLoss):
    """``E - E_endpoint``, with ``endpoint`` one of the TS-loss-only variables
    ``reactant_energy`` and ``product_energy``. Its constructor sets
    ``requires``."""

    def __init__(self, endpoint):
        self.endpoint = endpoint
        self.requires = ("energies", endpoint)

    def evaluate(self, variables):
        return variables["energies"] - variables[self.endpoint]


class BondLength(PathLoss):
    """The example of the docs' "Custom losses" page: the squared
    deviation of the distance between atoms i and j from r0."""

    requires = ("positions",)

    def __init__(self, i, j, r0):
        self.i, self.j, self.r0 = i, j, r0

    def evaluate(self, variables):
        x = variables["positions"].unflatten(-1, (-1, 3))  # [N, n_atoms, 3]
        r = torch.linalg.norm(x[:, self.i] - x[:, self.j], dim=-1, keepdim=True)
        return (r - self.r0) ** 2  # [N, 1]


def ts_reference(path, expression):
    """``expression`` of the path's output at its TS time, and its gradient
    with respect to the path's parameters, flattened."""
    output = path(path.ts_time.detach().reshape(1, 1), return_energies=True)
    value = expression(output).reshape(())
    grads = torch.autograd.grad(value, trainable_params(path))
    return value.detach(), torch.cat([g.reshape(-1) for g in grads])


def test_resolve_variables_returns_every_variable(mb_path_cpu):
    """``LOSS_VARIABLES`` lists exactly the keys ``_resolve_variables``
    returns, so the documented list and the code cannot drift apart."""
    t = torch.tensor([[0.3], [0.6]], dtype=torch.float64)
    variables = _resolve_variables(t, mb_path_cpu, {"energies"})
    assert set(variables) == set(LOSS_VARIABLES)


def test_resolve_variables_drops_a_cache_at_other_times(mb_path_cpu):
    """A cache resolved at other times is not reused: each variable comes
    from the path at the new times, or is None when the path did not compute
    it. (Muller-Brown computes its forces with its energies, so the forces,
    which were not asked for, are fresh too.)"""
    t_old = torch.tensor([[0.3], [0.6]], dtype=torch.float64)
    t_new = torch.tensor([[0.4], [0.7]], dtype=torch.float64)
    cache = _resolve_variables(t_old, mb_path_cpu, {"energies", "forces"})
    variables = _resolve_variables(t_new, mb_path_cpu, {"energies"}, **cache)
    fresh = mb_path_cpu(t_new, return_energies=True)
    assert torch.equal(variables["time"], t_new)
    assert torch.equal(variables["positions"], fresh.positions)
    assert torch.equal(variables["energies"], fresh.energies)
    assert torch.equal(variables["forces"], fresh.forces)


@pytest.mark.parametrize("integrate_gradient", [True, False])
def test_positions_reach_a_ts_loss(mb_path_cpu, integrate_gradient):
    """A path loss that reads ``positions`` gets the path's positions. As a
    TS loss with pvre at scale 0, its value and ``param.grad`` are those of
    ``‖x(t_TS)‖²`` taken by hand."""
    register_loss("squared_positions")(SquaredPositions)
    integrator = ts_integrator(CPU, integrate_gradient, pvre_scale=0.0)
    losses, grad = step_without_update(
        mb_path_cpu, integrator, ts_time_loss={"names": ["squared_positions"]}
    )
    assert mb_path_cpu.ts_time is not None, "the test needs a path with a TS"
    value, reference = ts_reference(mb_path_cpu, lambda out: (out.positions**2).sum())
    assert torch.equal(losses.ts_time_loss.value, value)
    assert torch.equal(grad, reference)


@pytest.mark.parametrize("integrate_gradient", [True, False])
def test_registered_loss_works_in_all_three_places(mb_path_cpu, integrate_gradient):
    """The class of ``E`` registered as ``my_E`` gives exactly the results of
    ``E`` as a path-integral term, a TS-loss term and a TS-region-loss term."""
    register_loss("my_E")(Energy)
    path = mb_path_cpu

    def run(name):
        integrator = ts_integrator(
            CPU,
            integrate_gradient,
            loss_names=[name],
            loss_scales=[1.0],
            track_loss=True,
        )
        losses, grad = step_without_update(
            path,
            integrator,
            ts_time_loss={"names": [name]},
            **region_loss(names=[name]),
        )
        return losses, grad

    losses_mine, grad_mine = run("my_E")
    losses_builtin, grad_builtin = run("E")
    assert path.ts_time is not None, "the test needs a path with a TS"
    assert torch.equal(losses_mine.path, losses_builtin.path)
    assert torch.equal(
        losses_mine.ts_time_loss.value, losses_builtin.ts_time_loss.value
    )
    assert torch.equal(
        losses_mine.ts_region_loss.value, losses_builtin.ts_region_loss.value
    )
    assert torch.equal(grad_mine, grad_builtin)


@pytest.mark.parametrize("integrate_gradient", [True, False])
def test_kwargs_reach_the_ts_losses(mb_path_cpu, integrate_gradient):
    """``kwargs`` reach the loss's constructor in both TS losses. The TS
    loss equals ``3 E(t_TS)`` by hand, and the region loss equals the integral
    of a separate integrator with the same settings over the same window."""
    register_loss("scaled_E")(ScaledEnergy)
    path = mb_path_cpu

    def run(factor):
        settings = {"names": ["scaled_E"], "kwargs": {"scaled_E": {"factor": factor}}}
        integrator = ts_integrator(CPU, integrate_gradient, track_loss=True)
        losses, _ = step_without_update(
            path,
            integrator,
            ts_time_loss=settings,
            **region_loss(**settings),
        )
        return losses

    losses = run(3.0)
    assert path.ts_time is not None, "the test needs a path with a TS"
    value, _ = ts_reference(path, lambda out: 3.0 * out.energies)
    assert torch.equal(losses.ts_time_loss.value, value)

    t_i, t_f = losses.ts_region_loss.bounds
    reference = ts_integrator(
        CPU,
        integrate_gradient,
        loss_names=["scaled_E"],
        loss_scales=[1.0],
        loss_kwargs={"scaled_E": {"factor": 3.0}},
        **REGION_TOLERANCES,
        track_ts=False,
        track_loss=True,
    ).integrate_path(path, t_init=t_i, t_final=t_f)
    assert torch.equal(losses.ts_region_loss.value, reference.loss.reshape(()))

    # Guard: the factor changes both values, so the checks above see it.
    losses_unscaled = run(1.0)
    assert not torch.equal(
        losses_unscaled.ts_time_loss.value, losses.ts_time_loss.value
    )
    assert not torch.equal(
        losses_unscaled.ts_region_loss.value, losses.ts_region_loss.value
    )


@pytest.mark.parametrize(
    ("endpoint", "index"), [("reactant_energy", 0), ("product_energy", 1)]
)
def test_endpoint_energies_in_a_ts_loss(device, dtype, endpoint, index):
    """The TS loss's ``reactant_energy`` and ``product_energy`` are the
    endpoint energies of the step's TS search, on the path's device and in its
    dtype: ``E - reactant_energy`` at the TS equals ``ts_energy -
    endpoint_energies[0]`` (``path.barrier``), ``E - product_energy`` equals
    ``ts_energy - endpoint_energies[1]``, and the gradient of each equals the
    gradient of ``E``, since the endpoint energies are constants. The energy
    at the TS of the loss and of ``ts_search`` are separate evaluations at the
    same time, in batches of 1 and 3 rows, which may round differently on a
    GPU, so the values are compared within ``REFERENCE_TOL`` (measured on
    2026-12-01: exactly 0 in float64 and float32, on the CPU and an A100). The
    two gradients come from the same operations, so they are bit-identical."""
    register_loss("barrier")(Barrier)
    path = make_path(MB_IMAGES, "muller_brown", device, dtype)
    integrator = ts_integrator(device, True, pvre_scale=0.0, dtype=dtype)
    losses, grad_barrier = step_without_update(
        path,
        integrator,
        ts_time_loss={
            "names": ["barrier"],
            "kwargs": {"barrier": {"endpoint": endpoint}},
        },
    )
    assert path.ts_time is not None, "the test needs a path with a TS"
    expected = (path.ts_energy - path.endpoint_energies[index]).reshape(())
    error = (losses.ts_time_loss.value.cpu() - expected).abs()
    assert error <= REFERENCE_TOL[dtype] * expected.abs()
    integrator = ts_integrator(device, True, pvre_scale=0.0, dtype=dtype)
    _, grad_energy = step_without_update(
        path, integrator, ts_time_loss={"names": ["E"]}
    )
    assert torch.equal(grad_barrier, grad_energy)


def test_ts_loss_variables_only_in_the_ts_loss(mb_path_cpu):
    """A path loss that needs ``reactant_energy`` is refused, when the
    stage is built, as a path-integral term or a TS-region-loss term. Its
    constructor sets ``requires``, so the check reads the constructed
    loss's, not its class's."""
    register_loss("barrier")(Barrier)
    kwargs = {"barrier": {"endpoint": "reactant_energy"}}
    match = "requires 'reactant_energy', which is not available here"
    with pytest.raises(ValueError, match=match):
        ts_integrator(CPU, True, loss_names=["barrier"], loss_kwargs=kwargs)
    with pytest.raises(ValueError, match=match):
        step_without_update(
            mb_path_cpu,
            ts_integrator(CPU, True),
            **region_loss(names=["barrier"], kwargs=kwargs),
        )


@pytest.mark.parametrize("integrate_gradient", [True, False])
def test_bond_length_example(integrate_gradient):
    """The docs' ``BondLength`` example, with its constructor arguments, as a
    TS loss and a TS region loss on 13 Lennard-Jones atoms: it runs and adds a
    gradient. Wiring only, so the cheap tolerances."""
    register_loss("bond_length")(BondLength)
    path = make_path(str(IMAGES_DIR / "LJ13.xyz"), "lennard_jones", CPU, torch.float64)
    kwargs = {"bond_length": {"i": 0, "j": 3, "r0": 1.8}}

    def integrator():
        return ts_integrator(CPU, integrate_gradient, **CHEAP_TOLERANCES)

    _, grad_off = step_without_update(path, integrator())
    losses, grad_on = step_without_update(
        path,
        integrator(),
        ts_time_loss={"names": ["bond_length"], "kwargs": kwargs},
        **region_loss(names=["E", "bond_length"], kwargs=kwargs),
    )
    assert path.ts_time is not None, "the test needs a path with a TS"
    assert losses.ts_time_loss.value > 0
    assert losses.ts_region_loss.grad_norm > 0
    assert not torch.equal(grad_on, grad_off)


class NeedsHessian(PathLoss):
    """Requires a variable that does not exist."""

    requires = ("hessian",)

    def evaluate(self, variables):
        return variables["hessian"]


class RequiresAString(PathLoss):
    """``requires = ("positions")`` is the string "positions", not a tuple."""

    requires = "positions"

    def evaluate(self, variables):
        return variables["positions"][:, :1]


@pytest.mark.parametrize(
    ("loss_class", "match"),
    [
        (NeedsHessian, "requires 'hessian'"),
        (RequiresAString, r"requires must be a tuple .*\('positions',\)"),
    ],
    ids=["unknown_variable", "string"],
)
def test_bad_requires_raises_when_terms_are_built(loss_class, match):
    """A path loss that requires a variable that does not exist, or whose
    ``requires`` is a string, is refused by ``build_loss_terms``, before
    any evaluation."""
    register_loss("bad")(loss_class)
    with pytest.raises(ValueError, match=match):
        build_loss_terms(["bad"])


@pytest.mark.parametrize(
    ("output", "match"),
    [
        (lambda e: e.reshape(-1), r"shape \(2, 1\)"),
        (lambda e: torch.cat([e, e], dim=-1), r"shape \(2, 1\)"),
    ],
    ids=["flat", "two_columns"],
)
def test_wrong_output_shape_raises(mb_path_cpu, output, match):
    """A path loss whose output is not ``[N, 1]`` raises, naming it."""

    class WrongShape(PathLoss):
        requires = ("energies",)

        def evaluate(self, variables):
            return output(variables["energies"])

    register_loss("wrong_shape")(WrongShape)
    t = torch.tensor([[0.3], [0.6]], dtype=torch.float64)
    with pytest.raises(ValueError, match=match):
        evaluate_loss_sum(build_loss_terms(["wrong_shape"]), t, mb_path_cpu)


def test_undeclared_variable_read_raises(mb_path_cpu):
    """``evaluate`` receives only the variables in ``requires``: reading
    another raises, even when another term resolved it."""

    class ReadsEnergiesUndeclared(PathLoss):
        requires = ("forces",)

        def evaluate(self, variables):
            return variables["energies"]

    register_loss("undeclared")(ReadsEnergiesUndeclared)
    t = torch.tensor([[0.3], [0.6]], dtype=torch.float64)
    terms = build_loss_terms(["E", "undeclared"])
    with pytest.raises(KeyError, match="energies"):
        evaluate_loss_sum(terms, t, mb_path_cpu)
