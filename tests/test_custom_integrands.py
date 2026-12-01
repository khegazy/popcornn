"""User-defined integrands.

A user writes a ``PathIntegrand`` subclass and registers it with
``register_integrand``; its name then works as a path-integral term, a TS-loss
term and a TS-region-loss term, with constructor arguments from ``kwargs``.
The TS loss gives its integrands two extra variables, ``reactant_energy`` and
``product_energy``. These tests check each piece on Muller-Brown (and the
docs' ``BondLength`` example on 13 Lennard-Jones atoms), with the TS-loss
helpers of ``tests/__init__.py`` (pinned ``max_batch``, ``runtime_checks``, a
fixed starting mesh). Every comparison is with ``torch.equal``, where each
one compares two computations that do the same floating-point operations,
except the endpoint-energy values, which compare two evaluations of the
potential in batches of different sizes (``REFERENCE_TOL``).
"""

from __future__ import annotations

import logging

import pytest
import torch

import popcornn.tools as tools
import popcornn.tools.integrand as integrand_module
from popcornn.tools import PathIntegrand, register_integrand
from popcornn.tools.integrand import (
    INTEGRAND_VARIABLES,
    Energy,
    build_integrand_terms,
    evaluate_integrand_sum,
    resolve_variables,
)
from tests import (
    CHEAP_TOLERANCES,
    IMAGES_DIR,
    MB_IMAGES,
    REFERENCE_TOL,
    make_path,
    step_without_update,
    trainable_params,
    ts_integrator,
)

CPU = torch.device("cpu")
# The region settings of these tests: popcornn's default tolerances, explicit.
REGION = {"window": {"name": "fixed", "half_width": 0.02}, "rtol": 1e-2, "atol": 0.0}


@pytest.fixture(autouse=True)
def registry():
    """Undo every registration of a test, so none outlives it. The dict is
    restored in place: ``popcornn.tools`` re-exports the same object, so
    replacing it would leave the two names on different dicts."""
    saved = dict(integrand_module.PATH_INTEGRANDS)
    yield
    integrand_module.PATH_INTEGRANDS.clear()
    integrand_module.PATH_INTEGRANDS.update(saved)


class SquaredPositions(PathIntegrand):
    """``‖x‖²``: reads ``positions``."""

    requires = ("positions",)

    def evaluate(self, variables):
        return (variables["positions"] ** 2).sum(-1, keepdim=True)


class MyEnergy(Energy):
    """The built-in ``E``, registered under another name."""


class ScaledEnergy(PathIntegrand):
    """``factor * E``: takes a constructor argument."""

    requires = ("energies",)

    def __init__(self, factor):
        self.factor = factor

    def evaluate(self, variables):
        return self.factor * variables["energies"]


class ForwardBarrier(PathIntegrand):
    """``E - E_reactant``: reads a TS-loss-only variable."""

    requires = ("energies", "reactant_energy")

    def evaluate(self, variables):
        return variables["energies"] - variables["reactant_energy"]


class BondLength(PathIntegrand):
    """The example of the docs' "Custom integrands" page: the squared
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
    """``INTEGRAND_VARIABLES`` lists exactly the keys ``resolve_variables``
    returns, so the documented list and the code cannot drift apart."""
    t = torch.tensor([[0.3], [0.6]], dtype=torch.float64)
    variables = resolve_variables(t, mb_path_cpu, {"energies"})
    assert set(variables) == set(INTEGRAND_VARIABLES)


def test_resolve_variables_drops_a_cache_at_other_times(mb_path_cpu):
    """A cache resolved at other times is not reused: each variable comes
    from the path at the new times, or is None when the path did not compute
    it. (Muller-Brown computes its forces with its energies, so the forces,
    which were not asked for, are fresh too.)"""
    t_old = torch.tensor([[0.3], [0.6]], dtype=torch.float64)
    t_new = torch.tensor([[0.4], [0.7]], dtype=torch.float64)
    cache = resolve_variables(t_old, mb_path_cpu, {"energies", "forces"})
    variables = resolve_variables(t_new, mb_path_cpu, {"energies"}, **cache)
    fresh = mb_path_cpu(t_new, return_energies=True)
    assert torch.equal(variables["time"], t_new)
    assert torch.equal(variables["positions"], fresh.positions)
    assert torch.equal(variables["energies"], fresh.energies)
    assert torch.equal(variables["forces"], fresh.forces)


@pytest.mark.parametrize("integrate_gradient", [True, False])
def test_positions_reach_a_ts_loss(mb_path_cpu, integrate_gradient):
    """An integrand that reads ``positions`` gets the path's positions. As a
    TS loss with pvre at scale 0, its value and ``param.grad`` are those of
    ``‖x(t_TS)‖²`` taken by hand."""
    register_integrand("squared_positions", SquaredPositions)
    integrator = ts_integrator(CPU, integrate_gradient, pvre_scale=0.0)
    losses, grad = step_without_update(
        mb_path_cpu, integrator, ts_time_loss={"names": ["squared_positions"]}
    )
    assert mb_path_cpu.ts_time is not None, "the test needs a path with a TS"
    value, reference = ts_reference(mb_path_cpu, lambda out: (out.positions**2).sum())
    assert torch.equal(losses.ts.value, value)
    assert torch.equal(grad, reference)


@pytest.mark.parametrize("integrate_gradient", [True, False])
def test_registered_integrand_works_in_all_three_places(
    mb_path_cpu, integrate_gradient
):
    """A copy of ``E`` registered as ``my_E`` gives exactly the results of
    ``E`` as a path-integral term, a TS-loss term and a TS-region-loss term."""
    register_integrand("my_E", MyEnergy)
    path = mb_path_cpu

    def run(name):
        integrator = ts_integrator(
            CPU,
            integrate_gradient,
            path_integrand_names=[name],
            path_integrand_scales=[1.0],
            track_loss=True,
        )
        losses, grad = step_without_update(
            path,
            integrator,
            ts_time_loss={"names": [name]},
            ts_region_loss={"names": [name], **REGION},
        )
        return losses, grad

    mine, grad_mine = run("my_E")
    builtin, grad_builtin = run("E")
    assert path.ts_time is not None, "the test needs a path with a TS"
    assert torch.equal(mine.path, builtin.path)
    assert torch.equal(mine.ts.value, builtin.ts.value)
    assert torch.equal(mine.ts_region.value, builtin.ts_region.value)
    assert torch.equal(grad_mine, grad_builtin)


@pytest.mark.parametrize("integrate_gradient", [True, False])
def test_kwargs_reach_the_ts_losses(mb_path_cpu, integrate_gradient):
    """``kwargs`` reach the integrand's constructor in both TS losses. The TS
    loss equals ``3 E(t_TS)`` by hand, and the region loss equals the integral
    of a separate integrator with the same settings over the same window."""
    register_integrand("scaled_E", ScaledEnergy)
    path = mb_path_cpu

    def run(factor):
        settings = {"names": ["scaled_E"], "kwargs": {"scaled_E": {"factor": factor}}}
        integrator = ts_integrator(CPU, integrate_gradient, track_loss=True)
        losses, _ = step_without_update(
            path,
            integrator,
            ts_time_loss=settings,
            ts_region_loss={**settings, **REGION},
        )
        return losses

    losses = run(3.0)
    assert path.ts_time is not None, "the test needs a path with a TS"
    value, _ = ts_reference(path, lambda out: 3.0 * out.energies)
    assert torch.equal(losses.ts.value, value)

    t_i, t_f = losses.ts_region.bounds
    reference = ts_integrator(
        CPU,
        integrate_gradient,
        path_integrand_names=["scaled_E"],
        path_integrand_scales=[1.0],
        path_integrand_kwargs={"scaled_E": {"factor": 3.0}},
        rtol=REGION["rtol"],
        atol=REGION["atol"],
        track_ts=False,
        track_loss=True,
    ).integrate_path(path, t_init=t_i, t_final=t_f)
    assert torch.equal(losses.ts_region.value, reference.loss.reshape(()))

    # Guard: the factor changes both values, so the checks above see it.
    unscaled = run(1.0)
    assert not torch.equal(unscaled.ts.value, losses.ts.value)
    assert not torch.equal(unscaled.ts_region.value, losses.ts_region.value)


class ReverseBarrier(PathIntegrand):
    """``E - E_product``: reads the other TS-loss-only variable."""

    requires = ("energies", "product_energy")

    def evaluate(self, variables):
        return variables["energies"] - variables["product_energy"]


@pytest.mark.parametrize(
    ("integrand_class", "endpoint"),
    [(ForwardBarrier, 0), (ReverseBarrier, 1)],
    ids=["reactant_energy", "product_energy"],
)
def test_endpoint_energies_in_a_ts_loss(device, dtype, integrand_class, endpoint):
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
    register_integrand("barrier", integrand_class)
    path = make_path(MB_IMAGES, "muller_brown", device, dtype)
    integrator = ts_integrator(device, True, pvre_scale=0.0, dtype=dtype)
    barrier, grad_barrier = step_without_update(
        path, integrator, ts_time_loss={"names": ["barrier"]}
    )
    assert path.ts_time is not None, "the test needs a path with a TS"
    expected = (path.ts_energy - path.endpoint_energies[endpoint]).reshape(())
    error = (barrier.ts.value.cpu() - expected).abs()
    assert error <= REFERENCE_TOL[dtype] * expected.abs()
    integrator = ts_integrator(device, True, pvre_scale=0.0, dtype=dtype)
    _, grad_energy = step_without_update(
        path, integrator, ts_time_loss={"names": ["E"]}
    )
    assert torch.equal(grad_barrier, grad_energy)


def test_ts_loss_variables_only_in_the_ts_loss(mb_path_cpu):
    """An integrand that needs ``reactant_energy`` is refused, when the
    stage is built, as a path-integral term or a TS-region-loss term."""
    register_integrand("forward_barrier", ForwardBarrier)
    match = "requires 'reactant_energy', which is not available here"
    with pytest.raises(ValueError, match=match):
        ts_integrator(CPU, True, path_integrand_names=["forward_barrier"])
    with pytest.raises(ValueError, match=match):
        step_without_update(
            mb_path_cpu,
            ts_integrator(CPU, True),
            ts_region_loss={"names": ["forward_barrier"], **REGION},
        )


@pytest.mark.parametrize("integrate_gradient", [True, False])
def test_bond_length_example(integrate_gradient):
    """The docs' ``BondLength`` example, with its constructor arguments, as a
    TS loss and a TS region loss on 13 Lennard-Jones atoms: it runs and adds a
    gradient. Wiring only, so the cheap tolerances."""
    register_integrand("bond_length", BondLength)
    path = make_path(str(IMAGES_DIR / "LJ13.xyz"), "lennard_jones", CPU, torch.float64)
    kwargs = {"bond_length": {"i": 0, "j": 3, "r0": 1.8}}

    def integrator():
        return ts_integrator(CPU, integrate_gradient, **CHEAP_TOLERANCES)

    _, grad_off = step_without_update(path, integrator())
    losses, grad_on = step_without_update(
        path,
        integrator(),
        ts_time_loss={"names": ["bond_length"], "kwargs": kwargs},
        ts_region_loss={"names": ["E", "bond_length"], "kwargs": kwargs, **REGION},
    )
    assert path.ts_time is not None, "the test needs a path with a TS"
    assert losses.ts.value > 0
    assert losses.ts_region.grad_norm > 0
    assert not torch.equal(grad_on, grad_off)


def test_register_integrand_rejects_bad_input():
    """A built-in name, a name that is not a string, and anything but a
    ``PathIntegrand`` subclass raise."""
    with pytest.raises(ValueError, match="built-in"):
        register_integrand("E", MyEnergy)
    with pytest.raises(TypeError, match="name must be a str"):
        register_integrand(3, MyEnergy)
    for not_a_class in (MyEnergy(), int, "MyEnergy"):
        with pytest.raises(TypeError, match="subclass of PathIntegrand"):
            register_integrand("mine", not_a_class)


def test_register_integrand_again_replaces_with_a_warning(caplog):
    """Registering a user name again (a notebook cell run twice) replaces the
    class and warns. The registry that ``popcornn.tools`` re-exports is the
    one ``build_integrand_terms`` reads."""
    tools.register_integrand("mine", MyEnergy)
    with caplog.at_level(logging.WARNING, logger="popcornn"):
        register_integrand("mine", ScaledEnergy)
    assert tools.PATH_INTEGRANDS is integrand_module.PATH_INTEGRANDS
    assert tools.PATH_INTEGRANDS["mine"] is ScaledEnergy
    assert any("'mine'" in r.getMessage() for r in caplog.records)


class NeedsHessian(PathIntegrand):
    """Requires a variable that does not exist."""

    requires = ("hessian",)

    def evaluate(self, variables):
        return variables["hessian"]


class BarrierIfAsked(PathIntegrand):
    """Sets its ``requires`` in its constructor: with ``barrier=True`` it
    reads the TS-loss-only ``reactant_energy``."""

    requires = ("energies",)

    def __init__(self, barrier):
        if barrier:
            self.requires = ("energies", "reactant_energy")

    def evaluate(self, variables):
        return variables["energies"] - variables.get("reactant_energy", 0.0)


class RequiresAString(PathIntegrand):
    """``requires = ("positions")`` is the string "positions", not a tuple."""

    requires = "positions"

    def evaluate(self, variables):
        return variables["positions"][:, :1]


@pytest.mark.parametrize(
    ("integrand_class", "kwargs", "match"),
    [
        (NeedsHessian, None, "requires 'hessian'"),
        (BarrierIfAsked, {"barrier": True}, "requires 'reactant_energy'"),
        (RequiresAString, None, r"requires must be a tuple .*\('positions',\)"),
    ],
    ids=["unknown_variable", "set_by_constructor", "string"],
)
def test_bad_requires_raises_when_terms_are_built(integrand_class, kwargs, match):
    """An integrand that requires a variable that does not exist or is not
    available here, also when its constructor sets ``requires``, or whose
    ``requires`` is a string, is refused by ``build_integrand_terms``, before
    any evaluation."""
    register_integrand("bad", integrand_class)
    settings = None if kwargs is None else {"bad": kwargs}
    with pytest.raises(ValueError, match=match):
        build_integrand_terms(["bad"], kwargs=settings)


@pytest.mark.parametrize(
    ("output", "match"),
    [
        (lambda e: e.reshape(-1), r"shape \(2, 1\)"),
        (lambda e: torch.cat([e, e], dim=-1), r"shape \(2, 1\)"),
    ],
    ids=["flat", "two_columns"],
)
def test_wrong_output_shape_raises(mb_path_cpu, output, match):
    """An integrand whose output is not ``[N, 1]`` raises, naming it."""

    class WrongShape(PathIntegrand):
        requires = ("energies",)

        def evaluate(self, variables):
            return output(variables["energies"])

    register_integrand("wrong_shape", WrongShape)
    t = torch.tensor([[0.3], [0.6]], dtype=torch.float64)
    with pytest.raises(ValueError, match=match):
        evaluate_integrand_sum(build_integrand_terms(["wrong_shape"]), t, mb_path_cpu)


def test_undeclared_variable_read_raises(mb_path_cpu):
    """``evaluate`` receives only the variables in ``requires``: reading
    another raises, even when another term resolved it."""

    class ReadsEnergiesUndeclared(PathIntegrand):
        requires = ("forces",)

        def evaluate(self, variables):
            return variables["energies"]

    register_integrand("undeclared", ReadsEnergiesUndeclared)
    t = torch.tensor([[0.3], [0.6]], dtype=torch.float64)
    terms = build_integrand_terms(["E", "undeclared"])
    with pytest.raises(KeyError, match="energies"):
        evaluate_integrand_sum(terms, t, mb_path_cpu)


def test_extra_variable_cannot_replace_a_standard_one(mb_path_cpu):
    """An extra variable named like a standard one raises instead of
    silently replacing it."""
    t = torch.tensor([[0.3]], dtype=torch.float64)
    with pytest.raises(ValueError, match="energies"):
        evaluate_integrand_sum(
            build_integrand_terms(["E"]),
            t,
            mb_path_cpu,
            extra_variables={"energies": torch.zeros(1, 1, dtype=torch.float64)},
        )
