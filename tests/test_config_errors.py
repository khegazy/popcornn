"""Mistakes in a configuration, or in a component a user wrote, raise errors
that name where the mistake is.

``_call_with_config`` (``popcornn/tools/registry.py``) is the one check of the
keys of every config dict; the tests go through ``Popcornn`` stages, as a YAML
file does, and through ``get_path``/``get_potential``. The errors raised inside
user components (a loss, a path, a potential) are checked on Muller-Brown.
"""

from __future__ import annotations

import logging

import pytest
import torch
from torch import nn

from popcornn import Popcornn
from popcornn.loss import BaseLoss, build_loss_terms, evaluate_loss_sum, register_loss
from popcornn.path import BasePath, get_path, register_path
from popcornn.potential import (
    BasePotential,
    PotentialOutput,
    get_potential,
    register_potential,
)
from popcornn.tools import process_images
from tests import (
    CPU,
    MB_ENDPOINTS,
    MB_IMAGES,
    make_path,
    mb_popcornn,
    mb_stage,
    ts_optimizer,
)

# ---------------------------------------------------------------------------
# Keys of a config
# ---------------------------------------------------------------------------


def _typo_stage(cheap_integrator_params, **changes) -> dict:
    """A Muller-Brown stage in which each ``changes`` key replaces the stage's."""
    return {**mb_stage(cheap_integrator_params), **changes}


def test_a_typo_in_initialization_params_names_the_key_and_the_fix():
    with pytest.raises(TypeError) as info:
        Popcornn(images=MB_ENDPOINTS, path_params={"name": "mlp"}, devise="cpu")
    message = str(info.value)
    assert message.startswith("initialization_params: unknown key 'devise'")
    assert "did you mean 'device'?" in message
    assert "Valid keys: images, unwrap_positions, path_params," in message


def test_images_may_still_be_given_by_position():
    reaction_path = Popcornn(
        MB_ENDPOINTS, path_params={"name": "mlp"}, device="cpu", dtype="float64"
    )
    assert len(reaction_path.images) == 2


@pytest.mark.parametrize(
    ("stage", "match"),
    [
        (
            {"num_optimizer_iteration": 3},
            (
                r"optimization_params\[0\]: unknown key 'num_optimizer_iteration' "
                r"\(did you mean 'num_optimizer_iterations'\?\)"
            ),
        ),
        (
            {"potential_params": {"name": "muller_brown", "scale": 2}},
            (
                r"potential_params \(potential 'muller_brown'\): unknown key 'scale'.*"
                r"Valid keys: none"
            ),
        ),
        (
            {
                "optimizer_params": {
                    "optimizer": {"name": "adam", "lr": 1e-3},
                    "treshold": 1,
                }
            },
            r"optimizer_params: unknown key 'treshold' \(did you mean 'threshold'\?\)",
        ),
        (
            {"optimizer_params": {"optimizer": {"name": "adam", "lrr": 1e-3}}},
            (
                r"optimizer_params.optimizer \(optimizer 'adam'\): unknown key 'lrr' "
                r"\(did you mean 'lr'\?\)"
            ),
        ),
        (
            {"optimizer_params": {"optimizer": {"lr": 1e-3}}},
            r"optimizer_params.optimizer: missing required key\(s\) 'name'",
        ),
        (
            {
                "optimizer_params": {
                    "optimizer": {"name": "adam", "lr": 1e-3},
                    "lr_scheduler": {"name": "steplr", "step_sise": 2},
                }
            },
            (
                r"optimizer_params.lr_scheduler \(scheduler 'steplr'\): unknown key "
                r"'step_sise' \(did you mean 'step_size'\?\)"
            ),
        ),
        (
            {
                "optimizer_params": {
                    "optimizer": {"name": "adam", "lr": 1e-3},
                    "ts_time_loss": {"names": ["F_mag"], "scals": [1.0]},
                }
            },
            (
                r"optimizer_params.ts_time_loss: unknown key 'scals' "
                r"\(did you mean 'scales'\?\)"
            ),
        ),
        (
            {
                "optimizer_params": {
                    "optimizer": {"name": "adam", "lr": 1e-3},
                    "ts_region_loss": {"names": ["F_mag"]},
                }
            },
            r"optimizer_params.ts_region_loss: missing required key\(s\) 'window'",
        ),
    ],
)
def test_a_wrong_key_in_a_stage_names_where_it_is(
    stage, match, cheap_integrator_params
):
    with pytest.raises(TypeError, match=match):
        mb_popcornn().optimize_path(_typo_stage(cheap_integrator_params, **stage))


@pytest.mark.parametrize(
    ("integrator_params", "match"),
    [
        (
            {"max_btach": 5},
            r"integrator_params: unknown key 'max_btach' \(did you mean 'max_batch'\?\)",
        ),
        (
            {"device": "cpu"},
            r"integrator_params: the key 'device' is set by popcornn; remove it",
        ),
        (
            {"loss_kwargs": {"pvre": {"delta": 1.0}}},
            (
                r"integrator_params.loss_kwargs.pvre \(loss 'pvre'\): unknown key "
                r"'delta'.*Valid keys: none"
            ),
        ),
        (
            {"loss_schedulers": {"pvre": {"name": "anneal", "end_value": 0.0}}},
            (
                r"integrator_params.loss_schedulers.pvre \(scheduler 'anneal'\): "
                r"missing required key\(s\) 'total_iters'"
            ),
        ),
        (
            {"integration_envelope": {"name": "sine"}},
            (
                r"integrator_params.integration_envelope: missing required key\(s\) "
                r"'strength'"
            ),
        ),
        (
            {"loss_scales": [1.0]},
            "integrator_params has loss_scales but no loss_names",
        ),
    ],
)
def test_a_wrong_integrator_key_names_where_it_is(
    integrator_params, match, cheap_integrator_params
):
    stage = mb_stage(cheap_integrator_params)
    if "loss_scales" in integrator_params:
        del stage["integrator_params"]["loss_names"]
    stage["integrator_params"].update(integrator_params)
    error = ValueError if "loss_names" in match else TypeError
    with pytest.raises(error, match=match):
        mb_popcornn().optimize_path(stage)


def test_a_missing_key_of_a_custom_loss_names_its_place(
    loss_registry, cheap_integrator_params
):
    @register_loss("bond_length")
    class BondLength(BaseLoss):
        requires = ("positions",)

        def __init__(self, r0):
            self.r0 = r0

        def evaluate(self, variables):
            return variables["positions"].sum(-1, keepdim=True) - self.r0

    stage = mb_stage(cheap_integrator_params)
    stage["integrator_params"]["loss_names"] = ["bond_length"]
    with pytest.raises(TypeError) as info:
        mb_popcornn().optimize_path(stage)
    assert str(info.value).startswith(
        "integrator_params.loss_kwargs.bond_length (loss 'bond_length'): "
        "missing required key(s) 'r0'. Valid keys: r0."
    )
    stage["integrator_params"]["loss_kwargs"] = {"bond_length": {"r": 1.0, "r0": 1.0}}
    with pytest.raises(TypeError, match="unknown key 'r'"):
        mb_popcornn().optimize_path(stage)


def test_path_and_potential_keys_are_checked_through_their_constructors(
    potential_registry,
):
    images = process_images(MB_ENDPOINTS, device=CPU, dtype=torch.float64)
    common = {"images": images, "device": CPU, "dtype": torch.float64}
    with pytest.raises(TypeError, match=r"unknown key 'widht' \(did you mean 'width'"):
        get_path("mlp", widht=8, **common)
    with pytest.raises(
        TypeError, match=r"potential_params \(potential 'morse'\).*'alfa'"
    ):
        get_potential("morse", alfa=2.0, **common)
    with pytest.raises(TypeError, match=r"path_params.*'widht'"):
        Popcornn(MB_ENDPOINTS, path_params={"name": "mlp", "widht": 8}, device="cpu")
    # The keys the caller supplies are neither listed nor reported missing.
    with pytest.raises(TypeError) as info:
        get_potential("morse", alfa=2.0, **common)
    assert "images" not in str(info.value).split("Valid keys:")[1]


def test_a_class_that_reads_extra_keys_from_kwargs_is_not_rejected(potential_registry):
    """A key that the class's ``**kwargs`` consumes is valid, whatever the chain says."""

    @register_potential("takes_extra")
    class TakesExtra(BasePotential):
        def __init__(self, **kwargs):
            self.extra = kwargs.pop("extra")
            super().__init__(**kwargs)

        def forward(self, positions):
            return PotentialOutput(energies=positions.sum(-1, keepdim=True))

    images = process_images(MB_ENDPOINTS, device=CPU, dtype=torch.float64)
    potential = get_potential(
        "takes_extra", extra=3, images=images, device=CPU, dtype=torch.float64
    )
    assert potential.extra == 3


def test_a_type_error_the_keys_do_not_explain_is_unchanged(potential_registry):
    @register_potential("broken")
    class Broken(BasePotential):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            raise TypeError("the constructor itself failed")

        def forward(self, positions):
            return PotentialOutput()

    images = process_images(MB_ENDPOINTS, device=CPU, dtype=torch.float64)
    with pytest.raises(TypeError, match=r"^the constructor itself failed$"):
        get_potential("broken", images=images, device=CPU, dtype=torch.float64)


def test_a_config_that_is_not_a_dict_names_its_place(cheap_integrator_params):
    stage = mb_stage(cheap_integrator_params)
    stage["integrator_params"] = ["loss_names"]
    with pytest.raises(TypeError, match="integrator_params must be a dict of keys"):
        mb_popcornn().optimize_path(stage)


# ---------------------------------------------------------------------------
# Warnings and errors for settings that are certainly or probably wrong
# ---------------------------------------------------------------------------


def test_no_stages_warns(caplog):
    with caplog.at_level(logging.WARNING):
        mb_popcornn(quiet=True).optimize_path()
    assert "optimize_path was called with no stages" in caplog.text


def test_ts_search_tolerances_with_track_ts_off_warn(caplog, cheap_integrator_params):
    stage = _typo_stage(cheap_integrator_params, track_ts=False, ts_search_rtol=0.1)
    with caplog.at_level(logging.WARNING):
        mb_popcornn(quiet=True).optimize_path(stage)
    assert "ts_search_rtol and ts_search_atol are ignored" in caplog.text


def test_start_threshold_after_without_threshold_warns(mb_path_cpu, caplog):
    with caplog.at_level(logging.WARNING):
        ts_optimizer(mb_path_cpu, threshold=None, start_threshold_after=5)
    assert "start_threshold_after is set, but threshold is None" in caplog.text


def test_a_valid_run_logs_no_warning(caplog, cheap_integrator_params):
    stage = mb_stage(
        cheap_integrator_params,
        optimizer={"threshold": 10.0, "ts_time_loss": {"names": ["F_mag"]}},
    )
    with caplog.at_level(logging.WARNING):
        mb_popcornn(quiet=True).optimize_path(stage)
    assert [r for r in caplog.records if r.name.startswith("popcornn")] == []


# ---------------------------------------------------------------------------
# Errors raised inside a component a user wrote
# ---------------------------------------------------------------------------


def _evaluate(name, mb_path_cpu):
    terms = build_loss_terms([name])
    time = torch.linspace(0.1, 0.9, 5, dtype=torch.float64).unsqueeze(-1)
    return evaluate_loss_sum(terms, time, mb_path_cpu)


def test_a_loss_reading_a_variable_outside_requires_names_the_loss(
    loss_registry, mb_path_cpu
):
    @register_loss("greedy")
    class Greedy(BaseLoss):
        requires = ("energies",)

        def evaluate(self, variables):
            return variables["energies"] + variables["forces"].sum(-1, keepdim=True)

    with pytest.raises(KeyError) as info:
        _evaluate("greedy", mb_path_cpu)
    message = info.value.args[0]
    assert "'greedy' (Greedy)" in message
    assert "variable 'forces'" in message
    assert "requires ('energies',)" in message
    assert "Add 'forces' to requires" in message
    assert isinstance(info.value.__cause__, KeyError)


def test_a_loss_with_a_variable_it_did_not_ask_for_is_not_hidden_by_a_typo(
    loss_registry, mb_path_cpu
):
    """A key that is not a variable at all is not ours to explain."""

    @register_loss("typo")
    class Typo(BaseLoss):
        requires = ("energies",)

        def evaluate(self, variables):
            return variables["energy"]

    with pytest.raises(KeyError) as info:
        _evaluate("typo", mb_path_cpu)
    assert info.value.args == ("energy",)


@pytest.mark.parametrize("cut", [".detach()", ".item()"])
def test_a_loss_that_cuts_the_graph_names_the_loss(cut, loss_registry, mb_path_cpu):
    @register_loss("cutter")
    class Cutter(BaseLoss):
        requires = ("energies",)

        def evaluate(self, variables):
            energies = variables["energies"]
            return (
                energies.detach()
                if cut == ".detach()"
                else torch.full_like(energies, energies.sum().item())
            )

    with pytest.raises(ValueError) as info:
        _evaluate("cutter", mb_path_cpu)
    message = str(info.value)
    assert "Path loss 'cutter' (Cutter)" in message
    assert "not attached to the autograd graph" in message
    assert ".detach(), .item()" in message


def test_a_loss_on_inputs_without_a_graph_is_accepted(loss_registry, mb_path_cpu):
    """Only a loss that is given a graph and returns none is an error: ``time``
    carries none, so a loss of ``time`` alone is not one."""

    @register_loss("by_time")
    class ByTime(BaseLoss):
        requires = ("time",)

        def evaluate(self, variables):
            return variables["time"] ** 2

    _evaluate("by_time", mb_path_cpu)


def test_a_path_parameter_that_is_never_used_is_named(
    path_registry, cheap_integrator_params
):
    @register_path("forgetful")
    class Forgetful(BasePath):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.bend = nn.Parameter(torch.zeros(2, dtype=self.dtype))
            self.unused = nn.Parameter(torch.zeros(1, dtype=self.dtype))

        def get_positions(self, time):
            line = self.initial_position + time * (
                self.final_position - self.initial_position
            )
            return line + self.bend * time * (1 - time)

    stage = mb_stage(cheap_integrator_params)
    reaction_path = Popcornn(
        MB_ENDPOINTS, path_params={"name": "forgetful"}, device="cpu", dtype="float64"
    )
    with pytest.raises(ValueError) as info:
        reaction_path.optimize_path(stage)
    message = str(info.value)
    assert message.startswith("Path Forgetful:")
    assert "['unused']" in message
    assert "'bend'" not in message


def test_registering_a_class_without_forward_or_evaluate_is_refused(
    potential_registry, loss_registry
):
    with pytest.raises(
        TypeError, match="register_potential: NoForward must define forward"
    ):

        @register_potential("no_forward")
        class NoForward(BasePotential):
            pass

    with pytest.raises(
        TypeError, match="register_loss: NoEvaluate must define evaluate"
    ):

        @register_loss("no_evaluate")
        class NoEvaluate(BaseLoss):
            requires = ("energies",)


# ---------------------------------------------------------------------------
# Potentials whose outputs are cut from the positions
# ---------------------------------------------------------------------------


class _Quadratic(BasePotential):
    """E = |x|^2 with its forces, each either kept in the graph or cut from it."""

    def __init__(self, cut=None, create_graph=True, **kwargs):
        super().__init__(**kwargs)
        self.cut = cut
        self.create_graph = create_graph

    def forward(self, positions):
        energies = (positions**2).sum(-1, keepdim=True)
        if self.cut == "forces":  # analytic forces, cut from the positions
            return PotentialOutput(energies=energies, forces=-2 * positions.detach())
        forces = self.calculate_conservative_forces(
            energies, positions, create_graph=self.create_graph
        )
        if self.cut == "energies":
            energies = energies.detach()
        return PotentialOutput(energies=energies, forces=forces)


class _Linear(BasePotential):
    """E = sum(x): the forces are constant, so they carry no graph."""

    def forward(self, positions):
        energies = positions.sum(-1, keepdim=True)
        return PotentialOutput(
            energies=energies,
            forces=self.calculate_conservative_forces(energies, positions),
        )


def _path_on(potential_class, **kwargs):
    path = make_path(MB_IMAGES, "muller_brown", CPU, torch.float64)
    images = process_images(MB_ENDPOINTS, device=CPU, dtype=torch.float64)
    path.set_potential(
        potential_class(images=images, device=CPU, dtype=torch.float64, **kwargs)
    )
    return path


@pytest.mark.parametrize(
    ("kwargs", "field"),
    [
        ({"cut": "energies"}, "energies"),
        ({"cut": "forces"}, "forces"),
        ({"create_graph": False}, "forces"),
    ],
    ids=["detached_energies", "detached_forces", "create_graph_false"],
)
def test_detached_potential_output_is_refused(kwargs, field):
    path = _path_on(_Quadratic, **kwargs)
    time = torch.linspace(0, 1, 5, dtype=torch.float64)
    with pytest.raises(ValueError) as info:
        path(time, return_energies=True, return_forces=True)
    message = str(info.value)
    assert message.startswith(
        f"Potential _Quadratic returned {field} that do not require"
    )
    assert "differentiable functions of the positions" in message


def test_attached_outputs_linear_energies_and_no_grad_are_accepted():
    time = torch.linspace(0, 1, 5, dtype=torch.float64)
    path_on_quadratic = _path_on(_Quadratic, cut="forces")
    with torch.no_grad():  # output writing and the like: nothing to differentiate
        path_on_quadratic(time, return_energies=True, return_forces=True)
    # Forces that are only constant are right as they are.
    out = _path_on(_Linear)(time, return_energies=True, return_forces=True)
    assert out.forces.shape == (5, 2)
    # The built-in flat potential keeps its outputs attached.
    out = make_path(MB_IMAGES, "constant", CPU, torch.float64)(
        time, return_energies=True, return_forces=True
    )
    assert out.energies.requires_grad
    assert torch.equal(out.forces, torch.zeros_like(out.forces))
