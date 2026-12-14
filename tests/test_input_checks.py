"""Settings that are missing or of the wrong kind raise a ``ValueError`` that
names the setting, when the object is built or, for ``integrate_path``, before
any evaluation. The images' own checks are in ``test_images.py``.
"""

from __future__ import annotations

from types import MappingProxyType

import numpy as np
import pytest
import torch

from popcornn import Popcornn
from popcornn.integrator import PathIntegrator
from popcornn.path import get_path
from popcornn.tools import process_images
from tests import MB_IMAGES, make_path, ts_integrator, ts_optimizer

# The error for a path without parameters, which names the path, in place of
# torch.optim's "optimizer got an empty parameter list".
NO_PARAMETERS = r"The 'linear' path \(Linear\) has no trainable parameters"


def _stage(cheap_integrator_params: dict) -> dict:
    """A one-iteration Muller-Brown stage with every required setting."""
    return {
        "potential_params": {"name": "muller_brown"},
        "integrator_params": {
            **cheap_integrator_params,
            "loss_names": "pvre",
        },
        "optimizer_params": {"optimizer": {"name": "adam", "lr": 1e-3}},
        "num_optimizer_iterations": 1,
    }


@pytest.mark.parametrize(
    "key",
    ["path_names", "path_scales", "path_kwargs", "path_schedulers", "names"],
)
def test_a_key_that_is_not_a_loss_key_is_rejected(key, cheap_integrator_params):
    """The loss keys are ``loss_names``, ``loss_scales``, ``loss_kwargs`` and
    ``loss_schedulers``; a key by another name, such as the ``path_`` forms of
    popcornn 0.7.0, raises instead of being ignored."""
    with pytest.raises(TypeError, match="unexpected keyword"):
        PathIntegrator(**{**cheap_integrator_params, key: None})


def test_popcornn_without_path_params_raises():
    with pytest.raises(ValueError, match="path_params must be a dict with the path's"):
        Popcornn(images=MB_IMAGES, device="cpu", dtype="float64")


@pytest.mark.parametrize(
    ("setting", "match"),
    [
        ("potential_params", "Stage 0: potential_params must be a dict"),
        ("loss_names", "The integrator has no path losses"),
    ],
)
def test_stage_without_a_required_setting_raises(
    setting, match, cheap_integrator_params
):
    stage = _stage(cheap_integrator_params)
    if setting == "potential_params":
        del stage["potential_params"]
    else:
        del stage["integrator_params"]["loss_names"]
    reaction_path = Popcornn(
        images=MB_IMAGES, path_params={"name": "mlp"}, device="cpu", dtype="float64"
    )
    with pytest.raises(ValueError, match=match):
        reaction_path.optimize_path(stage)


def test_any_mapping_is_accepted_as_params(cheap_integrator_params):
    """A mapping that is not a dict, such as Hydra's ``DictConfig``, works."""
    reaction_path = Popcornn(
        images=MB_IMAGES,
        path_params=MappingProxyType({"name": "mlp"}),
        device="cpu",
        dtype="float64",
    )
    stage = _stage(cheap_integrator_params)
    stage["potential_params"] = MappingProxyType(stage["potential_params"])
    reaction_path.optimize_path(stage)


@pytest.mark.parametrize(
    "setting",
    [
        {"ts_search_rtol": -1.0},
        {"ts_search_atol": float("nan")},
        {"ts_search_rtol": "1e-2"},
    ],
)
def test_bad_ts_search_tolerance_raises_before_the_stage(
    setting, cheap_integrator_params
):
    """The stage-end search's tolerances are checked when the stage is built,
    so the path takes no step."""
    reaction_path = Popcornn(
        images=MB_IMAGES, path_params={"name": "mlp"}, device="cpu", dtype="float64"
    )
    before = [p.detach().clone() for p in reaction_path.path.parameters()]
    with pytest.raises(ValueError, match="must be a finite number >= 0"):
        reaction_path.optimize_path({**_stage(cheap_integrator_params), **setting})
    for p, p0 in zip(reaction_path.path.parameters(), before, strict=True):
        assert torch.equal(p, p0)


@pytest.mark.parametrize("key", ["rtol", "atol", "loss_rtol", "loss_atol"])
@pytest.mark.parametrize("value", [-1e-2, float("inf"), True, "1e-2"])
def test_bad_tolerance_raises(key, value):
    with pytest.raises(ValueError, match=f"{key} must be a finite number >= 0"):
        PathIntegrator(loss_names="pvre", max_batch=500, **{key: value})


def test_norm_must_be_a_string():
    """The integer 2, which YAML gives for an unquoted ``norm: 2``, is rejected."""
    with pytest.raises(ValueError, match="norm must be the string '2' or 'max'"):
        PathIntegrator(loss_names="pvre", norm=2, max_batch=500)


@pytest.mark.parametrize(
    ("t_init", "t_final"), [(-0.1, 1.0), (0.0, 2.0), (0.5, 0.5), (0.6, 0.4)]
)
def test_bounds_outside_the_path_raise(mb_path_cpu, t_init, t_final):
    integrator = ts_integrator(mb_path_cpu.device, True)
    with pytest.raises(ValueError, match="integration bounds must satisfy"):
        integrator.integrate_path(mb_path_cpu, t_init=t_init, t_final=t_final)


def test_path_in_another_dtype_raises(mb_path_cpu):
    integrator = ts_integrator(mb_path_cpu.device, True, dtype=torch.float32)
    with pytest.raises(ValueError, match="build PathIntegrator with device=path"):
        integrator.integrate_path(mb_path_cpu)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("device", [None, "cuda"])
def test_path_on_another_device_raises(mb_path_cpu, device):
    """``device=None`` lets padaquad pick the GPU, which a CPU path is not on."""
    integrator = ts_integrator(device, True)
    with pytest.raises(ValueError, match="build PathIntegrator with device=path"):
        integrator.integrate_path(mb_path_cpu)


@pytest.mark.parametrize("threshold", [0, -1.0, float("nan"), True, "0.1"])
def test_bad_threshold_raises(mb_path_cpu, threshold):
    with pytest.raises(ValueError, match="threshold must be None or a finite number"):
        ts_optimizer(mb_path_cpu, threshold=threshold)


def test_numpy_threshold_and_patience_are_accepted(mb_path_cpu):
    optimizer = ts_optimizer(
        mb_path_cpu, threshold=np.float32(0.1), patience=np.int64(3)
    )
    assert optimizer.patience == 3


@pytest.mark.parametrize("patience", [0, -1, 1.5, True])
def test_bad_patience_raises(mb_path_cpu, patience):
    with pytest.raises(ValueError, match="patience must be an integer >= 1"):
        ts_optimizer(mb_path_cpu, threshold=1.0, patience=patience)


@pytest.mark.parametrize("name", ["adamm", "lr_scheduler", "optimizer"])
def test_unknown_optimizer_raises(mb_path_cpu, name):
    """``lr_scheduler`` and ``Optimizer`` are in ``torch.optim`` but are not
    optimizers."""
    with pytest.raises(ValueError, match="Unknown optimizer"):
        ts_optimizer(mb_path_cpu, optimizer={"name": name})


def test_linear_path_cannot_be_optimized(cheap_integrator_params):
    """``optimize_path`` on the ``linear`` path names the path before any stage
    is built."""
    reaction_path = Popcornn(
        images=MB_IMAGES, path_params={"name": "linear"}, device="cpu", dtype="float64"
    )
    with pytest.raises(ValueError, match=f"{NO_PARAMETERS}, so it cannot be optimized"):
        reaction_path.optimize_path(_stage(cheap_integrator_params))


def test_path_optimizer_rejects_the_linear_path():
    path = make_path(
        MB_IMAGES, "muller_brown", torch.device("cpu"), torch.float64, name="linear"
    )
    with pytest.raises(ValueError, match=f"{NO_PARAMETERS}, so it cannot be optimized"):
        ts_optimizer(path)


@pytest.mark.parametrize(
    "activation", ["nope", "linear", "threshold", "prelu", "rrelu"]
)
def test_unknown_activation_raises(activation):
    """``linear`` names ``nn.Linear`` and ``threshold`` needs arguments: neither
    is an activation the path can use."""
    cpu, dtype = torch.device("cpu"), torch.float64
    images = process_images(MB_IMAGES, device=cpu, dtype=dtype)
    with pytest.raises(ValueError, match="Unknown activation"):
        get_path("mlp", images=images, activation=activation, device=cpu, dtype=dtype)
