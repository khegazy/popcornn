from __future__ import annotations

import logging

import pytest
import torch

from popcornn import Popcornn
from popcornn.path import (
    MLP,
    get_path,
    register_path,
)
from popcornn.potential import get_potential
from popcornn.tools import process_images
from tests import CPU, IMAGES_DIR, MB_ENDPOINTS, mb_stage


def test_linear(dtype, device):
    images = process_images(
        str(IMAGES_DIR / "muller_brown.json"), device=device, dtype=dtype
    )
    path = get_path("linear", images=images, device=device, dtype=dtype)
    assert path.transform is None

    path_output = path()
    assert path_output.time.shape == (101, 1)
    assert path_output.time.device.type == device.type
    assert path_output.time.dtype == dtype
    assert torch.allclose(
        path_output.time,
        torch.linspace(0, 1, 101, device=device, dtype=dtype).view(-1, 1),
    )
    assert path_output.positions.shape == (101, 2)
    assert path_output.positions.device.type == device.type
    assert path_output.positions.dtype == dtype
    assert torch.allclose(
        path_output.positions,
        torch.stack(
            [
                torch.linspace(-0.558, -0.050, 101, device=device, dtype=dtype),
                torch.linspace(1.442, 0.467, 101, device=device, dtype=dtype),
            ],
            dim=1,
        ),
        atol=1e-5,
    )

    path_output = path(torch.linspace(0, 1, 11, device=device, dtype=dtype))
    assert path_output.time.shape == (11, 1)
    assert path_output.time.device.type == device.type
    assert path_output.time.dtype == dtype
    assert torch.allclose(
        path_output.time,
        torch.linspace(0, 1, 11, device=device, dtype=dtype).view(-1, 1),
    )
    assert path_output.positions.shape == (11, 2)
    assert path_output.positions.device.type == device.type
    assert path_output.positions.dtype == dtype
    assert torch.allclose(
        path_output.positions,
        torch.stack(
            [
                torch.linspace(-0.558, -0.050, 11, device=device, dtype=dtype),
                torch.linspace(1.442, 0.467, 11, device=device, dtype=dtype),
            ],
            dim=1,
        ),
        atol=1e-5,
    )


def test_linear_forces_without_requires_grad(dtype, device):
    """The ``linear`` path's positions depend on nothing that requires
    gradients, yet a potential that computes forces by autograd works on it
    with a plain ``t``, and gives the same energies and forces as at a ``t``
    that requires gradients. The returned positions are unchanged."""
    images = process_images(
        str(IMAGES_DIR / "muller_brown.json"), device=device, dtype=dtype
    )
    path = get_path("linear", images=images, device=device, dtype=dtype)
    path.set_potential(
        get_potential("muller_brown", images=images, device=device, dtype=dtype)
    )
    t = torch.linspace(0, 1, 11, device=device, dtype=dtype)

    output = path(t, return_energies=True, return_forces=True)
    reference = path(
        t.clone().requires_grad_(True), return_energies=True, return_forces=True
    )
    assert not output.positions.requires_grad
    assert output.energies.shape == (11, 1)
    assert output.forces.shape == (11, 2)
    torch.testing.assert_close(
        output.positions, reference.positions.detach(), rtol=0.0, atol=0.0
    )
    torch.testing.assert_close(
        output.energies, reference.energies.detach(), rtol=0.0, atol=0.0
    )
    torch.testing.assert_close(
        output.forces, reference.forces.detach(), rtol=0.0, atol=0.0
    )


@pytest.mark.parametrize("n", [1, 0, -1])
def test_soft_one_hot_needs_two_bumps(n):
    """``n < 2`` raises a ``ValueError`` naming ``n`` (``n = 1`` used to divide by
    zero, and ``n = 0`` to give a degenerate path silently)."""
    cpu, dtype = torch.device("cpu"), torch.float64
    images = process_images(
        str(IMAGES_DIR / "muller_brown.json"), device=cpu, dtype=dtype
    )
    with pytest.raises(ValueError, match=rf"n >= 2 .* got n={n}\."):
        get_path("soft_one_hot", n=n, images=images, device=cpu, dtype=dtype)
    # The smallest valid n gives a path through both endpoints.
    path = get_path("soft_one_hot", n=2, images=images, device=cpu, dtype=dtype)
    positions = path(torch.tensor([0.0, 1.0], dtype=dtype)).positions
    torch.testing.assert_close(positions, images.positions, rtol=0.0, atol=1e-12)


def test_mlp(dtype, device, caplog):
    caplog.set_level(logging.DEBUG, logger="popcornn")
    images = process_images(
        str(IMAGES_DIR / "muller_brown.json"), device=device, dtype=dtype
    )
    path = get_path("mlp", images=images, device=device, dtype=dtype)

    path_output = path()
    assert path_output.time.shape == (101, 1)
    assert path_output.time.device.type == device.type
    assert path_output.time.dtype == dtype
    assert torch.allclose(
        path_output.time,
        torch.linspace(0, 1, 101, device=device, dtype=dtype).view(-1, 1),
    )
    assert path_output.positions.shape == (101, 2)
    assert path_output.positions.device.type == device.type
    assert path_output.positions.dtype == dtype
    assert torch.allclose(
        path_output.positions[0],
        torch.tensor([-0.558, 1.442], device=device, dtype=dtype),
        atol=1e-5,
    )
    assert torch.allclose(
        path_output.positions[-1],
        torch.tensor([-0.050, 0.467], device=device, dtype=dtype),
        atol=1e-5,
    )
    assert not torch.allclose(
        path_output.positions[50],
        torch.tensor([-0.304, 0.9545], device=device, dtype=dtype),
        atol=1e-5,
    )

    path_output = path(torch.linspace(0, 1, 11, device=device, dtype=dtype))
    assert path_output.time.shape == (11, 1)
    assert path_output.time.device.type == device.type
    assert path_output.time.dtype == dtype
    assert torch.allclose(
        path_output.time,
        torch.linspace(0, 1, 11, device=device, dtype=dtype).view(-1, 1),
    )
    assert path_output.positions.shape == (11, 2)
    assert path_output.positions.device.type == device.type
    assert path_output.positions.dtype == dtype
    assert torch.allclose(
        path_output.positions[0],
        torch.tensor([-0.558, 1.442], device=device, dtype=dtype),
        atol=1e-5,
    )
    assert torch.allclose(
        path_output.positions[-1],
        torch.tensor([-0.050, 0.467], device=device, dtype=dtype),
        atol=1e-5,
    )
    assert not torch.allclose(
        path_output.positions[5],
        torch.tensor([-0.304, 0.9545], device=device, dtype=dtype),
        atol=1e-5,
    )

    path = get_path("mlp", images=images, device=torch.device("cpu"), dtype=dtype)
    assert path.mlp.__repr__() == (
        "Sequential(\n"
        "  (0): Linear(in_features=1, out_features=128, bias=True)\n"
        "  (1): GELU(approximate='none')\n"
        "  (2): Linear(in_features=128, out_features=2, bias=True)\n"
        ")"
    )

    path = get_path(
        "mlp",
        width=2,
        depth=2,
        activation="gelu",
        images=images,
        device=torch.device("cpu"),
        dtype=dtype,
    )
    assert path.mlp.__repr__() == (
        "Sequential(\n"
        "  (0): Linear(in_features=1, out_features=2, bias=True)\n"
        "  (1): GELU(approximate='none')\n"
        "  (2): Linear(in_features=2, out_features=2, bias=True)\n"
        ")"
    )

    path = get_path(
        "mlp",
        width=64,
        depth=3,
        activation="elu",
        images=images,
        device=torch.device("cpu"),
        dtype=dtype,
    )
    assert path.mlp.__repr__() == (
        "Sequential(\n"
        "  (0): Linear(in_features=1, out_features=64, bias=True)\n"
        "  (1): ELU(alpha=1.0)\n"
        "  (2): Linear(in_features=64, out_features=64, bias=True)\n"
        "  (3): ELU(alpha=1.0)\n"
        "  (4): Linear(in_features=64, out_features=2, bias=True)\n"
        ")"
    )

    # get_path logs one model summary per path built (4 above), at DEBUG
    summaries = [r.getMessage() for r in caplog.records if r.name == "popcornn.path"]
    assert len(summaries) == 4
    assert all(m.startswith("Built path:\nMLP(") for m in summaries)


# TODO: Implement test for input reshape
@pytest.mark.skip(reason="Input reshape tests are not implemented yet.")
def test_input():
    pass


# TODO: Implement test for output reshape
@pytest.mark.skip(reason="Output reshape tests are not implemented yet.")
def test_output():
    pass


def test_unwrap():
    images = process_images(
        str(IMAGES_DIR / "LJ35.xyz"),
        unwrap_positions=True,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    path = get_path(
        "linear", images=images, device=torch.device("cpu"), dtype=torch.float32
    )
    assert path.transform is not None
    assert torch.allclose(
        path(torch.tensor([0.5])).positions,
        torch.tensor(
            [
                [
                    5.61231020e-01,
                    3.24026880e-01,
                    4.58243210e-01,
                    -2.06421651e-17,
                    6.48053770e-01,
                    3.20770249e00,
                    5.61231020e-01,
                    3.24026880e-01,
                    2.29121606e00,
                    -5.61231020e-01,
                    1.62013441e00,
                    1.37472964e00,
                    -5.11837599e-17,
                    1.29610753e00,
                    4.58243210e-01,
                    -5.61231020e-01,
                    1.62013441e00,
                    3.20770249e00,
                    -5.11837599e-17,
                    1.29610753e00,
                    2.29121606e00,
                    2.80615511e-01,
                    1.62013442e-01,
                    1.37472964e00,
                    -5.61231020e-01,
                    2.26818818e00,
                    4.58243210e-01,
                    -1.12246205e00,
                    2.59221506e00,
                    3.20770249e00,
                    -5.61231020e-01,
                    2.26818818e00,
                    2.29121606e00,
                    1.12246205e00,
                    6.48053770e-01,
                    1.37472964e00,
                    1.68369307e00,
                    3.24026880e-01,
                    4.58243210e-01,
                    1.12246205e00,
                    6.48053770e-01,
                    3.20770249e00,
                    1.68369307e00,
                    3.24026880e-01,
                    2.29121606e00,
                    5.61231020e-01,
                    1.62013441e00,
                    1.37472964e00,
                    1.12246205e00,
                    1.29610753e00,
                    4.58243210e-01,
                    5.61231020e-01,
                    1.62013441e00,
                    3.20770249e00,
                    1.12246205e00,
                    1.29610753e00,
                    2.29121606e00,
                    -1.02367520e-16,
                    2.59221506e00,
                    1.37472964e00,
                    5.61231020e-01,
                    2.26818818e00,
                    4.58243210e-01,
                    -1.02367520e-16,
                    2.59221506e00,
                    3.20770249e00,
                    5.61231020e-01,
                    2.26818818e00,
                    2.29121606e00,
                    2.24492410e00,
                    6.48053770e-01,
                    1.37472964e00,
                    2.80615512e00,
                    3.24026880e-01,
                    4.58243210e-01,
                    2.24492410e00,
                    6.48053770e-01,
                    3.20770249e00,
                    2.80615512e00,
                    3.24026880e-01,
                    2.29121606e00,
                    1.68369307e00,
                    1.62013441e00,
                    1.37472964e00,
                    2.24492410e00,
                    1.29610753e00,
                    4.58243210e-01,
                    1.68369307e00,
                    1.62013441e00,
                    3.20770249e00,
                    2.24492410e00,
                    1.29610753e00,
                    2.29121606e00,
                    1.12246205e00,
                    2.59221506e00,
                    1.37472964e00,
                    1.68369307e00,
                    2.26818818e00,
                    4.58243210e-01,
                    1.12246205e00,
                    2.59221506e00,
                    3.20770249e00,
                    1.68369307e00,
                    2.26818818e00,
                    2.29121606e00,
                ]
            ]
        ),
        atol=1e-5,
    )

    images = process_images(
        str(IMAGES_DIR / "LJ35.xyz"),
        unwrap_positions=False,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    path = get_path(
        "linear", images=images, device=torch.device("cpu"), dtype=torch.float32
    )
    assert path.transform is not None
    assert torch.allclose(
        path(torch.tensor([0.5])).positions,
        torch.tensor(
            [
                [
                    5.61231020e-01,
                    3.24026880e-01,
                    4.58243210e-01,
                    -2.06421651e-17,
                    6.48053770e-01,
                    3.20770249e00,
                    5.61231020e-01,
                    3.24026880e-01,
                    2.29121606e00,
                    -5.61231020e-01,
                    1.62013441e00,
                    1.37472964e00,
                    -5.11837599e-17,
                    1.29610753e00,
                    4.58243210e-01,
                    -5.61231020e-01,
                    1.62013441e00,
                    3.20770249e00,
                    -5.11837599e-17,
                    1.29610753e00,
                    2.29121606e00,
                    -5.61231025e-01,
                    1.62013441e00,
                    1.37472964e00,
                    -5.61231020e-01,
                    2.26818818e00,
                    4.58243210e-01,
                    -1.12246205e00,
                    2.59221506e00,
                    3.20770249e00,
                    -5.61231020e-01,
                    2.26818818e00,
                    2.29121606e00,
                    1.12246205e00,
                    6.48053770e-01,
                    1.37472964e00,
                    1.68369307e00,
                    3.24026880e-01,
                    4.58243210e-01,
                    1.12246205e00,
                    6.48053770e-01,
                    3.20770249e00,
                    1.68369307e00,
                    3.24026880e-01,
                    2.29121606e00,
                    5.61231020e-01,
                    1.62013441e00,
                    1.37472964e00,
                    1.12246205e00,
                    1.29610753e00,
                    4.58243210e-01,
                    5.61231020e-01,
                    1.62013441e00,
                    3.20770249e00,
                    1.12246205e00,
                    1.29610753e00,
                    2.29121606e00,
                    -1.02367520e-16,
                    2.59221506e00,
                    1.37472964e00,
                    5.61231020e-01,
                    2.26818818e00,
                    4.58243210e-01,
                    -1.02367520e-16,
                    2.59221506e00,
                    3.20770249e00,
                    5.61231020e-01,
                    2.26818818e00,
                    2.29121606e00,
                    2.24492410e00,
                    6.48053770e-01,
                    1.37472964e00,
                    2.80615512e00,
                    3.24026880e-01,
                    4.58243210e-01,
                    2.24492410e00,
                    6.48053770e-01,
                    3.20770249e00,
                    2.80615512e00,
                    3.24026880e-01,
                    2.29121606e00,
                    1.68369307e00,
                    1.62013441e00,
                    1.37472964e00,
                    2.24492410e00,
                    1.29610753e00,
                    4.58243210e-01,
                    1.68369307e00,
                    1.62013441e00,
                    3.20770249e00,
                    2.24492410e00,
                    1.29610753e00,
                    2.29121606e00,
                    1.12246205e00,
                    2.59221506e00,
                    1.37472964e00,
                    1.68369307e00,
                    2.26818818e00,
                    4.58243210e-01,
                    1.12246205e00,
                    2.59221506e00,
                    3.20770249e00,
                    1.68369307e00,
                    2.26818818e00,
                    2.29121606e00,
                ]
            ]
        ),
        atol=1e-5,
    )


@pytest.mark.parametrize(
    "raw_images",
    [
        str(IMAGES_DIR / "muller_brown.json"),
        str(IMAGES_DIR / "LJ13.xyz"),
        str(IMAGES_DIR / "LJ35.xyz"),
    ],
)
@pytest.mark.parametrize("path_name", ["linear", "mlp"])
def test_velocity(raw_images, path_name, dtype, device):
    images = process_images(raw_images, device=device, dtype=dtype)
    path = get_path(path_name, images=images, device=device, dtype=dtype)
    velocity = path(
        torch.tensor([0.5], device=device, dtype=dtype), return_velocities=True
    ).velocities
    assert velocity is not None
    finite_difference = path(
        torch.tensor([0.5 - 1e-3, 0.5 + 1e-3], device=device, dtype=dtype)
    ).positions.diff(dim=0) / (2 * 1e-3)
    assert torch.allclose(velocity, finite_difference, atol=1e-3)


@pytest.mark.parametrize("path_name", ["linear", "mlp"])
def test_set_potential(path_name, dtype, device):
    images = process_images(
        str(IMAGES_DIR / "muller_brown.json"), device=device, dtype=dtype
    )
    path = get_path(path_name, images=images, device=device, dtype=dtype)
    assert path.potential is None
    with pytest.raises(
        AssertionError,
        match="Potential must be set by 'set_potential' before calling 'forward'",
    ):
        path(torch.tensor([0.5], device=device, dtype=dtype), return_energies=True)
    with pytest.raises(
        AssertionError,
        match="Potential must be set by 'set_potential' before calling 'forward'",
    ):
        path(
            torch.tensor([0.5], device=device, dtype=dtype),
            return_energies_decomposed=True,
        )
    with pytest.raises(
        AssertionError,
        match="Potential must be set by 'set_potential' before calling 'forward'",
    ):
        path(torch.tensor([0.5], device=device, dtype=dtype), return_forces=True)
    with pytest.raises(
        AssertionError,
        match="Potential must be set by 'set_potential' before calling 'forward'",
    ):
        path(
            torch.tensor([0.5], device=device, dtype=dtype),
            return_forces_decomposed=True,
        )
    potential = get_potential("muller_brown", images=images, device=device, dtype=dtype)
    path.set_potential(potential)
    assert path.potential is not None
    path_output = path(
        torch.tensor([0.5], requires_grad=True, device=device, dtype=dtype),
        return_energies=True,
    )
    assert path_output.energies is not None
    assert path_output.energies.shape == (1, 1)
    assert path_output.energies.device.type == device.type
    assert path_output.energies.dtype == dtype
    assert torch.allclose(
        path_output.energies,
        potential(
            path(
                torch.tensor([0.5], requires_grad=True, device=device, dtype=dtype)
            ).positions
        ).energies,
        atol=1e-5,
    )
    assert path_output.energies.requires_grad is True
    with pytest.raises(
        ValueError, match="Potential MullerBrown cannot calculate energies_decomposed"
    ):
        path(
            torch.tensor([0.5], requires_grad=True, device=device, dtype=dtype),
            return_energies_decomposed=True,
        )
    path_output = path(
        torch.tensor([0.5], requires_grad=True, device=device, dtype=dtype),
        return_forces=True,
    )
    assert path_output.forces is not None
    assert path_output.forces.shape == (1, 2)
    assert path_output.forces.device.type == device.type
    assert path_output.forces.dtype == dtype
    assert torch.allclose(
        path_output.forces,
        potential(
            path(
                torch.tensor([0.5], requires_grad=True, device=device, dtype=dtype)
            ).positions
        ).forces,
        atol=1e-5,
    )
    assert path_output.forces.requires_grad is True
    with pytest.raises(
        ValueError, match="Potential MullerBrown cannot calculate forces_decomposed"
    ):
        path(
            torch.tensor([0.5], requires_grad=True, device=device, dtype=dtype),
            return_forces_decomposed=True,
        )

    torch.manual_seed(0)  # For reproducibility
    images = process_images(str(IMAGES_DIR / "LJ35.xyz"), device=device, dtype=dtype)
    path = get_path(path_name, images=images, device=device, dtype=dtype)
    # LJ35 is periodic, so lennard_jones needs a cutoff (3 sigma, ASE's default).
    potential = get_potential(
        "lennard_jones", cutoff=3.0, images=images, device=device, dtype=dtype
    )
    path.set_potential(potential)
    assert path.potential is not None
    path_output = path(
        torch.tensor([0.5], requires_grad=True, device=device, dtype=dtype),
        return_energies=True,
    )
    assert path_output.energies is not None
    assert path_output.energies.shape == (1, 1)
    assert path_output.energies.device.type == device.type
    assert path_output.energies.dtype == dtype
    assert torch.allclose(
        path_output.energies,
        potential(
            path(
                torch.tensor([0.5], requires_grad=True, device=device, dtype=dtype)
            ).positions
        ).energies,
        atol=1e-5,
    )
    assert path_output.energies.requires_grad is True
    path_output = path(
        torch.tensor([0.5], requires_grad=True, device=device, dtype=dtype),
        return_energies_decomposed=True,
    )
    assert path_output.energies_decomposed is not None
    # assert path_output.energies_decomposed.shape == (1, 4316)
    assert path_output.energies_decomposed.ndim == 2
    assert path_output.energies_decomposed.shape[0] == 1
    # assert 4000 < path_output.energies_decomposed.shape[1] < 4500  # TODO: Fix shape check
    assert path_output.energies_decomposed.device.type == device.type
    assert path_output.energies_decomposed.dtype == dtype
    assert torch.allclose(
        path_output.energies_decomposed,
        potential(
            path(
                torch.tensor([0.5], requires_grad=True, device=device, dtype=dtype)
            ).positions
        ).energies_decomposed,
        atol=1e-5,
    )
    assert path_output.energies_decomposed.grad_fn is not None
    path_output = path(
        torch.tensor([0.5], requires_grad=True, device=device, dtype=dtype),
        return_forces=True,
    )
    assert path_output.forces is not None
    assert path_output.forces.shape == (1, 105)
    assert path_output.forces.device.type == device.type
    assert path_output.forces.dtype == dtype
    assert torch.allclose(
        path_output.forces,
        potential(
            path(
                torch.tensor([0.5], requires_grad=True, device=device, dtype=dtype)
            ).positions
        ).forces,
        atol=1e-5,
    )
    assert path_output.forces.requires_grad is True
    path_output = path(
        torch.tensor([0.5], requires_grad=True, device=device, dtype=dtype),
        return_forces_decomposed=True,
    )
    assert path_output.forces_decomposed is not None
    # assert path_output.forces_decomposed.shape == (1, 4316, 105)
    assert path_output.forces_decomposed.ndim == 3
    assert path_output.forces_decomposed.shape[0] == 1
    # assert 4000 < path_output.forces_decomposed.shape[1] < 4500  # TODO: Fix shape check
    assert path_output.forces_decomposed.shape[2] == 105
    assert path_output.forces_decomposed.device.type == device.type
    assert path_output.forces_decomposed.dtype == dtype
    assert torch.allclose(
        path_output.forces_decomposed,
        potential(
            path(
                torch.tensor([0.5], requires_grad=True, device=device, dtype=dtype)
            ).positions
        ).forces_decomposed,
        atol=1e-5,
    )
    assert path_output.forces_decomposed.grad_fn is not None


def test_registered_path_is_found_and_runs_in_a_stage(
    path_registry, cheap_integrator_params
):
    """A class registered with the decorator is returned by ``get_path``,
    whatever the case of the name, and a ``Popcornn``'s ``path_params`` builds it."""

    @register_path("Test_MLP")
    class RegisteredMLP(MLP):
        pass

    images = process_images(MB_ENDPOINTS, device=CPU, dtype=torch.float64)
    assert path_registry["test_mlp"] is RegisteredMLP
    for name in ("test_mlp", "TEST_MLP"):
        path = get_path(name, images=images, device=CPU, dtype=torch.float64)
        assert type(path) is RegisteredMLP
    reaction_path = Popcornn(
        images=MB_ENDPOINTS,
        path_params={"name": "Test_MLP", "width": 8, "depth": 2},
        device="cpu",
        dtype="float64",
        quiet=True,
    )
    reaction_path.optimize_path(mb_stage(cheap_integrator_params))
    assert type(reaction_path.path) is RegisteredMLP
