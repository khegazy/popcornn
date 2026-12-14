from __future__ import annotations

import logging

import pytest
import torch
from ase.io import read

from popcornn import Popcornn
from popcornn.path import (
    MLP,
    BasePath,
    checks,
    get_path,
    register_path,
)
from popcornn.potential import get_potential
from popcornn.tools import process_images
from tests import CPU, IMAGES_DIR, MB_ENDPOINTS, MB_IMAGES, mb_stage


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

    path = get_path("mlp", images=images, device=device, dtype=dtype)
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
        device=device,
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
        device=device,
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


def _off_endpoints_path(register_name, shift_reactant, shift_product):
    """Register a straight-line path that starts and ends off its images by the given shifts, and return its class."""

    @register_path(register_name)
    class OffEndpoints(BasePath):
        def get_positions(self, time):
            line = self.initial_position + time * (
                self.final_position - self.initial_position
            )
            return line + (1 - time) * shift_reactant + time * shift_product

    return OffEndpoints


@pytest.mark.parametrize(
    ("shift_reactant", "shift_product"),
    [(0.5, 0.0), (0.0, 0.5)],
    ids=["reactant", "product"],
)
def test_a_path_that_misses_an_endpoint_is_refused_before_a_run(
    path_registry, shift_reactant, shift_product
):
    """A path whose positions at ``t = 0`` or ``t = 1`` are not the reactant or
    the product raises ``ValueError`` when it is built, from ``get_path`` and
    from ``Popcornn``, with the expected and the actual positions in the message;
    the barrier would be that of other endpoints."""
    _off_endpoints_path("off_endpoints", shift_reactant, shift_product)
    images = process_images(MB_ENDPOINTS, device=CPU, dtype=torch.float64)
    expected = images.positions[0, 0].item()
    with pytest.raises(
        ValueError,
        match=r"Path OffEndpoints: get_positions must return the reactant at "
        r"t = 0 and the product at t = 1 \(checked with the path's parameters as built\)",
    ) as error:
        get_path("off_endpoints", images=images, device=CPU, dtype=torch.float64)
    assert "Expected, at t = 0 and t = 1:" in str(error.value)
    assert f"{expected:.4f}" in str(error.value)
    assert "Actual:" in str(error.value)
    with pytest.raises(ValueError, match="Path OffEndpoints: get_positions must"):
        Popcornn(
            images=MB_ENDPOINTS,
            path_params={"name": "off_endpoints"},
            device="cpu",
            dtype="float64",
            quiet=True,
        )


@pytest.mark.parametrize(
    "images",
    [MB_IMAGES, str(IMAGES_DIR / "LJ13.xyz"), str(IMAGES_DIR / "OC20NEB.xyz")],
    ids=["muller_brown", "lj13", "slab_with_fixed_atoms"],
)
@pytest.mark.parametrize("name", ["linear", "mlp", "planted_softmax", "soft_one_hot"])
def test_the_built_in_paths_pass_the_endpoint_check_and_it_changes_nothing(
    name, images, dtype
):
    """Each built-in path starts and ends at its images to the tolerance of the
    check, in float32 and float64, with the straight line the one that is off by
    rounding; the check leaves the random state and the parameters alone, so
    runs are bit-for-bit those of a path that was never checked."""
    images = process_images(images, device=CPU, dtype=dtype)
    path = get_path(name, images=images, device=CPU, dtype=dtype)
    rng_state = torch.get_rng_state()
    parameters = [parameter.detach().clone() for parameter in path.parameters()]
    checks.endpoints(path)
    assert torch.equal(torch.get_rng_state(), rng_state)
    for parameter, before in zip(path.parameters(), parameters, strict=True):
        assert torch.equal(parameter.detach(), before)
        assert parameter.grad is None


def test_a_path_class_must_define_get_positions(path_registry):
    """A subclass of ``BasePath`` that does not define ``get_positions`` is
    refused when it is registered, with a message that names the method, not
    later as a path with no trainable parameters."""

    class NoPositions(BasePath):
        pass

    with pytest.raises(
        TypeError, match="register_path: NoPositions must define get_positions"
    ):
        register_path("no_positions")(NoPositions)
    assert "no_positions" not in path_registry


def test_a_path_constructor_must_accept_the_keywords_of_get_path(path_registry):
    """A path whose ``__init__`` takes no ``**kwargs`` is refused when it is
    registered, with a message that tells to accept ``**kwargs`` and pass them to
    ``super().__init__``, not as a bare ``TypeError`` from ``get_path``."""

    class NoKwargs(BasePath):
        def __init__(self, width=4):
            super().__init__()

        def get_positions(self, time):
            return time

    with pytest.raises(
        TypeError,
        match=r"register_path: the constructor of NoKwargs must accept the keywords "
        r"images, device, dtype \(for example, a \*\*kwargs parameter passed to "
        r"super\(\).__init__\(\*\*kwargs\)\)",
    ):
        register_path("no_kwargs")(NoKwargs)
    assert "no_kwargs" not in path_registry


@pytest.mark.parametrize("name", ["linear", "mlp", "planted_softmax", "soft_one_hot"])
def test_the_endpoint_check_allows_for_the_rounding_of_large_coordinates(name):
    """In float32 the straight line ``x0 + 1 * (x1 - x0)`` is off by up to half a
    unit in the last place of the largest coordinate, which is more than a
    tolerance of a few epsilon at the scale 1; the check scales with the
    coordinates, so these built-in paths pass: a coordinate of 90, an atomic
    system scaled by 100."""
    cases = [
        process_images([[90.0, 3.0], [0.0123, 3.0]], device=CPU, dtype=torch.float32)
    ]
    atoms = read(IMAGES_DIR / "T1x.xyz", index=":")
    for frame in atoms:
        frame.positions *= 100
    cases.append(process_images(atoms, device=CPU, dtype=torch.float32))
    for images in cases:
        get_path(name, images=images, device=CPU, dtype=torch.float32)


def test_a_path_that_returns_another_dtype_is_still_accepted(path_registry):
    """The comparison converts the positions to the endpoints' dtype, so a user
    path that returns float64 positions from a float32 path runs as it did."""

    @register_path("double_line")
    class DoubleLine(BasePath):
        def get_positions(self, time):
            line = self.initial_position + time * (
                self.final_position - self.initial_position
            )
            return line.double()

    images = process_images(MB_ENDPOINTS, device=CPU, dtype=torch.float32)
    get_path("double_line", images=images, device=CPU, dtype=torch.float32)
