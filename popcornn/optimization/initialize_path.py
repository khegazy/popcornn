"""Fit the path through given configurations before it is optimized."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import torch

from popcornn.optimization.optimizer import _check_trainable

if TYPE_CHECKING:
    from popcornn.paths.base_path import BasePath

logger = logging.getLogger(__name__)

# initialize_path stops once _loss_init (the mean squared displacement over all
# coordinates of all target points, in Å^2 for atomic systems) is below this.
# Tests import it rather than copying the value.
INIT_LOSS_THRESHOLD = 1e-8


def randomly_initialize_path(
    path: BasePath,
    n_points: int,
    order_points: bool = False,
    seed: int | None = None,
) -> BasePath:
    """Fit the path through random points between the reactant and the product.

    Draws ``n_points`` random configurations uniformly inside the box whose
    corners are the reactant and the product (each coordinate between its
    reactant and product values), places them at evenly spaced values of
    the path parameter ``t`` strictly between 0 and 1, and fits the path
    through them with ``initialize_path``. The first coordinate is always
    sorted from its reactant value toward its product value along ``t``;
    the others only when ``order_points`` is True. Nothing in popcornn calls
    it.

    Parameters
    ----------
    path : BasePath
        The path to fit.
    n_points : int
        The number of random points.
    order_points : bool, default False
        If True, sort every coordinate, so that each one changes
        monotonically from the reactant to the product.
    seed : int, optional
        Seed for torch's global random number generator. If None, the
        generator is not reseeded.

    Returns
    -------
    BasePath
        The fitted path (the same object, changed in place).
    """
    if seed is not None:
        torch.manual_seed(seed)

    # Evenly spaced t strictly between 0 and 1, shape [n_points, 1].
    times = torch.unsqueeze(
        torch.linspace(0, 1, n_points + 2, device=path.device)[1:-1], -1
    )
    times.requires_grad = False

    n_dims = len(path.initial_position)
    rnd_dims = []
    for idx in range(n_dims):
        min_val = torch.min(
            torch.tensor(
                [path.initial_position[idx], path.final_position[idx]],
                device=path.device,
            )
        ).item()
        max_val = torch.max(
            torch.tensor(
                [path.initial_position[idx], path.final_position[idx]],
                device=path.device,
            )
        ).item()
        rnd_vals = (
            torch.rand(n_points, 1, device=path.device) * (max_val - min_val) + min_val
        )
        if order_points or idx == 0:
            # Sort from the reactant's value toward the product's.
            descending = path.initial_position[idx] > path.final_position[idx]
            rnd_dims.append(
                torch.sort(rnd_vals, axis=0, descending=descending.item()).values
            )
        else:
            rnd_dims.append(rnd_vals)
    rnd_dims = torch.cat(rnd_dims, dim=-1)

    return initialize_path(path, times, rnd_dims)


def _loss_init(
    path: BasePath, times: torch.Tensor, positions: torch.Tensor
) -> torch.Tensor:
    """Return the mean squared displacement between the path at ``times`` and ``positions``.

    This is the loss ``initialize_path`` minimizes. For a periodic system,
    each displacement is first shifted by whole cell vectors into the range
    from -0.5 to 0.5 cell vectors along each periodic direction
    (``wrap_positions`` with ``center=0.0``), which is its nearest periodic
    copy whenever that copy is closer than half the cell's smallest
    face-to-face width.

    Parameters
    ----------
    path : BasePath
        The path.
    times : torch.Tensor
        The values of the path parameter ``t``, shape ``[N]`` or ``[N, 1]``.
    positions : torch.Tensor
        The target positions, shape ``[N, D]`` (Å for atomic systems).

    Returns
    -------
    torch.Tensor
        The mean over all ``N * D`` squared displacements, a 0-d tensor
        (Å^2 for atomic systems).

    Raises
    ------
    ValueError
        If the path's positions at ``times`` and ``positions`` differ in
        shape.
    """
    preds = path(times).positions
    if preds.shape != positions.shape:
        msg = f"Shapes do not match: {preds.shape} != {positions.shape}"
        raise ValueError(msg)
    disp = positions - preds
    if path.transform is not None:
        disp = path.transform(disp, center=0.0)
    return torch.mean(disp**2)


def initialize_path(
    path: BasePath,
    times: torch.Tensor,
    init_points: torch.Tensor,
    lr: float = 0.001,
    max_steps: int = 10000,  # 5000
) -> BasePath:
    """Fit the path's parameters so that it passes through given points at given ``t``.

    ``Popcornn`` calls it when it gets more than two images: the images
    become the target points, at evenly spaced values of the path parameter
    ``t``, and the Adam optimizer (a gradient-descent method) minimizes
    the mean squared displacement between the path and the images until the path passes
    through them. Progress is logged at INFO (start and end) and DEBUG
    (every 1000 steps) on the ``popcornn.optimization.initialize_path``
    logger.

    Parameters
    ----------
    path : BasePath
        The path to fit. It must have trainable parameters, which the
        ``linear`` path does not.
    times : torch.Tensor
        The values of ``t`` of the target points, in [0, 1]; shape ``[N]`` or
        ``[N, 1]``.
    init_points : torch.Tensor
        The target positions, shape ``[N, D]`` (Å for atomic systems).
    lr : float, default 0.001
        The learning rate of Adam, the size of its steps in the path's
        parameters.
    max_steps : int, default 10000
        The most Adam steps; 0 only evaluates the loss. The loss is checked
        before each step and the fit stops as soon as it is below
        ``INIT_LOSS_THRESHOLD`` (1e-8), so the returned path meets the
        threshold whenever the fit converges. If ``max_steps`` is reached
        first, a warning is logged and the path is returned as it is.

    Returns
    -------
    BasePath
        The fitted path (the same object, changed in place).

    Raises
    ------
    ValueError
        If the path has no trainable parameters (the ``linear`` path), if
        ``max_steps`` is negative, if ``init_points`` does not match the
        shape of the path's positions at ``times``, or if the loss is NaN or
        infinite (a NaN or infinite target or path output).
    """
    if max_steps < 0:
        msg = f"max_steps must be >= 0, got {max_steps}"
        raise ValueError(msg)
    _check_trainable(path, "fitted to intermediate images")
    logger.info("Beginning path initialization")
    optimizer = torch.optim.Adam(path.parameters(), lr=lr)
    for n_steps in range(max_steps + 1):
        optimizer.zero_grad()
        loss = _loss_init(path, times, init_points)
        # A NaN loss never passes the threshold check, so without this a NaN
        # target would run every step and return NaN parameters.
        if not torch.isfinite(loss):
            msg = (
                f"Path initialization loss is {loss.item()} at step {n_steps}; "
                "check init_points and the path for NaN or Inf"
            )
            raise ValueError(msg)
        # Checked before stepping, so that the path returned is the one that
        # met it.
        if loss.item() < INIT_LOSS_THRESHOLD:
            break
        if n_steps == max_steps:
            logger.warning(
                f"Path initialization did not converge after {max_steps} iterations: "
                f"loss {loss.item():.3e} is not below {INIT_LOSS_THRESHOLD:g}"
            )
            break
        loss.backward()
        optimizer.step()
        if n_steps % 1000 == 0:
            logger.debug(f"\tIteration {n_steps}: Loss {loss.item():.4}")

    # n_steps is now the number of Adam steps taken.
    logger.info(f"Finished path initialization after {n_steps} iterations")
    return path
