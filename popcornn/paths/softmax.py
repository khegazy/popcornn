"""An experimental neural-network path whose hidden units are normalized bumps along the path."""

from __future__ import annotations

import torch
from torch import nn

from .base_path import BasePath
from .linear import LinearPath


class SquaredSoftmax(nn.Module):
    r"""Softmax of the negative squared, scaled inputs over the hidden units, $h = \mathrm{softmax}(-(s z)^2)$.

    It is the activation of [`SoftMaxPath`][popcornn.paths.softmax.SoftMaxPath]
    and equals [`popcornn.paths.mlp.SquaredSoftmax`][popcornn.paths.mlp.SquaredSoftmax]
    with ``tau = sharpening**2``.
    """

    def __init__(self, sharpening=1):
        """Store the sharpening factor.

        Parameters
        ----------
        sharpening : float, default 1
            Factor ``s`` that multiplies the inputs before they are squared;
            larger values give narrower bumps.
        """
        super().__init__()
        self.sharpening = sharpening

    def forward(self, x):
        """Apply the activation along the last dimension of ``x``."""
        return torch.softmax(-((x * self.sharpening) ** 2), dim=-1)


class SoftMaxPath(BasePath):
    r"""An experimental neural-network path with one hidden layer of normalized bumps.

    The configuration at path parameter ``t`` is

    $$x(t) = x_\text{base}(t) + (1 - t)\, t \cdot
    \Big[W_2\, \mathrm{softmax}\!\big(-(s\,(w_1 t' + b_1))^2\big) + b_2\Big],
    \qquad t' = 2t - 1,$$

    where $w_1, b_1$ are the weights and biases of the first layer (one per
    hidden unit), $W_2, b_2$ those of the output layer, and $s$ is
    ``sharpening``. The softmax runs over the ``width`` hidden units, so each
    unit acts
    as a bump centered where its input $w_1 t' + b_1$ crosses zero. The
    endpoints are fixed as in [`MLPpath`][popcornn.paths.mlp.MLPpath], and
    coordinates of fixed atoms follow the base path. This is the same network
    as ``MLPpath(activation="softmax", depth=2, kappa=sharpening**2)``. It is
    selected with ``name: softmax``; use ``mlp`` unless you are comparing
    representations.
    """

    def __init__(
        self,
        width: int = 128,
        # depth: int = 2,
        sharpening: float = 1,
        base: BasePath = None,
        **kwargs,
    ):
        """Build the network.

        Parameters
        ----------
        width : int, default 128
            Number of hidden units (bumps).
        sharpening : float, default 1
            Factor ``s`` of the activation; larger values give narrower
            bumps.
        base : BasePath or None, default None
            The path the correction is added to. If None, the straight line,
            [`LinearPath`][popcornn.paths.linear.LinearPath].
        **kwargs
            ``images``, ``device`` and ``dtype``, passed to
            [`BasePath`][popcornn.paths.base_path.BasePath] (and to the
            default base path).
        """
        super().__init__(**kwargs)

        self.mlp = nn.Sequential(
            nn.Linear(1, width, dtype=self.dtype, bias=True),
            SquaredSoftmax(sharpening=sharpening),
            nn.Linear(
                width, self.final_position.shape[-1], dtype=self.dtype, bias=True
            ),
        )
        # with torch.no_grad():
        #     self.mlp[0].bias.mul_(self.mlp[0].weight.squeeze(-1))
        self.mlp.to(self.device)
        self.neval = 0

        self.base = base if base is not None else LinearPath(**kwargs)

    def get_positions(self, time: float):
        """Compute the configuration at each value of the path parameter.

        Parameters
        ----------
        time : torch.Tensor
            Values of the path parameter ``t`` in ``[0, 1]``, shape
            ``[N, 1]``.

        Returns
        -------
        torch.Tensor
            Configurations of shape ``[N, D]``.
        """
        # The factor (1 - time) * time is zero at t = 0 and t = 1, so the
        # learned correction vanishes there and the path matches the reactant
        # and product exactly, whatever the network's weights.
        # The network's input is rescaled to t' = 2t - 1 in [-1, 1].
        mlp_out = self.mlp(2 * time - 1) * (1 - time) * time
        # Fixed atoms get no correction and follow the base path.
        if self.fix_positions is not None:
            mlp_out[:, self.fix_positions] = 0.0
        base_out = self.base.get_positions(time)
        return base_out + mlp_out
