"""The force magnitude as a loss."""

from __future__ import annotations

import torch

from .base_loss import PathLoss, register_loss


@register_loss("F_mag")
class ForceMagnitude(PathLoss):
    r"""The Euclidean norm of the force over all coordinates, :math:`\lVert \mathbf{F} \rVert_2`.

    In eV/Å for atomic systems.

    Useful as a TS loss or a TS region loss: it lowers the force at or
    around the TS, which is zero at a saddle point.
    """

    requires = ("forces",)

    def evaluate(self, variables):
        return torch.linalg.norm(variables["forces"], dim=-1, keepdim=True)
