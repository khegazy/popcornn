"""The potential energy as a loss."""

from __future__ import annotations

from .base_loss import PathLoss, register_loss


@register_loss("E")
class Energy(PathLoss):
    """The potential energy :math:`E` (eV for atomic systems).

    As a path loss it lowers the average energy along the path: its
    integral over ``t`` from 0 to 1 is the energy averaged over ``t``. As a
    TS loss or a TS region loss it lowers the energy at or around the TS.
    """

    requires = ("energies",)

    def evaluate(self, variables):
        return variables["energies"]
