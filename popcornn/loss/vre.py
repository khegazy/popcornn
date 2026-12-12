"""The variational reaction energy (VRE) loss and its difference from pVRE."""

from __future__ import annotations

import torch

from .base_loss import PathLoss, register_loss
from .pvre import pVRE


@register_loss("vre")
class VRE(PathLoss):
    r"""The variational reaction energy (VRE) loss, :math:`\lVert \mathbf{F} \rVert \lVert \mathbf{v} \rVert`.

    The product of the force's and the velocity's Euclidean norms, in eV per
    unit ``t`` for atomic systems. Minimizing its integral gives a
    minimum-energy path (MEP). VRE is due to Crehuet and Bofill, 2005,
    *J. Chem. Phys.* 122, 234105,
    `doi:10.1063/1.1927521 <https://doi.org/10.1063/1.1927521>`__; popcornn
    uses it as a path-integral loss in the form of Hegazy et al., 2026,
    `arXiv:2611.22272 <https://arxiv.org/abs/2611.22272>`__, Sec. 2.1, Eq. 3.
    """

    requires = ("forces", "velocities")

    def evaluate(self, variables):
        F = torch.linalg.norm(variables["forces"], dim=-1, keepdim=True)
        V = torch.linalg.norm(variables["velocities"], dim=-1, keepdim=True)
        return F * V


@register_loss("vre_error")
class VREError(PathLoss):
    r"""The variational error, ``vre`` minus ``pvre``.

    .. math::

       \ell = \lVert \mathbf{F} \rVert \lVert \mathbf{v} \rVert - |\mathbf{v} \cdot \mathbf{F}|

    Zero wherever the force is parallel or antiparallel to the path, and
    positive otherwise (Hegazy et al., 2026,
    `arXiv:2611.22272 <https://arxiv.org/abs/2611.22272>`__, Supplementary
    Note B.3, Eq. B40). Every path that follows the force, toward any
    stationary point, makes it zero, so it does not select the right TS on
    its own.
    """

    requires = ("forces", "velocities")

    def __init__(self):
        self._pvre = pVRE()
        self._vre = VRE()

    def evaluate(self, variables):
        return self._vre.evaluate(variables) - self._pvre.evaluate(variables)
