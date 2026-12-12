"""The geodesic loss."""

from __future__ import annotations

import torch

from .base_loss import PathLoss, register_loss


@register_loss("geodesic")
class Geodesic(PathLoss):
    r"""The geodesic loss, :math:`\lVert \mathbf{F}^{(k)} \cdot \mathbf{v} \rVert_2`.

    For each of the ``K`` energy terms :math:`k` of a decomposed potential, the
    projection of its force :math:`\mathbf{F}^{(k)}` on the velocity
    :math:`\mathbf{v} = dx/dt` is taken, and the Euclidean norm over the ``K``
    projections is returned. With the ``repel`` potential, whose terms are
    pairs of atoms, this is the geodesic interpolation of Zhu, Thompson and
    Martínez, 2019, *J. Chem. Phys.* 150, 164103,
    `doi:10.1063/1.5090303 <https://doi.org/10.1063/1.5090303>`__, in the form
    of Hegazy et al., 2026,
    `arXiv:2611.22272 <https://arxiv.org/abs/2611.22272>`__, Sec. 4.1.3, Eq. 7
    (derived in Supplementary Note B.4). It is used in a first stage to
    remove atom clashes, and needs a potential that provides
    ``forces_decomposed``.
    """

    requires = ("forces_decomposed", "velocities")

    def evaluate(self, variables):
        projection = torch.einsum(
            "bki,bi->bk",
            variables["forces_decomposed"],
            variables["velocities"],
        )
        return torch.linalg.norm(projection, dim=-1, keepdim=True)
