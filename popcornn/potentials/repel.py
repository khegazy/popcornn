"""The soft-repulsive pair potential used for geodesic interpolation."""

from __future__ import annotations

import logging
import math

import torch
from ase.data import covalent_radii
from torch_geometric.utils import to_dense_batch

from popcornn.tools import radius_graph

from .base_potential import BasePotential, PotentialOutput, register_potential

logger = logging.getLogger(__name__)


@register_potential("repel")
class RepelPotential(BasePotential):
    r"""Soft pairwise repulsion for geodesic interpolation, a clash-free first guess of the path.

    Each atom pair :math:`i < j` contributes the term

    .. math::

       E_{ij} = \exp\!\left(-\alpha\,\frac{r_{ij} - r_{0,ij}}{r_{0,ij}}\right)
       + \beta\,\frac{r_{0,ij}}{r_{ij}},

    where :math:`r_{ij}` is the distance between atoms :math:`i` and :math:`j` in Å and
    :math:`r_{0,ij}` is the sum of their covalent radii from ``ase.data``. In
    periodic cells the sum runs over every periodic copy within ``cutoff``,
    as in :class:`~popcornn.potentials.lennard_jones.LennardJones`, and the
    cutoff has a default (see ``cutoff`` below). These terms are the scaled
    interatomic coordinates of geodesic interpolation (Zhu et al., 2019).
    Their sum, returned as the energy, is unitless.

    The potential is meant for a first optimization stage with the
    ``geodesic`` integrand, which measures the path's length in these
    coordinates through the per-pair forces. Shortening that length moves
    atoms apart where they would clash, so the path no longer passes through
    geometries an MLIP cannot handle; the MLIP stage then starts from this
    path. See :ref:`why a separate repel pre-step <why-a-separate-repel-pre-step>`.
    It is selected with ``name: repel`` and needs images given as
    ``ase.Atoms``. Forces are computed analytically, and each pair's term
    and force are also returned as decomposed terms.

    References
    ----------
    X. Zhu, K. C. Thompson and T. J. Martínez, 2019, "Geodesic interpolation
    for reaction pathways", *J. Chem. Phys.* 150, 164103,
    `doi:10.1063/1.5090303 <https://doi.org/10.1063/1.5090303>`__.

    Hegazy et al., 2026, "Neural Network Path Optimization for Finding
    Transition States on a Machine Learned Potential",
    `arXiv:2611.22272 <https://arxiv.org/abs/2611.22272>`__, Eq. 6 (this pair
    term, with :math:`\alpha = 1.7` and :math:`\beta = 0.01`) and Eq. 7 (the geodesic
    loss).
    """

    def __init__(
        self,
        alpha=1.7,
        beta=0.01,
        cutoff=None,
        **kwargs,
    ):
        r"""Store the pair parameters and each atom's covalent radius.

        Parameters
        ----------
        alpha : float, default 1.7
            Decay rate :math:`\alpha` of the exponential term (unitless, since the
            distance is divided by :math:`r_0`).
        beta : float, default 0.01
            Weight :math:`\beta` of the inverse-distance term, which makes the
            repulsion grow without bound as two atoms approach; the
            exponential term alone stays finite, reaching :math:`e^{\alpha}` at
            :math:`r = 0`.
        cutoff : float or None, default None
            Pair distance in Å beyond which pairs are ignored. Each pair term
            is then shifted so that it is zero at the cutoff. If None,
            every pair is included when the images are not periodic. When
            they are periodic along any cell vector, a sum over every
            periodic copy has no finite value (the term
            :math:`\beta\, r_0 / r` decays too slowly), so None then means
            :math:`(1 + \ln(100) / \alpha)\, \max_{ij} r_{0,ij}`: the
            distance at which, for the pair of elements with the largest
            :math:`r_0` in the system, the exponential term has fallen to 1%
            of its value at :math:`r = r_0`. Every other pair's exponential
            term is smaller still there. With the default :math:`\alpha` and
            :math:`\beta` this is :math:`3.7 \max r_0`, where the
            inverse-distance term, :math:`\beta / 3.7`, is below 0.3% of the
            exponential's value at :math:`r_0`: 5.6 Å for a system of H, C,
            N and O, and 10.1 Å for one with Pt. The value used is
            stored in ``cutoff`` and logged.
        **kwargs
            ``images``, ``device`` and ``dtype``, passed to
            :class:`~popcornn.potentials.base_potential.BasePotential`.
        """
        super().__init__(**kwargs)
        self.alpha = alpha
        self.beta = beta
        self.radii = torch.tensor(
            [covalent_radii[n] for n in self.atomic_numbers],
            device=self.device,
            dtype=self.dtype,
        )
        if cutoff is None and self.pbc is not None and self.pbc.any():
            # The exponential term falls to 1% of its value at r = r0 at
            # r = (1 + ln(100) / alpha) * r0; take the largest r0 in the system.
            cutoff = (1 + math.log(100) / alpha) * 2 * self.radii.max().item()
            logger.info(
                "repel: periodic images and no cutoff given; using cutoff "
                f"{cutoff:.2f} Å, where the exponential term of every pair has "
                "fallen to at most 1% of its value at the sum of the covalent radii."
            )
        self.cutoff = cutoff

    def forward(self, positions):
        """Evaluate the pair terms and their forces, in total and per pair.

        Parameters
        ----------
        positions : torch.Tensor
            Configurations of shape ``[N, D]`` in Å, ``D = 3 * n_atoms``.

        Returns
        -------
        PotentialOutput
            ``energies`` ``[N, 1]``, ``forces`` ``[N, D]`` (per Å),
            ``energies_decomposed`` ``[N, K]`` and ``forces_decomposed``
            ``[N, K, D]``, with one term per pair inside the cutoff (for a
            periodic system, one per periodic copy of a pair). When the
            number of such pairs differs between configurations, ``K`` is the
            largest number and the missing terms are zero.
        """
        positions_3d = positions.view(-1, self.n_atoms, 3)
        n_data, n_atoms, _ = positions_3d.shape
        graph_dict = radius_graph(
            positions=positions_3d,
            cell=self.cell,
            pbc=self.pbc,
            cutoff=self.cutoff,
            max_neighbors=-1,
        )
        r = graph_dict["edge_distance"]
        v = graph_dict["edge_distance_vec"]
        r0 = self.radii[graph_dict["edge_index"] % n_atoms].sum(
            dim=0
        )  # sum of covalent radii for each edge
        e = torch.exp(-self.alpha * (r - r0) / r0) + self.beta * r0 / r
        if self.cutoff is not None:
            e -= (
                torch.exp(-self.alpha * (self.cutoff - r0) / r0)
                + self.beta * r0 / self.cutoff
            )
        # Atom indices in edge_index run over all configurations at once
        # (configuration n owns indices n * n_atoms to (n + 1) * n_atoms - 1),
        # so integer division by n_atoms gives each pair's configuration.
        # batch_size keeps a row for every configuration, also when the last
        # ones (or all) have no pair inside the cutoff.
        energies_decomposed, _ = to_dense_batch(
            e, batch=graph_dict["edge_index"][1] // n_atoms, batch_size=n_data
        )
        energies = torch.sum(energies_decomposed, dim=-1, keepdim=True)

        # f is the force on atom j of the pair; v = x_i - x_j, and atom i
        # receives -f. The two are added rather than assigned, so that a pair
        # of an atom with its own periodic copy (i == j) gets -f + f = 0:
        # moving the atom moves its copy too.
        f = (
            -torch.exp(-self.alpha * (r - r0) / r0) * self.alpha / r0 / r
            - self.beta * r0 / r**3
        ).unsqueeze(-1) * v
        pair = torch.arange(len(f), device=self.device)
        forces_decomposed = torch.zeros(
            len(f), n_atoms, 3, device=self.device, dtype=self.dtype
        )
        forces_decomposed = forces_decomposed.index_put(
            (pair, graph_dict["edge_index"][0] % n_atoms), -f, accumulate=True
        )
        forces_decomposed = forces_decomposed.index_put(
            (pair, graph_dict["edge_index"][1] % n_atoms), f, accumulate=True
        )
        forces_decomposed, _ = to_dense_batch(
            forces_decomposed,
            batch=graph_dict["edge_index"][1] // n_atoms,
            batch_size=n_data,
        )
        forces_decomposed = forces_decomposed.view(
            *forces_decomposed.shape[:-2], 3 * n_atoms
        )
        forces = torch.sum(forces_decomposed, dim=-2, keepdim=False)

        return PotentialOutput(
            energies=energies,
            energies_decomposed=energies_decomposed,
            forces=forces,
            forces_decomposed=forces_decomposed,
        )
