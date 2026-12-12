"""The Lennard-Jones pair potential for atomic systems."""

from __future__ import annotations

import torch
from torch_geometric.utils import to_dense_batch

from popcornn.tools import radius_graph

from .base_potential import BasePotential, PotentialOutput, register_potential


@register_potential("lennard_jones")
class LennardJones(BasePotential):
    r"""The 12-6 Lennard-Jones pair potential, with the same parameters for every atom pair.

    The energy is a sum over atom pairs :math:`i < j`,

    .. math::

       E = \sum_{i<j} 4\varepsilon\left[\left(\frac{\sigma}{r_{ij}}\right)^{12}
       - \left(\frac{\sigma}{r_{ij}}\right)^{6}\right],

    where :math:`r_{ij}` is the distance between atoms :math:`i` and :math:`j`. For periodic
    systems, the sum runs over every periodic copy within ``cutoff``,
    including the pairs of an atom with its own copies, as ASE's
    ``LennardJones`` calculator (with ``smooth=False``) sums it, for any
    cutoff and cell shape; a ``cutoff`` is then required. See
    :ref:`what the potentials do with the cell <potentials-and-the-cell>`. It is selected with ``name: lennard_jones`` and needs
    images given as ``ase.Atoms``. Forces are computed analytically, and the
    energy and force of each pair are also returned as decomposed terms.
    Used mainly for tests, for example on Lennard-Jones clusters.
    """

    def __init__(self, epsilon=1.0, sigma=1.0, cutoff=None, **kwargs):
        r"""Store the pair parameters.

        Parameters
        ----------
        epsilon : float, default 1.0
            Well depth :math:`\varepsilon`, in eV.
        sigma : float, default 1.0
            Distance :math:`\sigma` at which the pair energy is zero, in Å.
        cutoff : float or None, default None
            Pair distance in Å beyond which pairs are ignored. Each pair
            energy is then shifted so that it is zero at the cutoff, as
            ASE's ``LennardJones`` with ``smooth=False`` does. If None, every
            pair is included, which is possible only without periodic
            boundary conditions.
        **kwargs
            ``images``, ``device`` and ``dtype``, passed to
            :class:`~popcornn.potentials.base_potential.BasePotential`.

        Raises
        ------
        AssertionError
            If the images carry no atomic numbers (they were not
            ``ase.Atoms``).
        ValueError
            If the images are periodic along any cell vector and ``cutoff``
            is None: the sum over all periodic copies has no finite value
            without a cutoff.
        """
        super().__init__(**kwargs)
        assert self.n_atoms is not None, "Number of atoms must be defined."
        if cutoff is None and self.pbc is not None and self.pbc.any():
            raise ValueError(
                "lennard_jones needs a cutoff for periodic images: the sum over "
                "all periodic copies has no finite value without one. Set "
                "potential_params.cutoff, for example to 3 * sigma as ASE's "
                "LennardJones calculator does by default."
            )
        self.epsilon = epsilon
        self.sigma = sigma
        self.cutoff = cutoff

    def forward(self, positions):
        """Evaluate the energies and forces, in total and per atom pair.

        Parameters
        ----------
        positions : torch.Tensor
            Configurations of shape ``[N, D]`` in Å, ``D = 3 * n_atoms``.

        Returns
        -------
        PotentialOutput
            ``energies`` ``[N, 1]`` in eV, ``forces`` ``[N, D]`` in eV/Å,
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
        e = 4 * self.epsilon * ((self.sigma / r) ** 12 - (self.sigma / r) ** 6)
        if self.cutoff is not None:
            e -= (
                4
                * self.epsilon
                * ((self.sigma / self.cutoff) ** 12 - (self.sigma / self.cutoff) ** 6)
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
            -24
            * self.epsilon
            * (2 * (self.sigma / r) ** 12 - (self.sigma / r) ** 6)
            / r**2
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
