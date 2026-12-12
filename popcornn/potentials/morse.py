"""A Morse pair potential whose bond lengths come from covalent radii."""

from __future__ import annotations

import torch
from ase.data import covalent_radii

from .base_potential import BasePotential, PotentialOutput, register_potential


@register_potential("morse")
class MorsePotential(BasePotential):
    r"""A Morse potential between every pair of atoms, with unit well depth.

    The energy is a sum over all atom pairs :math:`i < j`,

    .. math::

       E = \sum_{i<j} \Big[\big(1 - e^{-\alpha (r_{ij} - r_{0,ij})}\big)^2 - 1\Big],

    where :math:`r_{ij}` is the distance between atoms :math:`i` and :math:`j` in Å and
    :math:`r_{0,ij}` is the sum of their covalent radii from ``ase.data``. Each pair
    has its minimum, :math:`-1` eV, at :math:`r_{0,ij}`, whether or not the two atoms
    are bonded, so all atoms attract each other toward bonding distance: it
    is a test surface for checking popcornn's machinery, not a model of any
    chemistry. Distances are plain Cartesian
    distances, with no periodic copies. With periodic images, the positions
    it receives are wrapped into the cell, so the energy jumps when an atom
    crosses a cell face; see
    :ref:`what the potentials do with the cell <potentials-and-the-cell>`. It is
    selected with ``name: morse`` and
    needs images given as ``ase.Atoms``. Forces come from autograd, and the
    energy and force of each pair are also returned as decomposed terms
    (``K = n_atoms * (n_atoms - 1) / 2``).

    References
    ----------
    The functional form is that of P. M. Morse, 1929, "Diatomic molecules
    according to the wave mechanics. II. Vibrational levels", *Physical
    Review* 34, 57-64,
    `doi:10.1103/PhysRev.34.57 <https://doi.org/10.1103/PhysRev.34.57>`__.
    """

    def __init__(self, alpha=2.0, **kwargs):
        r"""Store the range parameter.

        Parameters
        ----------
        alpha : float, default 2.0
            Range parameter :math:`\alpha`, in 1/Å. Larger values make each well
            narrower.
        **kwargs
            ``images``, ``device`` and ``dtype``, passed to
            :class:`~popcornn.potentials.base_potential.BasePotential`.
        """
        super().__init__(**kwargs)
        self.alpha = alpha
        # Filled on the first forward call by _set_r0.
        self.r0 = None

    def forward(self, positions):
        """Evaluate the energies and forces, in total and per atom pair.

        Parameters
        ----------
        positions : torch.Tensor
            Configurations of shape ``[N, D]`` in Å, ``D = 3 * n_atoms``,
            that require gradients.

        Returns
        -------
        PotentialOutput
            ``energies`` ``[N, 1]`` in eV, ``forces`` ``[N, D]`` in eV/Å,
            ``energies_decomposed`` ``[N, K]`` and ``forces_decomposed``
            ``[N, K, D]``.
        """
        if self.r0 is None:
            self._set_r0(self.atomic_numbers)
        positions_3d = positions.view(-1, self.n_atoms, 3)
        r = torch.norm(
            positions_3d[:, self.ind[0]] - positions_3d[:, self.ind[1]], dim=-1
        )
        energies_decomposed = (1 - torch.exp(-self.alpha * (r - self.r0))) ** 2 - 1
        energies = torch.sum(energies_decomposed, dim=-1, keepdim=True)

        forces = self.calculate_conservative_forces(energies, positions)
        forces_decomposed = self.calculate_conservative_forces_decomposed(
            energies_decomposed, positions
        )
        return PotentialOutput(
            energies=energies,
            energies_decomposed=energies_decomposed,
            forces=forces,
            forces_decomposed=forces_decomposed,
        )

    def _set_r0(self, atomic_numbers):
        """Compute the pair list and each pair's equilibrium distance.

        Sets ``self.ind``, the ``[2, K]`` indices of the atom pairs ``i < j``,
        and ``self.r0``, their summed covalent radii in Å with shape
        ``[1, K]``.

        Parameters
        ----------
        atomic_numbers : torch.Tensor
            Atomic numbers of shape ``[n_atoms]``.
        """
        radii = torch.tensor(
            [covalent_radii[n] for n in atomic_numbers],
            device=self.device,
            dtype=self.dtype,
        )
        r0 = radii.view(-1, 1) + radii.view(1, -1)
        self.ind = torch.triu_indices(
            r0.shape[0], r0.shape[1], offset=1, device=self.device
        )
        self.r0 = r0[None, self.ind[0], self.ind[1]]
