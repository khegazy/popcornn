"""A harmonic pair potential, switched off at long range, whose bond lengths come from covalent radii."""

from __future__ import annotations

import torch
from ase.data import covalent_radii

from .base_potential import BasePotential, PotentialOutput, register_potential


@register_potential("harmonic")
class HarmonicPotential(BasePotential):
    r"""A harmonic spring between every pair of atoms, smoothly switched off beyond ``r_max``.

    The energy is a sum over all atom pairs :math:`i < j`,

    .. math::

       E = \sum_{i<j} (r_{ij} - r_{0,ij})^2 \,
       s\!\left(\frac{r_\text{max} - r_{ij}}{\text{skin}}\right),

    where :math:`r_{ij}` is the distance between atoms :math:`i` and :math:`j` in Å,
    :math:`r_{0,ij}` is the sum of their covalent radii from ``ase.data``, and
    :math:`s(u) = 1 / (1 + e^{-u})` is the logistic sigmoid, which goes from 1 well
    inside ``r_max`` to 0 well outside it. The spring has no force constant,
    so the energy is the squared distance in Å², read as eV. Every pair
    within about ``r_max`` gets a spring, bonded or not, so this is a test
    surface for checking popcornn's machinery, not a model of any
    chemistry. Distances are
    plain Cartesian distances, with no periodic copies. With periodic
    images, the positions it receives are wrapped into the cell, so the
    energy jumps when an atom crosses a cell face; see
    :ref:`what the potentials do with the cell <potentials-and-the-cell>`. It is
    selected with
    ``name: harmonic`` and needs images given as ``ase.Atoms``. Forces come
    from autograd, and the energy and force of each pair are also returned as
    decomposed terms (``K = n_atoms * (n_atoms - 1) / 2``).
    """

    def __init__(self, r_max=1.5, skin=0.1, **kwargs):
        """Store the switching parameters.

        Parameters
        ----------
        r_max : float, default 1.5
            Distance in Å at which the switching factor is one half. It is
            the same for every pair, whatever their covalent radii.
        skin : float, default 0.1
            Distance scale of the switch in Å: the switching factor is about
            0.88 at ``r_max - 2 * skin`` and 0.12 at ``r_max + 2 * skin``.
        **kwargs
            ``images``, ``device`` and ``dtype``, passed to
            :class:`~popcornn.potentials.base_potential.BasePotential`.
        """
        super().__init__(**kwargs)
        self.r_max = r_max
        self.skin = skin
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
            ``energies`` ``[N, 1]``, ``forces`` ``[N, D]``,
            ``energies_decomposed`` ``[N, K]`` and ``forces_decomposed``
            ``[N, K, D]``.
        """
        if self.r0 is None:
            self._set_r0(self.atomic_numbers)
        positions_3d = positions.view(-1, self.n_atoms, 3)
        r = torch.norm(
            positions_3d[:, self.ind[0]] - positions_3d[:, self.ind[1]], dim=-1
        )
        energies_decomposed = (r - self.r0) ** 2 * torch.sigmoid(
            (self.r_max - r) / self.skin
        )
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
