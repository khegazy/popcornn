"""Wrapper for ANI machine-learned interatomic potentials run through TorchANI."""

from __future__ import annotations

import torch
from torchani.units import HARTREE_TO_EV

from .base_potential import BasePotential, PotentialOutput, register_potential


@register_potential("ani")
class AniPotential(BasePotential):
    """An ANI neural-network potential for small organic molecules, loaded from a saved model file.

    ANI predicts the energy of a molecule as a sum of atomic contributions,
    each computed by a neural network from the atom's local environment.
    This wrapper loads a whole TorchANI model saved with ``torch.save``,
    converts its energies from Hartree to eV, and computes the forces by
    autograd. It is selected with ``name: ani`` and needs the ``torchani``
    package and images given as ``ase.Atoms``. The model is called on the
    atomic numbers and positions in Å; periodic boundary conditions are not
    passed to it, so it applies to molecules, and it raises ``ValueError``
    for images that are periodic along any cell vector (see
    :ref:`what the potentials do with the cell <potentials-and-the-cell>`).

    References
    ----------
    J. S. Smith, O. Isayev and A. E. Roitberg, 2017, "ANI-1: an extensible
    neural network potential with DFT accuracy at force field computational
    cost", *Chemical Science* 8, 3192-3203,
    `doi:10.1039/C6SC05720A <https://doi.org/10.1039/C6SC05720A>`__.

    X. Gao, F. Ramezanghorbani, O. Isayev, J. S. Smith and A. E. Roitberg,
    2020, "TorchANI: A free and open source PyTorch-based deep learning
    implementation of the ANI neural network potentials", *Journal of
    Chemical Information and Modeling* 60, 3408-3415,
    `doi:10.1021/acs.jcim.0c00451 <https://doi.org/10.1021/acs.jcim.0c00451>`__.
    """

    def __init__(self, model_path, **kwargs):
        """Load the model.

        Parameters
        ----------
        model_path : str
            Path to a TorchANI model saved whole with ``torch.save`` (not a
            state dictionary). It is loaded with ``weights_only=False``, which
            runs code stored in the file, so load only files you trust. The
            model must accept ``(atomic_numbers, positions)``.
        **kwargs
            ``images``, ``device`` and ``dtype``, passed to
            :class:`~popcornn.potentials.base_potential.BasePotential`.

        Raises
        ------
        ValueError
            If the images are periodic along any cell vector.
        """
        super().__init__(**kwargs)
        if self.pbc is not None and self.pbc.any():
            raise ValueError(
                "The ani potential passes no cell to the model, so it cannot evaluate "
                f"periodic images (pbc is {self.pbc.tolist()}). Set pbc False on every "
                "image (atoms.pbc = False) for a molecule; for a periodic system, use "
                "a potential that builds periodic neighbors, such as uma."
            )
        self.model = self._load_model(model_path)

    def forward(self, positions):
        """Evaluate the energies and forces.

        Parameters
        ----------
        positions : torch.Tensor
            Configurations of shape ``[N, D]`` in Å, ``D = 3 * n_atoms``,
            that require gradients.

        Returns
        -------
        PotentialOutput
            ``energies`` ``[N, 1]`` in eV and ``forces`` ``[N, D]`` in eV/Å.
        """
        data = self._data_formatter(positions)
        pred = self.model(data)
        energies = pred.energies.view(*positions.shape[:-1], 1) * HARTREE_TO_EV
        forces = self.calculate_conservative_forces(energies, positions)
        return PotentialOutput(energies=energies, forces=forces)

    def _load_model(self, model_path):
        """Load the pickled model onto the device and freeze its weights."""
        # calc = ANICalculator(model_path)
        # model = calc.model
        model = torch.load(model_path, weights_only=False, map_location=self.device)
        model.eval()
        model.requires_grad_(False)
        return model

    def _data_formatter(self, pos):
        """Turn ``[N, D]`` positions into TorchANI's ``(species, coordinates)`` input.

        Returns the atomic numbers repeated to ``[N, n_atoms]`` and the
        positions reshaped to ``[N, n_atoms, 3]``.
        """
        n_atoms = self.n_atoms
        n_data = pos.numel() // (n_atoms * 3)
        z = self.atomic_numbers.repeat(n_data, 1)
        pos = pos.view(n_data, n_atoms, 3)
        return (z, pos)
