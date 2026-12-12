"""Wrapper for the LEFTNet machine-learned interatomic potential."""

from __future__ import annotations

import torch
from ase.data import chemical_symbols
from torch.nn.functional import one_hot
from torch_geometric.data import Data

from .base_potential import BasePotential, PotentialOutput, register_potential

# H, C, N and O: the elements of T1x, on which LEFTNet was trained.
_SUPPORTED_ATOMIC_NUMBERS = (1, 6, 7, 8)


@register_potential("leftnet")
class LeftNetPotential(BasePotential):
    """A LEFTNet equivariant graph neural network potential for molecules of H, C, N and O, loaded from a saved model file.

    LEFTNet is an equivariant message-passing network: it passes information
    between neighboring atoms in a way that respects rotations and
    translations of the molecule. This wrapper loads a whole LEFTNet model
    saved with ``torch.save`` and calls it on a batched graph. Each atom's
    element is encoded as a one-hot vector as in LEFTNet's training on T1x,
    whose molecules contain only H, C, N and O, so the wrapper raises
    ``ValueError`` for images with any other element. No cell or periodic boundary conditions are
    passed to the model, so it raises ``ValueError`` for images that are
    periodic along any cell vector (see
    :ref:`what the potentials do with the cell <potentials-and-the-cell>`).
    It is selected with ``name: leftnet`` (or
    ``name: left``) and needs the LEFTNet code to be importable for
    unpickling, plus images given as ``ase.Atoms``. Energies and forces are
    in the units of the model's training data.

    References
    ----------
    W. Du, Y. Du, L. Wang, D. Feng, G. Wang, S. Ji, C. Gomes and Z.-M. Ma,
    2023, "A new perspective on building efficient and expressive 3D
    equivariant graph neural networks",
    `arXiv:2304.04757 <https://arxiv.org/abs/2304.04757>`__.
    """

    def __init__(self, model_path, use_autograd=True, **kwargs):
        """Load the model and encode the elements.

        Parameters
        ----------
        model_path : str
            Path to a LEFTNet model saved whole with ``torch.save`` (not a
            state dictionary). It is loaded with ``weights_only=False``,
            which runs code stored in the file, so load only files you trust.
            The model must have ``forward`` and ``forward_autograd`` methods
            that return ``(energies, forces)``.
        use_autograd : bool, default True
            If True, call the model's ``forward_autograd`` method; if False,
            call its ``forward`` method. Which of the two derives the forces
            from the energy depends on the model's own code.
        **kwargs
            ``images``, ``device`` and ``dtype``, passed to
            :class:`~popcornn.potentials.base_potential.BasePotential`.

        Raises
        ------
        ValueError
            If the images contain an element other than H, C, N and O, or are
            periodic along any cell vector.
        """
        super().__init__(**kwargs)
        unsupported = sorted(
            set(self.atomic_numbers.tolist()) - set(_SUPPORTED_ATOMIC_NUMBERS)
        )
        if unsupported:
            raise ValueError(
                "The leftnet potential supports only H, C, N and O, the elements of "
                "its T1x training data; the images also contain "
                f"{', '.join(chemical_symbols[z] for z in unsupported)}."
            )
        if self.pbc is not None and self.pbc.any():
            raise ValueError(
                "The leftnet potential passes no cell to the model, so it cannot "
                f"evaluate periodic images (pbc is {self.pbc.tolist()}). Set pbc False "
                "on every image (atoms.pbc = False) for a molecule; for a periodic "
                "system, use a potential that builds periodic neighbors, such as uma."
            )
        self.model = self._load_model(model_path)
        self.use_autograd = use_autograd
        # LEFTNet's training encoding, in this order: H, C, N, O and F. The
        # fifth column (F) was always zero in the T1x training data, and the
        # check above admits only H, C, N and O, so it is always zero here too.
        self.one_hots = one_hot(self.atomic_numbers, num_classes=118)[
            :, [1, 6, 7, 8, 9]
        ].to(self.dtype)

    def forward(self, positions):
        """Evaluate the energies and forces.

        Parameters
        ----------
        positions : torch.Tensor
            Configurations of shape ``[N, D]`` in Å, ``D = 3 * n_atoms``.

        Returns
        -------
        PotentialOutput
            ``energies`` ``[N, 1]`` and ``forces`` ``[N, D]``.
        """
        data = self._data_formatter(positions)
        if self.use_autograd:
            pred = self.model.forward_autograd(data)
        else:
            pred = self.model.forward(data)
        energies = pred[0]
        forces = pred[1]
        energies = energies.view(*positions.shape[:-1], 1)
        # return PotentialOutput(energies=energies)
        forces = forces.view(*positions.shape)
        return PotentialOutput(energies=energies, forces=forces)

    def _load_model(self, model_path):
        """Load the pickled model onto the device in ``self.dtype`` and freeze its weights."""
        model = torch.load(model_path, weights_only=False, map_location=self.device).to(
            self.dtype
        )
        model.eval()
        model.requires_grad_(False)
        return model

    def _data_formatter(self, pos):
        """Turn ``[N, D]`` positions into one batched ``torch_geometric`` graph of ``N`` molecules."""
        n_atoms = torch.tensor(self.n_atoms, device=self.device)
        n_data = pos.numel() // (n_atoms * 3)

        return Data(
            natoms=n_atoms.repeat(n_data),
            pos=pos.view(n_data * n_atoms, 3),
            one_hot=self.one_hots.repeat(n_data, 1),
            charges=self.atomic_numbers.repeat(n_data),
            batch=torch.arange(n_data, device=self.device).repeat_interleave(n_atoms),
            ae=n_atoms.repeat(n_data),
        )
