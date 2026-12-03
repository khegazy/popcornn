"""Wrapper for MACE machine-learned interatomic potentials."""

from __future__ import annotations

import torch
from torch.nn.functional import one_hot
from torch_geometric.data import Data
from torch_geometric.nn import radius_graph

from .base_potential import BasePotential, PotentialOutput


class MacePotential(BasePotential):
    """A MACE equivariant message-passing potential, loaded from a saved model file.

    MACE builds each atom's energy from many-body descriptions of its
    neighborhood (higher-order equivariant message passing). This wrapper
    loads a whole MACE model saved with ``torch.save``, builds the neighbor
    graph within the model's cutoff ``r_max`` for every configuration, and
    computes the forces by autograd through the energy. The graph keeps at
    most 32 neighbors per atom (the default ``max_num_neighbors`` of
    ``torch_geometric``'s ``radius_graph``), so for an atom with more than
    32 others within ``r_max`` the energy and forces are not the model's;
    see [checking the neighbor caps][checking-the-neighbor-caps]. The cell is passed
    to the model, but the neighbor graph, built here, has no periodic
    copies, so the wrapper applies to molecules and clusters only, even with
    a MACE-MP model trained on periodic materials. With periodic images the positions it
    receives are wrapped into the cell, so a molecule that straddles a cell
    face is cut in two; use it with ``pbc`` False (see
    [what the potentials do with the cell][potentials-and-the-cell]). It is
    selected with ``name: mace`` and needs the ``mace-torch`` package (to
    unpickle the model), the ``torch-cluster`` package (which
    ``torch_geometric`` uses to build the graph), and images given as
    ``ase.Atoms``. The ``.model`` files that MACE distributes, such as the
    MACE-OFF and MACE-MP foundation models, are saved this way. The model
    runs in the run's ``dtype`` (float32 by default), and no total charge
    or spin is passed to it. Energies and forces are in the units of the
    model's training data. See [the mace keys][mace].

    References
    ----------
    I. Batatia, D. P. Kovács, G. N. C. Simm, C. Ortner and G. Csányi, 2022,
    "MACE: Higher Order Equivariant Message Passing Neural Networks for Fast
    and Accurate Force Fields", NeurIPS 2022,
    [arXiv:2206.07697](https://arxiv.org/abs/2206.07697).
    """

    def __init__(self, model_path, **kwargs):
        """Load the model and encode the elements.

        Parameters
        ----------
        model_path : str
            Path to a MACE model saved whole with ``torch.save`` (not a state
            dictionary). It is loaded with ``weights_only=False``, which runs
            code stored in the file, so load only files you trust. The model
            is converted to ``dtype``.
        **kwargs
            ``images``, ``device`` and ``dtype``, passed to
            [`BasePotential`][popcornn.potentials.base_potential.BasePotential].
        """
        super().__init__(**kwargs)
        self.model = self._load_model(model_path)
        self._n_eval = 0
        # One-hot element encoding over the elements the model was trained on,
        # in the model's order.
        self.node_attrs = one_hot(self.atomic_numbers, num_classes=118)[
            :, self.model.atomic_numbers
        ].to(self.dtype)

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
            ``energies`` ``[N, 1]`` and ``forces`` ``[N, D]``.
        """
        data = self._data_formatter(positions)
        pred = self.model(data.to_dict(), compute_force=False)
        # pred = self.model(data.to_dict(), training=True)
        self._n_eval += 1
        energies = pred["energy"].view(*positions.shape[:-1], 1)
        # forces = pred['forces'].view(*positions.shape)
        forces = self.calculate_conservative_forces(energies, positions)
        # return PotentialOutput(energies=energies)
        forces = forces.view(*positions.shape)
        return PotentialOutput(energies=energies, forces=forces)

    def _load_model(self, model_path):
        """Load the pickled model onto the device in ``self.dtype`` and freeze its weights."""
        # model = mace_off(device=self.device).models[0]
        # state_dict = torch.load(model_path, map_location=self.device)
        # model.load_state_dict(state_dict)
        model = torch.load(model_path, weights_only=False, map_location=self.device)
        # .to(device) is needed even after map_location: e3nn's TorchScript submodules
        # (Wigner-3j buffers) are rebuilt on CPU during unpickling.
        model = model.to(self.device).to(self.dtype)
        model.eval()
        model.requires_grad_(False)
        return model

    def _data_formatter(self, pos):
        """Turn ``[N, D]`` positions into one batched graph of ``N`` structures in MACE's input format.

        Edges join atoms closer than the model's ``r_max``, at most 32 per
        atom (``radius_graph``'s default ``max_num_neighbors``); the periodic
        shifts are all zero, so periodic images are not considered.
        """
        n_atoms = self.n_atoms
        n_data = pos.numel() // (n_atoms * 3)

        positions = pos.view(n_data * n_atoms, 3)
        cell = self.cell.repeat(n_data, 1)
        node_attrs = self.node_attrs.repeat(n_data, 1)
        batch = torch.arange(n_data, device=self.device).repeat_interleave(n_atoms)
        ptr = torch.arange(0, n_data + 1, device=self.device) * n_atoms
        edge_index = radius_graph(positions, r=self.model.r_max, batch=batch)
        shifts = torch.zeros(
            edge_index.shape[1], 3, device=self.device, dtype=self.dtype
        )
        unit_shifts = torch.zeros(
            edge_index.shape[1], 3, device=self.device, dtype=self.dtype
        )
        return Data(
            positions=positions,
            cell=cell,
            node_attrs=node_attrs,
            edge_index=edge_index,
            shifts=shifts,
            unit_shifts=unit_shifts,
            batch=batch,
            ptr=ptr,
        )
