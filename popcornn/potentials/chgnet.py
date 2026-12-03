"""An unfinished wrapper for the CHGNet machine-learned interatomic potential."""

from __future__ import annotations

import torch
from torch.nn.functional import one_hot
from torch_geometric.data import Data
from torch_geometric.nn import radius_graph

from .base_potential import BasePotential, PotentialOutput


class CHGNetPotential(BasePotential):
    """Placeholder for a CHGNet wrapper; constructing it raises ``NotImplementedError``.

    CHGNet is a universal machine-learned interatomic potential for crystals
    and molecules. This class is not finished and is not registered in
    [`get_potential`][popcornn.potentials.get_potential], so ``name: chgnet``
    is rejected there with ``ValueError``.

    References
    ----------
    B. Deng, P. Zhong, K. Jun, J. Riebesell, K. Han, C. J. Bartel and
    G. Ceder, 2023, "CHGNet as a pretrained universal neural network
    potential for charge-informed atomistic modelling", *Nature Machine
    Intelligence* 5, 1031-1041,
    [doi:10.1038/s42256-023-00716-3](https://doi.org/10.1038/s42256-023-00716-3).
    """

    def __init__(self, model_path, **kwargs):
        """Raise ``NotImplementedError``; CHGNet support is not finished.

        Parameters
        ----------
        model_path : str
            Path to a model checkpoint (unused).
        **kwargs
            ``images``, ``device`` and ``dtype`` (unused).

        Raises
        ------
        NotImplementedError
            Always.
        """
        raise NotImplementedError("CHGNetPotential is not implemented yet.")
        # The code below is unreachable; it is a draft adapted from the MACE
        # wrapper.
        super().__init__(**kwargs)
        self.model = self._load_model(model_path)
        self._n_eval = 0
        self.node_attrs = one_hot(self.atomic_numbers, num_classes=118)[
            :, self.model.atomic_numbers
        ].double()

    def forward(self, positions):
        """Draft evaluation that returns energies only; unreachable while the constructor raises."""
        data = self._data_formatter(positions)
        pred = self.model(data.to_dict(), compute_force=False)
        self._n_eval += 1
        energies = pred["energy"].view(*positions.shape[:-1], 1)
        # forces = pred['forces'].view(*positions.shape)
        return PotentialOutput(energies=energies)
        # forces = forces.view(*positions.shape)
        # return PotentialOutput(energies=energies, forces=forces)

    def _load_model(self, model_path):
        """Draft model loader; it would fail because no model class is imported yet."""
        # DEBUG: mace_off is not yet imported, import it and fix the line below
        model = None  # mace_off(device=self.device).models[0]
        state_dict = torch.load(model_path, map_location=self.device)
        model.load_state_dict(state_dict)
        model.eval()
        model.requires_grad_(False)
        return model

    def _data_formatter(self, pos):
        """Draft conversion of ``[N, D]`` positions into a batched graph, copied from the MACE wrapper."""
        n_atoms = self.n_atoms
        n_data = pos.numel() // (n_atoms * 3)

        positions = pos.view(n_data * n_atoms, 3)
        cell = self.cell.repeat(n_data, 1)
        node_attrs = self.node_attrs.repeat(n_data, 1)
        batch = torch.arange(n_data, device=self.device).repeat_interleave(n_atoms)
        ptr = torch.arange(0, n_data + 1, device=self.device) * n_atoms
        edge_index = radius_graph(positions, r=self.model.r_max, batch=batch)
        shifts = torch.zeros(edge_index.shape[1], 3, device=self.device)
        unit_shifts = torch.zeros(edge_index.shape[1], 3, device=self.device)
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
