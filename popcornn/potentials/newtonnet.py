"""Wrapper for the NewtonNet machine-learned interatomic potential."""

from __future__ import annotations

import torch
from newtonnet.data.neighbors import RadiusGraph
from newtonnet.utils.ase_interface import MLAseCalculator
from torch_geometric.data import Data

from .base_potential import BasePotential, PotentialOutput


class NewtonNetPotential(BasePotential):
    """A NewtonNet message-passing potential for molecules, loaded from a NewtonNet checkpoint.

    NewtonNet is a Newtonian message-passing network (message passing: a
    network that updates each atom's description from those of its
    neighbors). This wrapper loads the model with NewtonNet's ASE
    calculator, then calls the network directly on batched positions,
    building the neighbor graph with the model's own cutoff. The forces are
    the model's ``gradient_force`` output. The cell passed to the model is
    zero, so periodic boundary conditions are not used; the wrapper applies
    to molecules. With periodic images the positions it
    receives are wrapped into the cell, so a molecule that straddles a cell
    face is cut in two; use it with ``pbc`` False (see
    [what the potentials do with the cell][potentials-and-the-cell]).
    It is selected with ``name: newtonnet`` and needs the
    ``newtonnet`` package and images given as ``ase.Atoms``. Energies and
    forces are in the units of the model's training data.

    References
    ----------
    M. Haghighatlari, J. Li, X. Guan, O. Zhang, A. Das, C. J. Stein,
    F. Heidar-Zadeh, M. Liu, M. Head-Gordon, L. Bertels, H. Hao, I. Leven and
    T. Head-Gordon, 2022, "NewtonNet: a Newtonian message passing network for
    deep learning of interatomic potentials and forces", *Digital Discovery*
    1, 333-343, [doi:10.1039/D2DD00008C](https://doi.org/10.1039/D2DD00008C).
    """

    def __init__(self, model_path, **kwargs):
        """Load the model and its neighbor-graph builder.

        Parameters
        ----------
        model_path : str
            Path to a NewtonNet checkpoint, as accepted by NewtonNet's
            ``MLAseCalculator``.
        **kwargs
            ``images``, ``device`` and ``dtype``, passed to
            [`BasePotential`][popcornn.potentials.base_potential.BasePotential].
        """
        super().__init__(**kwargs)
        self.model = self._load_model(model_path)
        # Neighbor-graph builder with the cutoff radius the model was built
        # with.
        self.transform = RadiusGraph(self.model.embedding_layer.norm.r)
        self._n_eval = 0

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
        pred = self.model(data.z, data.disp, data.edge_index, data.batch)
        self._n_eval += 1
        energies = pred.energy.unsqueeze(-1)
        forces = pred.gradient_force
        # energies_decomposed = energies_decomposed.view(-1, self.n_atoms)
        # return PotentialOutput(energies_decomposed=energies_decomposed)
        forces = forces.view(*positions.shape)
        return PotentialOutput(energies=energies, forces=forces)

    def _load_model(self, model_path):
        """Load the first model of a NewtonNet ASE calculator and prepare it for popcornn.

        The model is put in evaluation mode, converted to ``self.dtype`` and
        frozen, and its force output layer is set to keep a differentiable
        graph (``create_graph = True``), so that a loss can be differentiated
        through the forces.
        """
        calc = MLAseCalculator(
            model_path, properties=["energy", "forces"], device=self.device
        )
        model = calc.models[0]
        # model.aggregators[0] = NullAggregator()
        model.eval()
        model.output_layers[1].create_graph = True
        model.to(self.dtype)
        model.requires_grad_(False)
        model.embedding_layer.requires_dr = False
        return model

    def _data_formatter(self, pos):
        """Turn ``[N, D]`` positions into a batched graph with NewtonNet's neighbor list.

        The cell of every structure is zero, so no periodic images are used.
        """
        n_atoms = self.n_atoms
        n_data = pos.numel() // (n_atoms * 3)
        z = self.atomic_numbers.repeat(n_data)
        pos = pos.view(n_data * n_atoms, 3)
        cell = torch.zeros((n_data, 3, 3), device=self.device)
        batch = torch.arange(n_data, device=self.device).repeat_interleave(n_atoms)
        data = Data(pos=pos, z=z, cell=cell, batch=batch)

        return self.transform(data)
