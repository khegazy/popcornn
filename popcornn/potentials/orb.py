"""Wrapper for the Orb machine-learned interatomic potential from Orbital Materials."""

from __future__ import annotations

import torch
from orb_models.forcefield.base import AtomGraphs
from torch.nn.functional import one_hot
from torch_geometric.nn import radius_graph

from .base_potential import BasePotential, PotentialOutput


class OrbPotential(BasePotential):
    """An Orb graph neural network potential, loaded from a saved model file.

    Orb is a graph neural network interatomic potential from Orbital
    Materials. This wrapper loads a whole Orb model saved with
    ``torch.save``, calls its ``predict`` method on a batched graph, and
    takes the energies from the model's per-structure prediction and the
    forces from its per-atom prediction. The graph joins each atom to at
    most 20 neighbors within 10 Å, so for an atom with more than 20 others
    within 10 Å (every atom of C₆₀, for example) the energy and forces are not the model's; see
    :ref:`checking the neighbor caps <checking-the-neighbor-caps>`. The cell is passed to the model, but the
    graph, built here, has no periodic copies, so the wrapper applies to
    molecules and clusters only. With periodic images the positions it
    receives are wrapped into the cell, so a molecule that straddles a cell
    face is cut in two; use it with ``pbc`` False (see
    :ref:`what the potentials do with the cell <potentials-and-the-cell>`). It is
    selected with ``name: orb`` and needs the
    ``orb-models`` package, the package that ``torch_geometric``'s
    ``radius_graph`` uses to build the graph (``pyg-lib`` for
    ``torch_geometric`` 2.8 or later, ``torch-cluster`` before), and images given as
    ``ase.Atoms``. Energies and forces are in the units of the model's
    training data. The forces are predicted directly, not computed as the
    negative gradient of the energy, but the force-based losses and the TS
    search use them as if they were (see :ref:`the orb keys <orb>`).

    References
    ----------
    M. Neumann, J. Gin, B. Rhodes, S. Bennett, Z. Li, H. Choubisa, A. Hussey
    and J. Godwin, 2024, "Orb: A Fast, Scalable Neural Network Potential",
    `arXiv:2410.22570 <https://arxiv.org/abs/2410.22570>`__.
    """

    def __init__(self, model_path, use_autograd=False, **kwargs):
        """Load the model and encode the elements.

        Parameters
        ----------
        model_path : str
            Path to an Orb model saved whole with ``torch.save`` (not a state
            dictionary). It is loaded with ``weights_only=False``, which runs
            code stored in the file, so load only files you trust.
        use_autograd : bool, default False
            If False, return the model's predicted energies and forces. If
            True, return only the energies and no forces; every popcornn loss
            that needs forces then fails with ``ValueError``, so leave it
            False.
        **kwargs
            ``images``, ``device`` and ``dtype``, passed to
            :class:`~popcornn.potentials.base_potential.BasePotential`.
        """
        super().__init__(**kwargs)
        self.model = self._load_model(model_path)
        self.use_autograd = use_autograd
        self.atomic_numbers_embedding = one_hot(
            self.atomic_numbers, num_classes=118
        ).to(self.dtype)

    def forward(self, positions):
        """Evaluate the energies and, unless ``use_autograd`` is set, the forces.

        Parameters
        ----------
        positions : torch.Tensor
            Configurations of shape ``[N, D]`` in Å, ``D = 3 * n_atoms``.

        Returns
        -------
        PotentialOutput
            ``energies`` ``[N, 1]`` and, with ``use_autograd=False``,
            ``forces`` ``[N, D]``.
        """
        data = self._data_formatter(positions)
        pred = self.model.predict(data)
        # pred = self.model(data.to_dict(), training=True)
        if self.use_autograd:
            # Forces are not computed on this branch.
            energies = pred["graph_pred"].view(*positions.shape[:-1], 1)
            return PotentialOutput(energies=energies)
        else:
            energies = pred["graph_pred"].view(*positions.shape[:-1], 1)
            forces = pred["node_pred"].view(*positions.shape)
            forces = forces.view(*positions.shape)
            return PotentialOutput(energies=energies, forces=forces)

    def _load_model(self, model_path):
        """Load the pickled model onto the device in ``self.dtype`` and freeze its weights."""
        model = torch.load(model_path, weights_only=False, map_location=self.device)
        model.to(self.device).to(self.dtype)
        model.eval()
        model.requires_grad_(False)
        return model

    def _data_formatter(self, pos):
        """Turn ``[N, D]`` positions into Orb's ``AtomGraphs`` input for ``N`` structures.

        Edges join atoms within 10 Å, at most 20 per atom, without periodic
        images.
        """
        n_atoms = torch.tensor(self.n_atoms, device=self.device)
        n_data = pos.numel() // (n_atoms * 3)

        batch = torch.arange(n_data, device=self.device).repeat_interleave(n_atoms)
        positions = pos.view(n_data * n_atoms, 3)
        recievers, senders = radius_graph(
            positions, batch=batch, r=10.0, max_num_neighbors=20
        )
        n_node = n_atoms.repeat(n_data)
        # n_edge holds the edge count of the whole batch as a single entry,
        # while n_node has one entry per structure.
        n_edge = torch.tensor([len(recievers)], device=self.device)
        atomic_numbers = self.atomic_numbers.repeat(n_data)
        atomic_numbers_embedding = self.atomic_numbers_embedding.repeat(n_data, 1)
        node_features = {
            "atomic_numbers": atomic_numbers,
            "atomic_numbers_embedding": atomic_numbers_embedding,
            "positions": positions,
        }
        vectors = positions[recievers] - positions[senders]
        r = torch.norm(vectors, dim=-1)
        edge_features = {
            "vectors": vectors,
            "r": r,
        }
        cell = self.cell.repeat(n_data, 1, 1)
        system_features = {
            "cell": cell,
        }

        return AtomGraphs(
            senders,
            recievers,
            n_node,
            n_edge,
            node_features,
            edge_features,
            system_features,
        )
