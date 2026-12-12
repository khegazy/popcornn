"""Wrapper for the NewtonNet machine-learned interatomic potential."""

from __future__ import annotations

import contextlib

import torch
from newtonnet.data.neighbors import RadiusGraph
from newtonnet.utils.ase_interface import MLAseCalculator
from torch_geometric.data import Batch, Data

from .base_potential import (
    BasePotential,
    PotentialOutput,
    _frozen_weights,
    register_potential,
)


@register_potential("newtonnet")
class NewtonNetPotential(BasePotential):
    """A NewtonNet message-passing potential for molecules, loaded from a NewtonNet checkpoint.

    NewtonNet is a Newtonian message-passing network (message passing: a
    network that updates each atom's description from those of its
    neighbors). This wrapper loads the model with NewtonNet's ASE
    calculator, then calls the network directly on batched positions,
    building the neighbor graph with the model's own cutoff. The forces are
    the model's ``gradient_force`` output. Loaded by name, the model gets a
    zero cell, so periodic boundary conditions are not used; it applies to
    molecules and raises ``ValueError`` for images that are periodic along
    any cell vector. For a periodic system, pass your ``MLAseCalculator`` as
    ``calculator`` instead (see
    :ref:`what the potentials do with the cell <potentials-and-the-cell>`).
    It is selected with ``name: newtonnet`` and needs the
    ``newtonnet`` package and images given as ``ase.Atoms``. Energies and
    forces are in the units of the model's training data.

    References
    ----------
    M. Haghighatlari, J. Li, X. Guan, O. Zhang, A. Das, C. J. Stein,
    F. Heidar-Zadeh, M. Liu, M. Head-Gordon, L. Bertels, H. Hao, I. Leven and
    T. Head-Gordon, 2022, "NewtonNet: a Newtonian message passing network for
    deep learning of interatomic potentials and forces", *Digital Discovery*
    1, 333-343, `doi:10.1039/D2DD00008C <https://doi.org/10.1039/D2DD00008C>`__.
    """

    def __init__(self, model_path=None, calculator=None, **kwargs):
        """Load the model and its neighbor-graph builder, or take those of a calculator.

        Parameters
        ----------
        model_path : str, optional
            Path to a NewtonNet checkpoint, as accepted by NewtonNet's ``MLAseCalculator``. Required without ``calculator``.
        calculator : newtonnet.utils.ase_interface.MLAseCalculator, optional
            Your own calculator, in place of ``model_path``. Its models (the average of a committee, as the calculator takes it), precision, device and neighbor-graph builder are used, and the cell of the images is passed as the calculator passes it (periodic copies by the minimum-image convention when the cell is not zero). The models are not changed: the settings that keep the forces differentiable are switched on for each call and back off after it. Passed by :func:`~popcornn.potentials.get_potential` for ``potential_params: {calculator: calc}``.
        **kwargs
            ``images``, ``device`` and ``dtype``, passed to
            :class:`~popcornn.potentials.base_potential.BasePotential`.

        Raises
        ------
        ValueError
            If both or neither of ``model_path`` and ``calculator`` are given, or
            if ``model_path`` is given with images that are periodic along any
            cell vector.
        """
        super().__init__(**kwargs)
        if (model_path is None) == (calculator is None):
            raise ValueError(
                "The newtonnet potential needs either model_path or a NewtonNet "
                "MLAseCalculator as 'calculator', not both or neither."
            )
        if calculator is None:
            if self.pbc is not None and self.pbc.any():
                raise ValueError(
                    "The newtonnet potential loaded from model_path passes a zero cell "
                    "to the model, so it cannot evaluate periodic images (pbc is "
                    f"{self.pbc.tolist()}). For a molecule, set pbc False on every "
                    "image (atoms.pbc = False); for a periodic system, pass a NewtonNet "
                    "MLAseCalculator as 'calculator' instead of model_path (Python only; "
                    "see 'Your own ASE calculator' in the user guide), which passes "
                    "the cell of the images to the model."
                )
            self.model = self._load_model(model_path)
            # Neighbor-graph builder with the cutoff radius the model was built
            # with.
            self.transform = RadiusGraph(self.model.embedding_layer.norm.r)
            self._model_dtype, self._model_device = self.dtype, self.device
            # A zero cell: no periodic images.
            self._model_cell = torch.zeros((3, 3), device=self.device, dtype=self.dtype)
        else:
            # Stored outside nn.Module's registry, so that the calculator's weights
            # never join the path's parameters or its state_dict: the
            # calculator's models are not popcornn's and keep their weights
            # trainable.
            object.__setattr__(self, "calculator", calculator)
            self.transform = calculator.radius_graph
            self._model_dtype = calculator.dtype
            self._model_device = calculator.device[0]
            self._model_cell = self.cell.to(
                device=self._model_device, dtype=self._model_dtype
            )

    def _models(self):
        """Return the models to average: popcornn's own, or the calculator's committee."""
        return [self.model] if self.calculator is None else self.calculator.models

    @staticmethod
    @contextlib.contextmanager
    def _differentiable_forces(model):
        """Inside the block, make ``model`` return forces that can be differentiated, without gradients for its weights.

        The derivative layers keep their graph (``create_graph``), the embedding does not mark the displacements as leaves (``requires_dr``), and the weights do not require gradients, so that a backward pass never reaches them. Everything is put back on exit.
        """
        layers = [
            layer for layer in model.output_layers if hasattr(layer, "create_graph")
        ]
        saved = (
            model.embedding_layer.requires_dr,
            [layer.create_graph for layer in layers],
        )
        model.embedding_layer.requires_dr = False
        for layer in layers:
            layer.create_graph = True
        try:
            with _frozen_weights(model):
                yield
        finally:
            model.embedding_layer.requires_dr = saved[0]
            for layer, create_graph in zip(layers, saved[1], strict=True):
                layer.create_graph = create_graph

    def forward(self, positions):
        """Evaluate the energies and forces.

        Parameters
        ----------
        positions : torch.Tensor
            Configurations of shape ``[N, D]`` in Å, ``D = 3 * n_atoms``.

        Returns
        -------
        PotentialOutput
            ``energies`` ``[N, 1]`` and ``forces`` ``[N, D]``, in the dtype and on the device of ``positions``.
        """
        shape = positions.shape
        x = positions.reshape(-1, shape[-1]).to(
            device=self._model_device, dtype=self._model_dtype
        )
        data = self._data_formatter(x)
        models = self._models()
        energies = forces = 0.0
        for model in models:
            with self._differentiable_forces(model):
                pred = model(data.z, data.disp, data.edge_index, data.batch)
            energies = energies + pred.energy
            forces = forces + pred.gradient_force
        return PotentialOutput(
            energies=(energies / len(models)).reshape(*shape[:-1], 1).to(positions),
            forces=(forces / len(models)).reshape(shape).to(positions),
        )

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

        Every structure gets the model cell: zero for a model loaded by name, so that no periodic images are used, or the images' cell for a calculator's models, as the calculator passes it. The neighbor list is built for each structure and then batched: NewtonNet's builder considers every pair of the atoms it is given, so building it for the whole batch at once would cost the square of the batch's atom count.
        """
        z = self.atomic_numbers.to(pos.device)
        data_list = [
            self.transform(Data(pos=x.view(-1, 3), z=z, cell=self._model_cell))
            for x in pos
        ]
        return Batch.from_data_list(data_list)
