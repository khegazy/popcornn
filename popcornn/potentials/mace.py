"""Wrapper for MACE machine-learned interatomic potentials."""

from __future__ import annotations

import torch
from torch.nn.functional import one_hot
from torch_geometric.data import Data
from torch_geometric.nn import radius_graph

from .base_potential import (
    BasePotential,
    PotentialOutput,
    _calculator_template,
    _frozen_weights,
    register_potential,
)


@register_potential("mace")
class MacePotential(BasePotential):
    """A MACE equivariant message-passing potential, loaded from a saved model file.

    MACE builds each atom's energy from many-body descriptions of its
    neighborhood (higher-order equivariant message passing). This wrapper
    loads a whole MACE model saved with ``torch.save``, builds the neighbor
    graph within the model's cutoff ``r_max`` for every configuration, and
    computes the forces by autograd through the energy. The graph joins
    every pair of atoms closer than ``r_max``, with no cap on the number of
    neighbors, as MACE's own calculator builds it. The neighbor
    graph, built here, has no periodic copies, so a model loaded by name
    applies to molecules and clusters only, even a MACE-MP model trained on
    periodic materials: it raises ``ValueError`` for images that are
    periodic along any cell vector. For a periodic system, pass your
    ``MACECalculator`` as ``calculator`` instead (see
    :ref:`what the potentials do with the cell <potentials-and-the-cell>`). It is
    selected with ``name: mace`` and needs the ``mace-torch`` package (to
    unpickle the model), the package that ``torch_geometric``'s
    ``radius_graph`` uses to build the graph (``pyg-lib`` for
    ``torch_geometric`` 2.8 or later, ``torch-cluster`` before), and images
    given as ``ase.Atoms``. The ``.model`` files that MACE distributes, such as the
    MACE-OFF and MACE-MP foundation models, are saved this way. The model
    runs in the run's ``dtype`` (float32 by default), and no total charge
    or spin is passed to it. Energies and forces are in the units of the
    model's training data. See :ref:`the mace keys <mace>`.

    References
    ----------
    I. Batatia, D. P. Kovács, G. N. C. Simm, C. Ortner and G. Csányi, 2022,
    "MACE: Higher Order Equivariant Message Passing Neural Networks for Fast
    and Accurate Force Fields", NeurIPS 2022,
    `arXiv:2206.07697 <https://arxiv.org/abs/2206.07697>`__.
    """

    def __init__(self, model_path=None, calculator=None, **kwargs):
        """Load the model and encode the elements, or take the models of a calculator.

        Parameters
        ----------
        model_path : str, optional
            Path to a MACE model saved whole with ``torch.save`` (not a state
            dictionary). It is loaded with ``weights_only=False``, which runs
            code stored in the file, so load only files you trust. The model
            is converted to ``dtype``. Required without ``calculator``.
        calculator : mace.calculators.MACECalculator, optional
            Your own calculator, in place of ``model_path``, for example from ``mace_mp()`` or ``mace_off()``. Each configuration is converted to MACE's input as the calculator converts it, with its cutoff, element table, head, precision, device, unit conversions and the ``atoms.info`` keys it reads (such as total charge and spin), and with its neighbor list, which includes periodic copies; so, unlike a model loaded by name, it applies to periodic systems. A committee of models is averaged, as the calculator averages it. The models are called with ``training=True``, a call argument that keeps the force graph and changes no state. Passed by :func:`~popcornn.potentials.get_potential` for ``potential_params: {calculator: calc}``.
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
                "The mace potential needs either model_path or a MACECalculator as "
                "'calculator', not both or neither."
            )
        if calculator is not None:
            # Stored outside nn.Module's registry, so that the calculator's weights
            # never join the path's parameters or its state_dict.
            object.__setattr__(self, "calculator", calculator)
            self._template = _calculator_template(kwargs["images"])
            return
        if self.pbc is not None and self.pbc.any():
            raise ValueError(
                "The mace potential loaded from model_path builds its neighbor graph "
                "without periodic copies, so it cannot evaluate periodic images (pbc "
                f"is {self.pbc.tolist()}). For a molecule or cluster, set pbc False "
                "on every image (atoms.pbc = False); for a periodic system, pass a "
                "MACECalculator as 'calculator' instead of model_path (Python only; "
                "see 'Your own ASE calculator' in the user guide), which builds the "
                "neighbor list with periodic copies."
            )
        self.model = self._load_model(model_path)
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
        if self.calculator is not None:
            return self._forward_calculator(positions)
        data = self._data_formatter(positions)
        pred = self.model(data.to_dict(), compute_force=False)
        # pred = self.model(data.to_dict(), training=True)
        energies = pred["energy"].view(*positions.shape[:-1], 1)
        # forces = pred['forces'].view(*positions.shape)
        forces = self.calculate_conservative_forces(energies, positions)
        # return PotentialOutput(energies=energies)
        forces = forces.view(*positions.shape)
        return PotentialOutput(energies=energies, forces=forces)

    def _forward_calculator(self, positions):
        """Evaluate the calculator's models, with the calculator's own conversion of each configuration."""
        from mace import data as mace_data  # noqa: PLC0415
        from mace.tools import torch_geometric as mace_geometric  # noqa: PLC0415
        from mace.tools import torch_tools  # noqa: PLC0415

        calc = self.calculator
        shape = positions.shape
        x = positions.reshape(-1, shape[-1])
        keys = mace_data.KeySpecification(
            info_keys=calc.info_keys,
            arrays_keys={**calc.arrays_keys, "charges": calc.charges_key},
        )
        graphs = []
        atoms = self._template.copy()
        with torch_tools.default_dtype(calc.default_dtype):
            for row in x.detach().cpu().numpy():
                # The neighbor list is built from the detached positions; the
                # model builds the edge vectors from the positions set below.
                atoms.positions = row.reshape(-1, 3)
                config = mace_data.config_from_atoms(
                    atoms, key_specification=keys, head_name=calc.head
                )
                graphs.append(
                    mace_data.AtomicData.from_config(
                        config,
                        z_table=calc.z_table,
                        cutoff=calc.r_max,
                        heads=calc.available_heads,
                    )
                )
        batch = mace_geometric.Batch.from_data_list(graphs).to(calc.device).to_dict()
        energies = forces = 0.0
        for calculator_model in calc.models:
            # The eager model, if the calculator compiled it.
            model = getattr(calculator_model, "_orig_mod", calculator_model)
            model_dtype = next(model.parameters()).dtype
            data = {
                key: value.to(model_dtype)
                if torch.is_tensor(value) and value.is_floating_point()
                else value
                for key, value in batch.items()
            }
            data["positions"] = x.reshape(-1, 3).to(
                device=calc.device, dtype=model_dtype
            )
            # In the calculator's default dtype, as MACECalculator calls it:
            # some MACE kernels create tensors during the forward pass.
            with torch_tools.default_dtype(calc.default_dtype), _frozen_weights(model):
                output = model(
                    data, training=True, compute_force=True, compute_stress=False
                )
            energies = energies + output["energy"]
            forces = forces + output["forces"]
        k = len(calc.models)
        energies = energies / k * calc.energy_units_to_eV
        forces = forces / k * calc.energy_units_to_eV / calc.length_units_to_A
        return PotentialOutput(
            energies=energies.reshape(*shape[:-1], 1).to(positions),
            forces=forces.reshape(shape).to(positions),
        )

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

        Edges join every pair of atoms of a structure closer than the model's
        ``r_max``, with no cap on the number of neighbors; the periodic shifts
        are all zero, so periodic images are not considered.
        """
        n_atoms = self.n_atoms
        n_data = pos.numel() // (n_atoms * 3)

        positions = pos.view(n_data * n_atoms, 3)
        cell = self.cell.repeat(n_data, 1)
        node_attrs = self.node_attrs.repeat(n_data, 1)
        batch = torch.arange(n_data, device=self.device).repeat_interleave(n_atoms)
        ptr = torch.arange(0, n_data + 1, device=self.device) * n_atoms
        # No neighbor cap: an atom can have at most n_atoms - 1 neighbors, so the
        # graph is MACE's own (radius_graph's default cap is 32).
        edge_index = radius_graph(
            positions, r=self.model.r_max, batch=batch, max_num_neighbors=n_atoms
        )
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
