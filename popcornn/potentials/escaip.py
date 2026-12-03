"""Wrapper for the EScAIP machine-learned interatomic potential, loaded through fairchem."""

from __future__ import annotations

import sys

import torch
from fairchem.core.common.relaxation.ase_utils import OCPCalculator
from torch_geometric.data import Data

# Makes a local EScAIP checkout importable when fairchem builds the model.
# The path is one developer's directory; on any other machine the EScAIP
# package must be importable some other way.
sys.path.append("/global/homes/e/ericyuan/GitHub/EScAIP")

from .base_potential import BasePotential, PotentialOutput


class EScAIPPotential(BasePotential):
    """The EScAIP attention-based interatomic potential, loaded from a fairchem config and checkpoint.

    EScAIP (Efficiently Scaled Attention Interatomic Potential) is a
    machine-learned interatomic potential built for speed at large model
    sizes. This wrapper builds the model through fairchem's
    ``OCPCalculator``, uses the exponential-moving-average weights when the
    checkpoint has them, and takes both energies and forces directly from the
    model's outputs. It is selected with ``name: escaip`` and needs the
    EScAIP code to be importable, plus images given as ``ase.Atoms`` with a
    cell. Positions are passed to the model in single precision
    (``float32``).

    The wrapper imports ``OCPCalculator`` from
    ``fairchem.core.common.relaxation.ase_utils``, a module that the
    fairchem-core 2.x releases popcornn installs do not contain, so with
    them importing this module, and therefore ``get_potential("escaip")``,
    fails with ``ModuleNotFoundError``.

    References
    ----------
    E. Qu and A. S. Krishnapriyan, 2024, "The Importance of Being Scalable:
    Improving the Speed and Accuracy of Neural Network Interatomic
    Potentials Across Chemical Domains", NeurIPS 2024,
    [arXiv:2410.24169](https://arxiv.org/abs/2410.24169).
    """

    def __init__(self, config_yml, checkpoint_path, cpu, **kwargs):
        """Build the model from its config and checkpoint.

        Parameters
        ----------
        config_yml : str
            Path to the EScAIP model's fairchem configuration YAML file.
        checkpoint_path : str
            Path to the EScAIP checkpoint.
        cpu : bool
            If True, fairchem places the model on the CPU. This, not
            ``device``, decides where the model runs.
        **kwargs
            ``images``, ``device`` and ``dtype``, passed to
            [`BasePotential`][popcornn.potentials.base_potential.BasePotential].
        """
        super().__init__(**kwargs)
        calc = OCPCalculator(
            config_yml=config_yml, checkpoint_path=checkpoint_path, cpu=cpu
        )
        self.trainer = calc.trainer
        self.trainer.model.eval()
        # Evaluate with the exponential-moving-average weights when present.
        if self.trainer.ema is not None:
            self.trainer.ema.store()
            self.trainer.ema.copy_to()
        self.trainer.model.requires_grad_(False)

    def forward(self, positions):
        """Evaluate the energies and forces.

        Parameters
        ----------
        positions : torch.Tensor
            Configurations of shape ``[N, D]`` in Å, ``D = 3 * n_atoms``.

        Returns
        -------
        PotentialOutput
            ``energies`` of shape ``[N]`` (not ``[N, 1]`` as for the other
            potentials) and ``forces`` of shape ``[N, D]``, in the units of
            the training data.
        """
        data = self._data_formatter(positions)
        pred = self.trainer.model(data)
        # Undo the normalization of the targets used in training.
        for key in pred:
            pred[key] = self.trainer._denorm_preds(key, pred[key], data)
        energies = pred["energy"].view(-1)
        forces = pred["forces"].view(*positions.shape)
        return PotentialOutput(energies=energies, forces=forces)

    def _data_formatter(self, pos):
        """Turn ``[N, D]`` positions into one batched ``torch_geometric`` graph of ``N`` structures."""
        pos: torch.Tensor = pos.float()
        atomic_numbers: torch.Tensor = self.atomic_numbers
        cell: torch.Tensor = self.cell.float()
        tags: torch.Tensor = self.tags
        n_atoms: int = self.n_atoms
        n_data: int = pos.shape[0]

        return Data(
            atomic_numbers=atomic_numbers.repeat(n_data),
            pos=pos.view(n_data * n_atoms, 3),
            cell=cell.repeat(n_data, 1, 1),
            batch=torch.arange(n_data, device=self.device).repeat_interleave(n_atoms),
            natoms=torch.tensor(n_atoms, device=self.device).repeat(n_data),
            num_graphs=n_data,
            tags=tags.repeat(n_data),
        )
