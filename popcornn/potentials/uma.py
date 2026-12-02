"""Wrapper for Meta's UMA universal machine-learned interatomic potentials, run through fairchem."""

from __future__ import annotations

import contextlib

import torch
from fairchem.core import FAIRChemCalculator, pretrained_mlip
from fairchem.core.datasets import data_list_collater
from fairchem.core.datasets.atomic_data import AtomicData
from fairchem.core.units.mlip_unit.api.inference import InferenceSettings

from .base_potential import BasePotential, PotentialOutput


class UMAPotential(BasePotential):
    """A pretrained UMA (Universal Model for Atoms) potential from Meta, loaded by name through fairchem.

    UMA is a family of machine-learned interatomic potentials trained on
    molecules, materials, catalysts and other systems. One model serves
    several chemical domains, chosen by ``task_name``. This wrapper downloads
    the named checkpoint through ``fairchem-core`` (a popcornn dependency)
    from Hugging Face, which needs a Hugging Face account with access to the
    UMA models and a login token; see
    [machine-learned interatomic potentials][machine-learned-interatomic-potentials]
    and [the uma keys][uma]. Unlike the other MLIP wrappers here, it passes
    the cell and periodic boundary conditions to the model, which builds
    periodic neighbors, so it applies to periodic systems as well as
    molecules. fairchem's model accepts only periodic boundary conditions
    that are all True or all False: images with mixed ones, such as the
    ``[True, True, False]`` of ``ase.build.fcc111``, fail at the first
    evaluation with ``AssertionError``, so set ``pbc`` True on all three
    cell vectors for a slab. The wrapper also passes the tags, the total
    charge ``atoms.info["charge"]`` and the spin ``atoms.info["spin"]``,
    read from the first image (all images must agree; charge and spin are 0
    when missing). The UMA model code in fairchem-core 2.20.0 does not read
    the tags, and fairchem documents charge and spin as used only by the
    ``omol`` task. For ``task_name="omol"`` the spin is the multiplicity
    $2S + 1$ and must be set, 1 for a closed-shell singlet: popcornn passes
    0 when it is missing, unlike fairchem's own calculator, which assumes 1
    and warns. For the other tasks, fairchem's calculator also uses 0 and 0.
    See [tags, charge and spin][tags-charge-and-spin]. It is selected with ``name: uma`` and
    needs images given as ``ase.Atoms``. Energies are in eV and forces in
    eV/Å, and the forces can be differentiated with respect to the positions,
    which popcornn's force-based losses need.

    References
    ----------
    B. M. Wood et al., 2025, "UMA: A Family of Universal Models for Atoms",
    [arXiv:2506.23971](https://arxiv.org/abs/2506.23971).
    """

    def __init__(self, model_name, task_name, **kwargs):
        """Download and load the model.

        Parameters
        ----------
        model_name : str
            Name of the UMA checkpoint, for example ``"uma-s-1p1"``.
        task_name : str
            The chemical domain whose output head is used: ``"omol"``
            (molecules), ``"omat"`` (inorganic materials), ``"oc20"``
            (catalysis on surfaces), ``"odac"`` (metal-organic frameworks)
            or ``"omc"`` (molecular crystals), and others that fairchem
            accepts.
        **kwargs
            ``images``, ``device`` and ``dtype``, passed to
            [`BasePotential`][popcornn.potentials.base_potential.BasePotential].
            The model runs in ``dtype``.
        """
        super().__init__(**kwargs)
        self.task_name = task_name
        self.predictor = self._load_model(model_name, task_name)
        self._n_eval = 0

    def _cuda_device_context(self):
        """Make ``self.device`` the current CUDA device inside a ``with`` block.

        fairchem accepts only ``"cpu"``/``"cuda"`` and takes the GPU index from
        ``torch.cuda.current_device()`` when the predictor is built, so a GPU
        index such as ``cuda:1`` is honored only if the predictor is built
        inside this context. ``predict`` also runs inside it as a safeguard:
        with the ``InferenceSettings`` used here
        (``activation_checkpointing=True``) fairchem runs its pure-PyTorch
        backend, which follows the tensors' device, not its Triton backend
        (``umas_fast_gpu``), whose kernels launch on the current device.
        ``torch.cuda.device`` raises when no GPU is visible, so CPU runs get a
        no-op context.
        """
        if self.device.type == "cuda":
            return torch.cuda.device(
                self.device
            )  # index-less 'cuda' keeps the current GPU
        return contextlib.nullcontext()

    def forward(self, positions):
        """Evaluate the energies and forces.

        Parameters
        ----------
        positions : torch.Tensor
            Configurations of shape ``[N, D]`` in Å, ``D = 3 * n_atoms``.

        Returns
        -------
        PotentialOutput
            ``energies`` ``[N, 1]`` in eV and ``forces`` ``[N, D]`` in eV/Å.
        """
        data = self._data_formatter(positions)
        with self._cuda_device_context():
            pred = self.predictor.predict(data)
        self._n_eval += 1
        energies = (
            pred["energy"]
            .unsqueeze(-1)
            .to(
                dtype=self.dtype
            )  # https://github.com/facebookresearch/fairchem/issues/1317
        )
        forces = pred["forces"].view(*positions.shape)
        return PotentialOutput(energies=energies, forces=forces)

    def _load_model(self, model_name, task_name):
        """Build fairchem's predictor for the named checkpoint and task, in ``self.dtype`` on ``self.device``."""
        # Pass self.dtype to fairchem's model through InferenceSettings.
        # fairchem's default is float32; without this, a float64 run would
        # still use float32 UMA weights and return float32 forces.
        inference_settings = InferenceSettings(base_precision_dtype=self.dtype)
        # fairchem rejects an indexed device; the GPU index comes from the
        # current CUDA device set by the context.
        with self._cuda_device_context():
            predictor = pretrained_mlip.get_predict_unit(
                model_name=model_name,
                device=self.device.type,
                inference_settings=inference_settings,
            )
            calc = FAIRChemCalculator(predictor, task_name=task_name)
        # With the energy-and-force head in training mode, fairchem computes
        # the forces with create_graph=True, so the forces stay differentiable
        # with respect to the positions and the loss can be backpropagated
        # through them.
        calc.predictor.model.module.output_heads[
            "energyandforcehead"
        ].head.training = True
        return calc.predictor

    def _data_formatter(self, positions):
        """Turn ``[N, D]`` positions into a fairchem batch of ``N`` ``AtomicData`` structures.

        Each structure carries the images' cell, periodic boundary conditions,
        charge, spin and tags, and is labeled with ``task_name``. The edges are
        left empty and built by fairchem (``otf_graph=True``).
        """
        positions = positions.view(*positions.shape[:-1], self.n_atoms, 3)
        data_list = []
        for pos in positions:
            data = AtomicData(
                pos=pos,
                atomic_numbers=self.atomic_numbers.long(),
                cell=self.cell.unsqueeze(0),
                pbc=self.pbc.unsqueeze(0),
                natoms=torch.tensor(
                    [self.n_atoms], device=self.device, dtype=torch.long
                ),
                edge_index=torch.empty((2, 0), device=self.device, dtype=torch.long),
                cell_offsets=torch.empty((0, 3), device=self.device, dtype=self.dtype),
                nedges=torch.tensor([0], device=self.device, dtype=torch.long),
                charge=self.charge.unsqueeze(0),
                spin=self.spin.unsqueeze(0),
                fixed=torch.zeros_like(self.atomic_numbers, dtype=torch.long),
                tags=self.tags.long(),
            )
            data.dataset = self.task_name
            data_list.append(data)
        return data_list_collater(data_list, otf_graph=True)
