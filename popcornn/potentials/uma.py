"""Wrapper for Meta's UMA universal machine-learned interatomic potentials, run through fairchem."""

from __future__ import annotations

import contextlib
import importlib.metadata
import re

import torch
from fairchem.core import FAIRChemCalculator, pretrained_mlip
from fairchem.core.datasets import data_list_collater
from fairchem.core.units.mlip_unit.api.inference import InferenceSettings

from .base_potential import (
    BasePotential,
    PotentialOutput,
    _calculator_template,
    register_potential,
)

# The first fairchem-core release whose UMA model runs mixed periodic boundary
# conditions, such as [True, True, False] for a slab: 2.21.0 ("Allow mixed
# PBC", facebookresearch/fairchem#2013). Up to 2.20.0, the model asserts at
# its first evaluation that pbc is all True or all False, and fairchem's
# calculator raises MixedPBCError.
_FAIRCHEM_MIXED_PBC = (2, 21)


def _check_mixed_pbc(pbc):
    """Raise ``ValueError`` for mixed periodic boundary conditions if the installed fairchem-core cannot run them.

    Nothing is checked when ``pbc`` is None or the version cannot be read, so that fairchem itself decides.
    """
    if pbc is None or pbc.all() or not pbc.any():
        return
    try:
        version = importlib.metadata.version("fairchem-core")
    except importlib.metadata.PackageNotFoundError:
        return
    match = re.match(r"(\d+)\.(\d+)", version)
    if (
        match is None
        or tuple(int(part) for part in match.groups()) >= _FAIRCHEM_MIXED_PBC
    ):
        return
    raise ValueError(
        f"The images have periodic boundary conditions {pbc.tolist()}, some True and "
        f"some False, which UMA runs only with fairchem-core 2.21.0 or later; "
        f"fairchem-core {version} is installed. Upgrade fairchem-core, or set pbc "
        "True along all three cell vectors (atoms.pbc = True, with enough vacuum "
        "along the non-periodic one) on every image."
    )


@register_potential("uma")
class UMAPotential(BasePotential):
    """A UMA (Universal Model for Atoms) potential from Meta, run through fairchem: loaded by name, or taken from your own ``FAIRChemCalculator``.

    UMA is a family of machine-learned interatomic potentials trained on molecules, materials, catalysts and other systems. One model serves several chemical domains, chosen by ``task_name``. Selected with ``name: uma`` and ``model_name``, this wrapper downloads the named checkpoint through ``fairchem-core`` (a popcornn dependency) from Hugging Face, which needs a Hugging Face account with access to the UMA models and a login token; see :ref:`machine-learned interatomic potentials <machine-learned-interatomic-potentials>` and :ref:`the uma keys <uma>`. Given a ``FAIRChemCalculator`` as ``potential_params: {calculator: calc}``, it runs that calculator's model instead, with the calculator's task, precision, device and inference settings, and without changing the calculator (see :ref:`your-own-ase-calculator`); this covers every fairchem model with conservative forces, not only UMA.

    Unlike the other MLIP wrappers here, it passes the cell and periodic boundary conditions to the model, which builds periodic neighbors, so it applies to periodic systems as well as molecules. Mixed periodic boundary conditions, such as the ``[True, True, False]`` of ``ase.build.fcc111``, need fairchem-core 2.21.0 or later; with an older fairchem-core, whose model accepts only ``pbc`` all True or all False, building the potential raises ``ValueError``, and ``pbc`` must then be set True on all three cell vectors for a slab. The wrapper also passes the tags, the total charge ``atoms.info["charge"]`` and the spin ``atoms.info["spin"]``. The UMA model code in fairchem-core 2.20.0 does not read the tags, and fairchem documents charge and spin as used only by the ``omol`` task. For ``task_name="omol"`` the spin is the multiplicity :math:`2S + 1`, 1 for a closed-shell singlet. popcornn passes the charge and spin the images set, and fills in no default of its own: a missing one gets fairchem's default, as on your own structures (for ``omol``, charge 0 and spin 1, each with a warning from fairchem; for the other tasks, 0). See :ref:`tags, charge and spin <tags-charge-and-spin>`. It needs images given as ``ase.Atoms``. Energies are in eV and forces in eV/Å, and the forces can be differentiated with respect to the positions, which popcornn's force-based losses need.

    References
    ----------
    B. M. Wood et al., 2025, "UMA: A Family of Universal Models for Atoms",
    `arXiv:2506.23971 <https://arxiv.org/abs/2506.23971>`__.
    """

    def __init__(self, model_name=None, task_name=None, calculator=None, **kwargs):
        """Load the model by name, or take the model of a calculator.

        Parameters
        ----------
        model_name : str, optional
            Name of the UMA checkpoint, for example ``"uma-s-1p1"``. Required without ``calculator``.
        task_name : str, optional
            The chemical domain whose output head is used: ``"omol"`` (molecules), ``"omat"`` (inorganic materials), ``"oc20"`` (catalysis on surfaces), ``"odac"`` (metal-organic frameworks) or ``"omc"`` (molecular crystals), and others that fairchem accepts. Required without ``calculator``.
        calculator : fairchem.core.FAIRChemCalculator, optional
            Your own calculator, in place of ``model_name`` and ``task_name``; its task is used. Passed by :func:`~popcornn.potentials.get_potential` for ``potential_params: {calculator: calc}``.
        **kwargs
            ``images``, ``device`` and ``dtype``, passed to :class:`~popcornn.potentials.base_potential.BasePotential`. Loaded by name, the model runs in ``dtype``; a calculator's model runs in its own precision and on its own device, and its results are converted to ``dtype`` and ``device``.

        Raises
        ------
        ValueError
            If ``calculator`` is given together with ``model_name`` or ``task_name``, or if neither ``calculator`` nor both of them are given; or if the images' periodic boundary conditions are mixed (some True, some False) and the installed fairchem-core is older than 2.21.0, which cannot run them.
        """
        super().__init__(**kwargs)
        images = kwargs["images"]
        _check_mixed_pbc(images.pbc)
        if calculator is None:
            if model_name is None or task_name is None:
                raise ValueError(
                    "The uma potential needs model_name and task_name, or a "
                    "FAIRChemCalculator as 'calculator'."
                )
            fairchem_calculator = self._load_model(model_name, task_name)
            # popcornn's own calculator: nothing to attach to the TS. The
            # template has the charge and spin only if the images set them,
            # so that fairchem fills in its own defaults below.
            template = _calculator_template(images, from_first_image=False)
        else:
            if model_name is not None or task_name is not None:
                raise ValueError(
                    "Give the uma potential either a calculator or model_name and "
                    "task_name, not both; the calculator's own model and task are used."
                )
            fairchem_calculator = calculator
            # Stored outside nn.Module's registry, so that the calculator's weights
            # never join the path's parameters or its state_dict.
            object.__setattr__(self, "calculator", calculator)
            template = _calculator_template(images, from_first_image=True)
        object.__setattr__(self, "_fairchem_calculator", fairchem_calculator)
        self.task_name = fairchem_calculator.task_name
        # As FAIRChemCalculator.calculate does: fill in fairchem's defaults (for
        # example charge and spin for omol), then convert to fairchem's format.
        # One structure, whose positions each evaluation replaces.
        fairchem_calculator.predictor.validate_atoms_data(template, self.task_name)
        self._data = fairchem_calculator.a2g(template)

    def _native_problem(self):
        """Return why this calculator's model cannot be run natively, or None if it can."""
        settings = self._fairchem_calculator.predictor.inference_settings
        if getattr(settings, "external_graph_gen", False):
            return "its inference settings build the neighbor graph outside the model (external_graph_gen)"
        return None

    def _cuda_device_context(self, device):
        """Make ``device`` the current CUDA device inside a ``with`` block; a no-op on the CPU.

        fairchem accepts only ``"cpu"``/``"cuda"`` and takes the GPU index from ``torch.cuda.current_device()`` when the predictor is built, so a GPU index such as ``cuda:1`` is honored only if the predictor is built inside this context. The evaluation also runs inside it as a safeguard for kernels that launch on the current device.
        """
        if device.type == "cuda":
            return torch.cuda.device(device)  # index-less 'cuda' keeps the current GPU
        return contextlib.nullcontext()

    def forward(self, positions):
        """Evaluate the energies and forces.

        The model is called directly on a batch of all the configurations, not through the predictor's ``predict`` method, which detaches its outputs (fairchem-core 2.26) and may run a compiled copy of the model that cannot be differentiated twice. The force head computes its forces with ``create_graph=True`` during the call, and is put back as it was afterwards.

        Parameters
        ----------
        positions : torch.Tensor
            Configurations of shape ``[N, D]`` in Å, ``D = 3 * n_atoms``.

        Returns
        -------
        PotentialOutput
            ``energies`` ``[N, 1]`` in eV and ``forces`` ``[N, D]`` in eV/Å, in the dtype and on the device of ``positions``.
        """
        shape = positions.shape
        x = positions.reshape(-1, shape[-1])
        predictor = self._fairchem_calculator.predictor
        if not predictor.lazy_model_intialized:
            # fairchem builds the model at its first prediction; let it, on one
            # structure without gradients.
            with self._cuda_device_context(self.device):
                predictor.predict(self._batch(x[:1].detach()))
        data = self._batch(x).to(predictor.device)
        data["pos"] = data["pos"].to(predictor.inference_settings.base_precision_dtype)
        with self._cuda_device_context(data["pos"].device):
            model = predictor.model.module  # the eager model, even if compiled
            if not hasattr(model, "output_heads"):
                # fairchem's nitro kernels (its default inference settings on a
                # GPU in fairchem-core 2.26) replace the model with one whose
                # forces have no autograd graph.
                raise RuntimeError(
                    "the predictor runs fairchem's nitro kernels, whose forces popcornn "
                    "cannot differentiate; build it with inference_settings='batch' "
                    "to run it natively"
                )
            model.on_predict_check(data)
            head = model.output_heads["energyandforcehead"].head
            training = head.training
            head.training = True  # compute the forces with create_graph=True
            # The weights are left as they are, unlike in the MACE and NewtonNet
            # wrappers: fairchem recomputes parts of the forward pass during the
            # backward pass (activation checkpointing), when weights frozen only
            # for this call would be trainable again and the recomputed graph
            # would not match. fairchem-core 2.26 freezes them itself; with
            # older versions, a .backward() (integrate_gradient=False) also
            # fills their .grad.
            try:
                output = model(data)
            finally:
                head.training = training
        energy_task = predictor.tasks[f"{self.task_name}_energy"]
        forces_task = predictor.tasks[f"{self.task_name}_forces"]
        energies = energy_task.normalizer.denorm(output[energy_task.name]["energy"])
        if energy_task.element_references is not None:
            energies = energy_task.element_references.undo_refs(data, energies)
        forces = forces_task.normalizer.denorm(output[forces_task.name]["forces"])
        return PotentialOutput(
            energies=energies.reshape(*shape[:-1], 1).to(positions),
            forces=forces.reshape(shape).to(positions),
        )

    def _batch(self, x):
        """Collate ``N`` copies of the stored structure, with positions ``x`` ``[N, D]`` (kept in the autograd graph)."""
        batch = data_list_collater([self._data] * len(x), otf_graph=True)
        batch["pos"] = x.reshape(-1, 3)
        return batch

    def _load_model(self, model_name, task_name):
        """Build a fairchem calculator for the named checkpoint and task, in ``self.dtype`` on ``self.device``."""
        # Pass self.dtype to fairchem's model through InferenceSettings.
        # fairchem's default is float32; without this, a float64 run would
        # still use float32 UMA weights and return float32 forces.
        inference_settings = InferenceSettings(base_precision_dtype=self.dtype)
        # fairchem rejects an indexed device; the GPU index comes from the
        # current CUDA device set by the context.
        with self._cuda_device_context(self.device):
            predictor = pretrained_mlip.get_predict_unit(
                model_name=model_name,
                device=self.device.type,
                inference_settings=inference_settings,
            )
            return FAIRChemCalculator(predictor, task_name=task_name)
