"""Wrapper for the Orb machine-learned interatomic potentials from Orbital Materials."""

from __future__ import annotations

import contextlib
import warnings

import torch

from .base_potential import (
    BasePotential,
    PotentialOutput,
    _calculator_template,
    _frozen_weights,
    register_potential,
)


@contextlib.contextmanager
def _default_dtype(dtype):
    """Inside the block, ``dtype`` is torch's default dtype; the previous one is put back on exit."""
    previous = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(previous)


@register_potential("orb")
class OrbPotential(BasePotential):
    """An Orb graph neural network potential, loaded by name through ``orb-models``.

    Orb is a family of graph neural network interatomic potentials from
    Orbital Materials. This wrapper loads a pretrained Orb model, or your
    own weights for one of its architectures, with ``orb-models``' own
    loader (``orb_models.forcefield.pretrained``), which also gives the
    model's graph settings: its cutoff radius (6 Å for the current models)
    and its neighbor limit (20 for the ``-20-`` and ``orb-v2`` models, 120
    for the others). Each configuration's graph is built by ``orb-models``'
    own featurization, as Orb's ASE calculator (``ORBCalculator``) builds
    it: each atom is joined to its nearest neighbors within the cutoff, up
    to the model's limit, with periodic copies when the images are
    periodic. So the energies and forces are those of ``ORBCalculator``,
    for molecules and for periodic systems alike (``pbc`` all True or all
    False, as ``orb-models`` requires). Only the edge vectors are
    recomputed from the positions popcornn passes, so that the energy and
    forces can be differentiated with respect to them. It is selected with
    ``name: orb`` and needs the ``orb-models`` package (0.6 or later; tested
    with 0.6.2 and 0.7.0) and images given as ``ase.Atoms``. Energies are in eV and
    forces in eV/Å. See :ref:`the orb keys <orb>`.

    The forces of a conservative model (``orb-v3-conservative-*``,
    ``orbmol-*``) are the negative gradient of its energy, as Orb computes
    them. A direct model (``orb-v2``, ``orb-v3-direct-*``) also predicts the
    forces directly; ``use_autograd`` chooses between these and the negative
    gradient of its energy.

    References
    ----------
    M. Neumann, J. Gin, B. Rhodes, S. Bennett, Z. Li, H. Choubisa, A. Hussey
    and J. Godwin, 2024, "Orb: A Fast, Scalable Neural Network Potential",
    `arXiv:2410.22570 <https://arxiv.org/abs/2410.22570>`__.
    """

    def __init__(self, model_name=None, model_path=None, use_autograd=False, **kwargs):
        """Load the model and the settings of its graph.

        Parameters
        ----------
        model_name : str
            The name of an Orb model in ``orb-models``' table of pretrained
            models (``orb_models.forcefield.pretrained.ORB_PRETRAINED_MODELS``),
            for example ``"orb-v3-conservative-inf-omat"`` (materials),
            ``"orb-v3-conservative-omol"`` (molecules) or ``"orb-v2"``. Its
            weights are downloaded by ``orb-models`` at first use and cached.
        model_path : str, optional
            Your own weights for the architecture of ``model_name``, for
            example from fine-tuning: a local path or URL to a checkpoint of
            the model's ``state_dict``, as ``orb-models``' loader takes for
            ``weights_path``. It is loaded with ``weights_only=True``. By
            default, the published weights of ``model_name``.
        use_autograd : bool, default False
            For a direct model, return the negative gradient of the energy
            as the forces (True), or the model's direct force prediction
            (False). Direct forces are not conservative: they are not
            exactly the negative gradient of the energy, but the force-based
            losses and the TS search use them as if they were. For a
            conservative model the forces are the negative gradient of the
            energy either way.
        **kwargs
            ``images``, ``device`` and ``dtype``, passed to
            :class:`~popcornn.potentials.base_potential.BasePotential`. The
            model is loaded in ``dtype`` and on ``device``.

        Raises
        ------
        ValueError
            If ``model_name`` is missing or not a name of
            ``ORB_PRETRAINED_MODELS``; if the images are periodic along some
            cell vectors but not all, which ``orb-models`` does not support;
            if the model is conditioned on total
            charge and spin and ``atoms.info`` of the first image lacks
            ``"charge"`` or ``"spin"`` (the spin multiplicity), as
            ``ORBCalculator`` requires them; or if the model has a Coulomb
            module (``orbmol-v2``) and the images are periodic, since its
            periodic Coulomb forces cannot be differentiated.
        """
        super().__init__(**kwargs)
        if model_name is None:
            raise ValueError(
                "The orb potential needs model_name, the name of an Orb model in "
                "orb_models.forcefield.pretrained.ORB_PRETRAINED_MODELS, such as "
                "'orb-v3-conservative-inf-omat'. model_path, if given, holds your "
                "own weights (a state_dict) for that model's architecture; a model "
                "saved whole with torch.save is no longer accepted."
            )
        if self.pbc is not None and self.pbc.any() and not self.pbc.all():
            raise ValueError(
                "Orb models take pbc that is all True or all False, not "
                f"{self.pbc.tolist()} (orb-models raises NotImplementedError for "
                "it). For a slab with vacuum above it, set atoms.pbc = True on every "
                "image."
            )
        self.use_autograd = use_autograd
        self.model, self.adapter = self._load_model(model_name, model_path)
        self._model_dtype = next(self.model.parameters()).dtype
        self._conservative = hasattr(self.model, "grad_forces_name")
        if not self._conservative and "forces" not in self.model.heads:
            raise ValueError(
                f"The Orb model {model_name!r} has neither conservative forces nor a "
                "force head."
            )
        # The structure each configuration is converted from, with the
        # info (charge, spin), cell and pbc of the first image.
        self._template = _calculator_template(kwargs["images"])
        if self._expects_charge_and_spin() and not {"charge", "spin"} <= set(
            self._template.info
        ):
            raise ValueError(
                f"The Orb model {model_name!r} is conditioned on the total charge "
                "and spin: set atoms.info['charge'] and atoms.info['spin'] (the "
                "spin multiplicity, 1 for a closed-shell singlet) on the images."
            )
        if getattr(self.model, "coulomb_module", None) is not None and (
            self.pbc is not None and self.pbc.any()
        ):
            raise ValueError(
                f"The Orb model {model_name!r} adds periodic Coulomb forces that "
                "orb-models detaches from the autograd graph, so popcornn cannot "
                "differentiate them; use it with pbc False."
            )

    def _expects_charge_and_spin(self):
        """Whether the model is conditioned on total charge and spin, as ``ORBCalculator`` decides it."""
        from orb_models.common.models.nn_util import (  # noqa: PLC0415
            ChargeSpinConditioner,
        )

        conditioner = getattr(self.model.model, "conditioner", None)
        return isinstance(conditioner, ChargeSpinConditioner)

    @contextlib.contextmanager
    def _differentiable_forces(self):
        """Inside the block, a conservative model keeps the graph of its forces, so that they can be differentiated.

        A conservative Orb model differentiates its energy with ``create_graph``
        only in training mode. Only the top-level module's flag is set, so
        that its submodules (normalizers, heads) stay in evaluation mode; it
        is put back on exit.
        """
        training = self.model.training
        self.model.training = True
        try:
            with _frozen_weights(self.model):
                yield
        finally:
            self.model.training = training

    def forward(self, positions):
        """Evaluate the energies and forces.

        Parameters
        ----------
        positions : torch.Tensor
            Configurations of shape ``[N, D]`` in Å, ``D = 3 * n_atoms``.
            With ``use_autograd=True`` or a conservative model, they must
            require gradients for the forces to be differentiable.

        Returns
        -------
        PotentialOutput
            ``energies`` ``[N, 1]`` in eV and ``forces`` ``[N, D]`` in eV/Å,
            in the dtype and on the device of ``positions``.
        """
        shape = positions.shape
        # In the model's dtype as the default, as orb-models runs it: some of
        # its layers create tensors of the default dtype during the call.
        with _default_dtype(self._model_dtype):
            graph = self._data_formatter(
                positions.reshape(-1, self.n_atoms, 3).to(
                    device=self.device, dtype=self._model_dtype
                )
            )
            if self._conservative:
                with self._differentiable_forces():
                    pred = self.model.predict(graph)
                forces = pred[self.model.grad_forces_name]
            else:
                pred = self.model.predict(graph)
                forces = None if self.use_autograd else pred["forces"]
        energies = pred["energy"].reshape(*shape[:-1], 1).to(positions)
        if forces is None:
            forces = self.calculate_conservative_forces(energies, positions)
        return PotentialOutput(
            energies=energies, forces=forces.reshape(shape).to(positions)
        )

    def _load_model(self, model_name, model_path):
        """Load the named model and its atoms adapter with ``orb-models``' loader, in ``self.dtype`` on ``self.device``.

        The loader sets torch's global default dtype and float32 matmul
        precision; both are put back.
        """
        from orb_models.forcefield import pretrained  # noqa: PLC0415

        loaders = pretrained.ORB_PRETRAINED_MODELS
        if model_name not in loaders:
            raise ValueError(
                f"Unknown Orb model {model_name!r}; orb-models knows "
                f"{', '.join(sorted(loaders))}."
            )
        load_kwargs = {
            "device": self.device,
            "precision": "float64"
            if self.dtype == torch.float64
            else "float32-highest",
            # Eager: popcornn differentiates the forces again.
            "compile": False,
        }
        if model_path is not None:
            load_kwargs["weights_path"] = str(model_path)
        matmul_precision = torch.get_float32_matmul_precision()
        # The architecture is built before the loader converts it to the
        # precision, and some of its constants are plain tensors of the
        # default dtype; build it in self.dtype, so that they are in it too.
        try:
            with _default_dtype(self.dtype), warnings.catch_warnings():
                warnings.filterwarnings("ignore", "Setting global torch default dtype")
                warnings.filterwarnings("ignore", "Consider passing 'precision")
                model, adapter = loaders[model_name](**load_kwargs)
        finally:
            torch.set_float32_matmul_precision(matmul_precision)
        model.eval()
        model.requires_grad_(False)
        return model, adapter

    def _data_formatter(self, x):
        """Turn ``[N, n_atoms, 3]`` positions into Orb's batched graph, with edge vectors differentiable in the positions.

        The graph is built by ``orb-models``' adapter from the detached
        positions, as ``ORBCalculator`` builds it (positions wrapped into a
        periodic cell, nearest neighbors within the model's radius up to its
        limit, periodic copies). The node positions are then replaced by
        ``x`` shifted by the same whole cell vectors as the wrapping, so that
        the model's edge vectors are computed from ``x``.
        """
        frames = []
        for row in x.detach().cpu().double().numpy():
            atoms = self._template.copy()
            atoms.positions = row
            frames.append(atoms)
        graph = self.adapter.from_ase_atoms_list(
            frames,
            device=self.device,
            output_dtype=self._model_dtype,
            graph_construction_dtype=self._model_dtype,
        )
        flat = x.reshape(-1, 3)
        wrapped = graph.node_features["positions"]
        graph.node_features["positions"] = flat + (wrapped - flat.detach())
        if not self._conservative:
            # A conservative model computes its edge vectors from the node
            # positions itself.
            vectors, _, _ = graph.compute_differentiable_edge_vectors(
                use_stress_displacement=False, use_rotation=False
            )
            graph.edge_features["vectors"] = vectors
        return graph
