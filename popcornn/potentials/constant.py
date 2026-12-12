"""A flat potential intended for tests."""

from __future__ import annotations

import torch

from .base_potential import BasePotential, PotentialOutput, register_potential


@register_potential("constant")
class Constant(BasePotential):
    """A flat potential: the energy ``scale`` and zero force everywhere.

    It is selected with ``name: constant``, takes bare coordinates of any
    dimension, and is unitless. Every path has the same energy on it, so it
    checks the machinery, not a reaction.
    """

    def __init__(self, scale=1.0, **kwargs):
        """Store the constant energy.

        Parameters
        ----------
        scale : float, default 1.0
            The energy returned at every configuration (unitless).
        **kwargs
            ``images``, ``device`` and ``dtype``, passed to
            :class:`~popcornn.potentials.base_potential.BasePotential`.
        """
        super().__init__(**kwargs)
        self.scale = scale

    def forward(self, positions):
        """Return the constant energy and zero forces.

        Parameters
        ----------
        positions : torch.Tensor
            Configurations of shape ``[N, D]``; only their number, dtype and
            device are used.

        Returns
        -------
        PotentialOutput
            ``energies`` of shape ``[N, 1]``, each equal to ``scale``, and
            ``forces`` of shape ``[N, D]``, all zero, with the dtype and
            device of ``positions``.
        """
        energies = torch.full(
            (positions.shape[0], 1),
            self.scale,
            dtype=positions.dtype,
            device=positions.device,
        )
        return PotentialOutput(energies=energies, forces=torch.zeros_like(positions))
