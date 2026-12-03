"""A flat potential intended for tests."""

from __future__ import annotations

import torch

from .base_potential import BasePotential, PotentialOutput


class Constant(BasePotential):
    """A flat potential, meant to return the energy ``scale`` and zero force everywhere.

    It is selected with ``name: constant``.

    Notes
    -----
    ``forward`` currently raises ``AttributeError``: it builds the zero
    forces from an attribute ``positions`` that the potential does not have,
    and it returns ``scale`` as a plain number rather than an ``[N, 1]``
    energy tensor. The potential cannot be used until this is fixed.
    """

    def __init__(self, scale=1.0, **kwargs):
        """Store the constant energy.

        Parameters
        ----------
        scale : float, default 1.0
            The energy returned at every configuration (unitless).
        **kwargs
            ``images``, ``device`` and ``dtype``, passed to
            [`BasePotential`][popcornn.potentials.base_potential.BasePotential].
        """
        super().__init__(**kwargs)
        self.scale = scale

    def forward(self, _positions):
        """Return the constant energy and zero forces (currently raises; see the class).

        Parameters
        ----------
        _positions : torch.Tensor
            Configurations of shape ``[N, D]``; not used.

        Returns
        -------
        PotentialOutput
            ``energies`` equal to ``scale`` and zero ``forces``.

        Raises
        ------
        AttributeError
            Always, because the potential has no ``positions`` attribute.
        """
        return PotentialOutput(
            energies=self.scale, forces=torch.zeros_like(self.positions)
        )
