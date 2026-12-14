"""A flat potential intended for tests."""

from __future__ import annotations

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
            :class:`~popcornn.potential.BasePotential`.
        """
        super().__init__(**kwargs)
        self.scale = scale

    def forward(self, positions):
        """Return the constant energy and zero forces.

        Parameters
        ----------
        positions : torch.Tensor
            Configurations of shape ``[N, D]``; only their number, dtype,
            device and autograd graph are used (their values are multiplied by
            zero, so the outputs stay differentiable functions of them).

        Returns
        -------
        PotentialOutput
            ``energies`` of shape ``[N, 1]``, each equal to ``scale``, and
            ``forces`` of shape ``[N, D]``, all zero, with the dtype and
            device of ``positions``.
        """
        # Zero times the positions, so that the outputs stay attached to the
        # autograd graph, as popcornn requires of every potential.
        energies = self.scale + 0.0 * positions.sum(dim=1, keepdim=True)
        return PotentialOutput(energies=energies, forces=0.0 * positions)
