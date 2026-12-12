"""The sphere function, a quadratic bowl used as an analytic test surface."""

from __future__ import annotations

import torch

from .base_potential import BasePotential, PotentialOutput, register_potential


@register_potential("sphere")
class Sphere(BasePotential):
    r"""A quadratic bowl, :math:`E(x) = \sum_i x_i^2`, in any number of dimensions.

    It has a single minimum at the origin and no saddle point, so it is a
    simple check of the optimization machinery rather than a reaction model.
    Coordinates and energies are unitless. It is selected with
    ``name: sphere`` and takes no arguments besides ``images``, ``device`` and
    ``dtype``. Forces come from autograd, so the positions passed to
    ``forward`` must require gradients.
    """

    def __init__(self, **kwargs) -> None:
        """Build the surface; it has no parameters of its own.

        Parameters
        ----------
        **kwargs
            ``images``, ``device`` and ``dtype``, passed to
            :class:`~popcornn.potentials.base_potential.BasePotential`.
        """
        super().__init__(**kwargs)

    def forward(self, positions):
        """Evaluate the energy and force at each point.

        Parameters
        ----------
        positions : torch.Tensor
            Points of shape ``[N, D]`` that require gradients.

        Returns
        -------
        PotentialOutput
            ``energies`` of shape ``[N, 1]`` and ``forces`` of shape
            ``[N, D]``.
        """
        energies = torch.sum(positions**2, axis=-1, keepdim=True)
        forces = self.calculate_conservative_forces(energies, positions)
        return PotentialOutput(energies=energies, forces=forces)
