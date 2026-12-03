"""The Schwefel function, an analytic test surface with many local minima."""

from __future__ import annotations

import torch

from .base_potential import BasePotential, PotentialOutput


class Schwefel(BasePotential):
    r"""The Schwefel function, a rugged analytic surface in any number of dimensions.

    For a point :math:`x` with :math:`D` coordinates, the energy is a sum of one term per
    coordinate,

    .. math::

       E(x) = \sum_{i=1}^{D} E_i, \qquad
       E_i = 418.9829\,D - x_i \sin\sqrt{|x_i|}.

    The usual form adds the constant :math:`418.9829\,D` once, so that the global
    minimum is near 0 (Schwefel 26 in A. Gavana's global optimization
    benchmarks, see References); here it is added in every one of the :math:`D`
    terms, which shifts every energy by the same constant and changes no
    force or barrier. The many local minima make it a stress test for path
    optimization. Coordinates and energies are unitless. It is selected with
    ``name: schwefel`` and takes no arguments besides ``images``, ``device``
    and ``dtype``. Because the energy is a sum of terms, it also returns the
    decomposed energies and forces (``K = D``), so it can be used with
    integrands that need them. Forces come from autograd, so the positions
    passed to ``forward`` must require gradients.

    References
    ----------
    A. Gavana, "Global Optimization Benchmarks", N-D test functions S,
    function Schwefel 26,
    `infinity77.net <http://infinity77.net/global_optimization/test_functions_nd_S.html>`__.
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
        """Evaluate the energy and force, in total and per coordinate.

        Parameters
        ----------
        positions : torch.Tensor
            Points of shape ``[N, D]`` that require gradients.

        Returns
        -------
        PotentialOutput
            ``energies`` ``[N, 1]``, ``energies_decomposed`` ``[N, D]``,
            ``forces`` ``[N, D]`` and ``forces_decomposed`` ``[N, D, D]``.
        """
        dim = positions.shape[-1]
        offset = 418.9829 * dim
        sinusiods = positions * torch.sin(torch.sqrt(torch.abs(positions)))
        energies_decomposed = offset - sinusiods
        energies = torch.sum(energies_decomposed, dim=-1, keepdim=True)
        forces = self.calculate_conservative_forces(energies, positions)
        forces_decomposed = self.calculate_conservative_forces_decomposed(
            energies_decomposed, positions
        )

        return PotentialOutput(
            energies=energies,
            energies_decomposed=energies_decomposed,
            forces=forces,
            forces_decomposed=forces_decomposed,
        )
