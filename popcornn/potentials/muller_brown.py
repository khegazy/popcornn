"""The Müller-Brown potential, a two-dimensional analytic test surface."""

from __future__ import annotations

import torch

from .base_potential import BasePotential, PotentialOutput, register_potential


@register_potential("muller_brown")
class MullerBrown(BasePotential):
    r"""The Müller-Brown surface: three minima connected by two saddle points in two dimensions.

    The energy at a point :math:`(x, y)` is a sum of four Gaussian-like terms,

    .. math::

       E(x, y) = \sum_{k=1}^{4} A_k \exp\big[a_k (x - x_k)^2
       + b_k (x - x_k)(y - y_k) + c_k (y - y_k)^2\big],

    with :math:`A = (-200, -100, -170, 15)`, :math:`a = (-1, -1, -6.5, 0.7)`,
    :math:`b = (0, 0, 11, 0.6)`, :math:`c = (-10, -10, -6.5, 0.7)`,
    :math:`x_k = (1, 0, -0.5, -1)` and :math:`y_k = (0, 0.5, 1.5, 1)`. It is the classic
    benchmark for reaction-path methods; its curved minimum-energy path (MEP)
    makes a straight-line path a poor guess. Coordinates and energies are
    unitless. It is selected with ``name: muller_brown`` and takes no
    arguments besides ``images``, ``device`` and ``dtype``; the images are
    two-dimensional points, ``D = 2``. Forces come from autograd, so the
    positions passed to ``forward`` must require gradients.

    References
    ----------
    K. Müller and L. D. Brown, 1979, "Location of saddle points and minimum
    energy paths by a constrained simplex optimization procedure",
    *Theoretica Chimica Acta* 53, 75-93,
    `doi:10.1007/BF00547608 <https://doi.org/10.1007/BF00547608>`__.
    """

    def __init__(self, **kwargs) -> None:
        """Store the surface's parameters.

        Parameters
        ----------
        **kwargs
            ``images``, ``device`` and ``dtype``, passed to
            :class:`~popcornn.potentials.base_potential.BasePotential`.
        """
        super().__init__(**kwargs)
        self.A = torch.tensor(
            [-200, -100, -170, 15], dtype=self.dtype, device=self.device
        )
        self.a = torch.tensor([-1, -1, -6.5, 0.7], dtype=self.dtype, device=self.device)
        self.b = torch.tensor([0, 0, 11, 0.6], dtype=self.dtype, device=self.device)
        self.c = torch.tensor(
            [-10, -10, -6.5, 0.7], dtype=self.dtype, device=self.device
        )
        self.x0 = torch.tensor([1, 0, -0.5, -1], dtype=self.dtype, device=self.device)
        self.y0 = torch.tensor([0, 0.5, 1.5, 1], dtype=self.dtype, device=self.device)

    def forward(self, positions):
        """Evaluate the energy and force at each point.

        Parameters
        ----------
        positions : torch.Tensor
            Points of shape ``[N, 2]`` that require gradients. Only the first
            two columns are read.

        Returns
        -------
        PotentialOutput
            ``energies`` of shape ``[N, 1]`` and ``forces`` of shape
            ``[N, 2]``.
        """
        # The trailing None makes x and y [N, 1], so they broadcast against
        # the four terms' parameters to give [N, 4] before the sum.
        x, y = positions[:, 0, None], positions[:, 1, None]
        energies = torch.sum(
            self.A
            * torch.exp(
                self.a * (x - self.x0) ** 2
                + self.b * (x - self.x0) * (y - self.y0)
                + self.c * (y - self.y0) ** 2
            ),
            axis=-1,
            keepdim=True,
        )
        forces = self.calculate_conservative_forces(energies, positions)
        return PotentialOutput(energies=energies, forces=forces)
