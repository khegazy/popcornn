"""The Wolfe-Quapp quartic surface, a two-dimensional analytic test potential."""

from __future__ import annotations

from .base_potential import BasePotential, PotentialOutput, register_potential


@register_potential("wolfe_schlegel")
class WolfeSchlegel(BasePotential):
    r"""The two-dimensional Wolfe-Quapp quartic surface, scaled by 10.

    The energy at a point :math:`(x, y)` is

    .. math::

       E(x, y) = 10\,\big(x^4 + y^4 - 2x^2 - 4y^2 + xy + 0.3\,x + 0.1\,y\big),

    ten times the surface of Quapp (2005), Eq. 11 (see References). It has
    three minima, three saddle points and one maximum near the origin, so a
    path between two minima can pass over different saddles; this makes it a
    test of whether a loss finds the lowest barrier. The minima used as
    endpoints in popcornn's examples and tests are near
    :math:`(1.1241, -1.4853)` and :math:`(-1.1741, 1.4771)`. Before this
    surface was corrected, popcornn used :math:`0.2\,x` in place of
    :math:`0.3\,x`, a surface whose stationary points lie up to about 0.035
    away. Coordinates and energies are unitless. It is selected with
    ``name: wolfe_schlegel`` and takes no arguments besides ``images``,
    ``device`` and ``dtype``; the images are two-dimensional points,
    ``D = 2``. Forces come from autograd, so the positions passed to
    ``forward`` must require gradients.

    References
    ----------
    W. Quapp, 2005, "A growing string method for the reaction pathway defined
    by a Newton trajectory", *J. Chem. Phys.* 122, 174106, Eq. 11,
    `doi:10.1063/1.1885467 <https://doi.org/10.1063/1.1885467>`__.
    """

    def __init__(self, **kwargs):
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
            Points of shape ``[N, 2]`` that require gradients.

        Returns
        -------
        PotentialOutput
            ``energies`` of shape ``[N, 1]`` and ``forces`` of shape
            ``[N, 2]``.
        """
        x = positions[:, 0]
        y = positions[:, 1]
        # Quapp (2005), Eq. 11, times 10.
        energies = 10 * (x**4 + y**4 - 2 * x**2 - 4 * y**2 + x * y + 0.3 * x + 0.1 * y)
        energies = energies.unsqueeze(-1)
        forces = self.calculate_conservative_forces(energies, positions)
        return PotentialOutput(energies=energies, forces=forces)
