"""A Wolfe-Quapp-type quartic surface, a two-dimensional analytic test potential."""

from __future__ import annotations

from .base_potential import BasePotential, PotentialOutput


class WolfeSchlegel(BasePotential):  # TODO: rename to Wolfe-Quapp potential
    r"""A two-dimensional quartic surface of the Wolfe-Quapp type.

    The energy at a point :math:`(x, y)` is

    .. math::

       E(x, y) = 10\,\big(x^4 + y^4 - 2x^2 - 4y^2 + xy + 0.2\,x + 0.1\,y\big).

    With these coefficients the surface has three minima, three saddle points
    and one maximum near the origin, so a path between two minima can pass
    over different saddles; this makes it a test of whether a loss finds the
    lowest barrier. The linear term :math:`0.2\,x` is not the published one: the
    developers give the coefficient of the surface in Quapp (2005) as 0.3,
    which has not been rechecked against the paper. With 0.3 the surface
    has the same three minima, three saddle points and one maximum, each
    moved by about 0.03 (a numerical check by the developers). Coordinates and energies are unitless. It is selected
    with ``name: wolfe_schlegel`` and takes no arguments besides ``images``,
    ``device`` and ``dtype``; the images are two-dimensional points,
    ``D = 2``. Forces come from autograd, so the positions passed to
    ``forward`` must require gradients.

    References
    ----------
    The Wolfe-Quapp surface is used as a test surface in W. Quapp, 2005, "A
    growing string method for the reaction pathway defined by a Newton
    trajectory", *J. Chem. Phys.* 122, 174106,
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
        energies = 10 * (
            x**4 + y**4 - 2 * x**2 - 4 * y**2 + x * y + 0.2 * x + 0.1 * y
        )  # TODO: it should be 0.3*x not 0.2*x, https://doi.org/10.1063/1.1885467
        energies = energies.unsqueeze(-1)
        forces = self.calculate_conservative_forces(energies, positions)
        return PotentialOutput(energies=energies, forces=forces)
