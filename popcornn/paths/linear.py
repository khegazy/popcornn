"""The straight-line path from reactant to product."""

from __future__ import annotations

from .base_path import BasePath


class LinearPath(BasePath):
    r"""The straight line from reactant to product, $x(t) = x_0 + t\,(x_1 - x_0)$.

    Here $x_0$ is the reactant, $x_1$ the product and ``t`` the path
    parameter. The path has no trainable parameters, so it cannot be
    optimized, and it ignores intermediate images; giving it intermediate
    images, or optimizing it, fails because the optimizer gets an empty
    parameter list. It serves as the base that the neural-network paths add
    their learned correction to, and as a reference for evaluating the
    straight-line path on a potential. It is selected with ``name: linear``.
    See [linear][linear].
    """

    def __init__(self, **kwargs):
        """Store the reactant-to-product displacement.

        Parameters
        ----------
        **kwargs
            ``images``, ``device`` and ``dtype``, passed to
            [`BasePath`][popcornn.paths.base_path.BasePath].
        """
        super().__init__(**kwargs)
        self._vec = self.final_position - self.initial_position

    def get_positions(self, time: float):
        """Compute the configuration on the straight line at each value of the path parameter.

        Parameters
        ----------
        time : torch.Tensor
            Values of the path parameter ``t`` in ``[0, 1]``, shape
            ``[N, 1]``.

        Returns
        -------
        torch.Tensor
            Configurations of shape ``[N, D]``.
        """
        return self.initial_position + time * self._vec
