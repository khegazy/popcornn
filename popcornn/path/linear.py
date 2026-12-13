"""The straight-line path from reactant to product."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .base_path import BasePath, register_path

if TYPE_CHECKING:
    import torch


@register_path("linear")
class Linear(BasePath):
    r"""The straight line from reactant to product, :math:`x(t) = x_0 + t\,(x_1 - x_0)`.

    Here :math:`x_0` is the reactant, :math:`x_1` the product and ``t`` the path
    parameter. The path has no trainable parameters, so it cannot be
    optimized: optimizing it, or giving it intermediate images to fit,
    raises ``ValueError``. It serves as the base that the neural-network
    paths add their learned correction to, and as a reference for
    evaluating the straight-line path on a potential; its energies and
    forces need no ``t`` that requires gradients. It is selected with
    ``name: linear``. See :ref:`linear <linear>`.
    """

    def __init__(self, **kwargs):
        """Store the reactant-to-product displacement.

        Parameters
        ----------
        **kwargs
            ``images``, ``device`` and ``dtype``, passed to
            :class:`~popcornn.path.BasePath`.
        """
        super().__init__(**kwargs)
        self._vec = self.final_position - self.initial_position

    def get_positions(self, time: torch.Tensor) -> torch.Tensor:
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
