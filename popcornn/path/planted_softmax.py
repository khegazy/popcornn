"""An experimental neural-network path with a softmax hidden layer whose units are initialized to tile the path evenly."""

from __future__ import annotations

import torch
from torch import nn

from .base_path import BasePath, register_path
from .linear import Linear


@register_path("planted_softmax")
class PlantedSoftmax(BasePath):
    r"""An experimental neural-network path whose softmax hidden units start out evenly spaced along the path.

    The configuration at path parameter ``t`` is

    .. math::

       x(t) = x_\text{base}(t) + (1 - t)\, t \cdot
       \Big[W_\text{out}\, \mathrm{softmax}\big(\kappa\,(w\,z + b)\big)
       + b_\text{out}\Big], \qquad z = 2t - 1 \in [-1, 1],

    where the softmax runs over the :math:`M` = ``width`` hidden units, unit :math:`i`
    has input weight :math:`w_i` and bias :math:`b_i`, and :math:`W_\text{out}, b_\text{out}`
    are the weights and biases of the output layer. For large :math:`\kappa` the
    softmax gives nearly all the weight to the unit with the largest input
    :math:`w_i z + b_i`, so each unit controls the part of the path where it wins.

    What distinguishes this path is the initialization of the hidden layer.
    With PyTorch's default, :math:`w_i` and :math:`b_i` drawn independently from the
    uniform distribution on :math:`[-1, 1]`, typically only a handful of the lines
    :math:`w_i z + b_i` are ever the largest on :math:`[-1, 1]`, so most units never
    win. Here instead

    .. math::

       w_i = -1 + 2\,\frac{i - 1}{M - 1}, \qquad b_i = -\tfrac{1}{2} w_i^2,
       \qquad i = 1, \dots, M,

    which makes unit :math:`i` the largest on the interval of :math:`z` around :math:`w_i`
    that ends halfway to its neighbors, at :math:`z = (w_i + w_{i+1})/2`. Every
    unit therefore wins on its own interval, of length :math:`2/(M - 1)` (half that
    for the first and last units). The output layer keeps PyTorch's random
    initialization, and all weights are trained freely afterwards. The
    endpoints are fixed as in :class:`~popcornn.path.MLP`, and
    coordinates of fixed atoms follow the base path.

    It is selected with ``name: planted_softmax``; use ``mlp`` unless you are
    comparing representations.
    """

    def __init__(
        self,
        width: int = 128,
        kappa: float = 1.0,
        base: BasePath = None,
        **kwargs,
    ):
        r"""Build the network and set the hidden layer's initial weights.

        Parameters
        ----------
        width : int, default 128
            Number of hidden units :math:`M`.
        kappa : float, default 1.0
            Factor :math:`\kappa` multiplying the softmax's inputs. At 1 the
            weights are close to uniform across units at initialization; the
            training can sharpen them by growing :math:`w` and :math:`b`.
        base : BasePath or None, default None
            The path the correction is added to. If None, the straight line,
            :class:`~popcornn.path.Linear`.
        **kwargs
            ``images``, ``device`` and ``dtype``, passed to
            :class:`~popcornn.path.BasePath` (and to the
            default base path).
        """
        super().__init__(**kwargs)
        self.width = int(width)
        self.kappa = float(kappa)

        D_out = self.final_position.shape[-1]
        self.basis = nn.Linear(1, self.width, dtype=self.dtype, bias=True)
        self.out = nn.Linear(self.width, D_out, dtype=self.dtype, bias=True)

        # Put the units' (w, b) on the parabola b = -w^2 / 2 with w evenly
        # spaced in [-1, 1]. Every line z -> w_i z + b_i is then the largest
        # on some interval, and the crossovers between neighboring units are
        # evenly spaced in [-1, 1].
        with torch.no_grad():
            w = torch.linspace(-1.0, 1.0, self.width, dtype=self.dtype)
            self.basis.weight.copy_(w.view(self.width, 1))
            self.basis.bias.copy_(-0.5 * w * w)

        self.to(self.device)

        self.base = base if base is not None else Linear(**kwargs)

    def get_positions(self, time: torch.Tensor) -> torch.Tensor:
        """Compute the configuration at each value of the path parameter.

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
        # Rescale to z = 2t - 1 in [-1, 1], the range the planted crossovers
        # span.
        z = 2 * time - 1  # [N, 1] in [-1, 1]
        logits = self.basis(z)  # [N, width]
        if self.kappa != 1.0:
            logits = self.kappa * logits
        h = torch.softmax(logits, dim=-1)  # [N, width]
        # The factor (1 - time) * time fixes the endpoints, as in MLP.
        mlp_out = self.out(h) * (1 - time) * time
        # Fixed atoms get no correction and follow the base path.
        if self.fix_positions is not None:
            mlp_out[:, self.fix_positions] = 0.0
        base_out = self.base.get_positions(time)
        return base_out + mlp_out
