"""An experimental path whose learned correction is built from normalized Gaussian bumps along the path."""

from __future__ import annotations

import math

import torch
from torch import nn

from .base_path import BasePath, register_path
from .linear import Linear


@register_path("soft_one_hot")
class SoftOneHot(BasePath):
    r"""An experimental path whose correction is a weighted sum of normalized Gaussian bumps with trainable centers and width.

    The configuration at path parameter ``t`` is

    .. math::

       x(t) = x_\text{base}(t) + (1 - t)\, t \cdot
       \big[W_\text{out}\, h(z) + b_\text{out}\big], \qquad z = 2t - 1,

    with the bumps

    .. math::

       h_i(z) = \frac{\exp\!\big(-(z - c_i)^2 / \tau\big)}
       {\sum_{j=1}^{n} \exp\!\big(-(z - c_j)^2 / \tau\big)},
       \qquad i = 1, \dots, n.

    The :math:`n` centers :math:`c_i` and the shared width parameter :math:`\tau` are
    trainable, as are the output layer's weights :math:`W_\text{out}` and biases
    :math:`b_\text{out}`. The bumps are normalized so that they sum to 1 at every
    ``t``. Because the logit of every bump is a downward parabola in :math:`z`, a
    bump can only move or change width; it cannot turn into a step or a
    bowl. The endpoints are fixed as in
    :class:`~popcornn.path.MLP`, and coordinates of fixed atoms
    follow the base path.

    At initialization the centers are evenly spaced, :math:`c_i` from -1 to 1 with
    spacing :math:`d = 2/(n - 1)`, and :math:`\tau` is set so that each Gaussian's
    standard deviation :math:`\sqrt{\tau/2}` is :math:`k\,d`. The width is stored as
    ``log_tau``, the logarithm of :math:`\tau`, so that it stays positive during
    training.

    It is selected with ``name: soft_one_hot``; use ``mlp`` unless you are
    comparing representations.

    Notes
    -----
    To train only the output layer and keep the bumps fixed, run this after
    construction::

        path.c.requires_grad_(False)
        path.log_tau.requires_grad_(False)
    """

    def __init__(
        self,
        n: int = 128,
        k: float = 1.0,
        base: BasePath = None,
        **kwargs,
    ):
        r"""Build the bumps and the output layer.

        Parameters
        ----------
        n : int, default 128
            Number of bumps, at least 2, since the spacing between the
            initial centers is :math:`2/(n - 1)`.
        k : float, default 1.0
            Initial standard deviation of each Gaussian in units of the
            spacing between centers. Larger values give broader, more
            overlapping bumps. It sets only the initial value; the width is
            trained.
        base : BasePath or None, default None
            The path the correction is added to. If None, the straight line,
            :class:`~popcornn.path.Linear`.
        **kwargs
            ``images``, ``device`` and ``dtype``, passed to
            :class:`~popcornn.path.BasePath` (and to the
            default base path).

        Raises
        ------
        ValueError
            If ``n`` is less than 2.
        """
        super().__init__(**kwargs)
        self.n = int(n)
        if self.n < 2:
            raise ValueError(
                f"SoftOneHot needs n >= 2 bumps, since the initial centers are "
                f"spaced 2 / (n - 1) apart; got n={n!r}."
            )
        self.k = float(k)

        D = self.final_position.shape[-1]
        # Center spacing d, and tau such that sqrt(tau / 2) = k * d.
        d = 2.0 / (self.n - 1)
        tau_init = 2.0 * (self.k * d) ** 2

        self.c = nn.Parameter(torch.linspace(-1, 1, self.n, dtype=self.dtype))
        self.log_tau = nn.Parameter(torch.tensor(math.log(tau_init), dtype=self.dtype))
        self.out = nn.Linear(self.n, D, dtype=self.dtype, bias=True)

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
        # The factor (1 - time) * time is zero at t = 0 and t = 1, so the
        # learned correction vanishes there and the path matches the reactant
        # and product exactly, whatever the weights.
        # The input is rescaled to z = 2t - 1 in [-1, 1], the range the
        # initial centers c_i = linspace(-1, 1, n) span.
        z = 2 * time - 1  # [N, 1] in [-1, 1]
        tau = self.log_tau.exp()
        # Broadcast subtraction: z [N, 1] - c [n] -> [N, n].
        logits = -((z - self.c) ** 2) / tau  # [N, n]
        h = torch.softmax(logits, dim=-1)  # [N, n]
        mlp_out = self.out(h) * (1 - time) * time  # [N, D]
        # Fixed atoms get no correction and follow the base path.
        if self.fix_positions is not None:
            mlp_out[:, self.fix_positions] = 0.0
        base_out = self.base.get_positions(time)
        return base_out + mlp_out
