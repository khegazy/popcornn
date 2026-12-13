"""The neural-network path, popcornn's default path representation, and the activation functions it can use."""

from __future__ import annotations

import torch
from torch import nn

from .base_path import BasePath, register_path
from .linear import Linear

# _SharpActivation needs to know whether an activation saturates. A bounded
# activation (one that levels off at a constant for large |z|) is sharpened
# as σ(κz), which keeps its plateau values. An unbounded one that grows like
# z for large z is sharpened as σ(κz)/κ, which keeps that slope of 1.
_BOUNDED_ACTIVATION_TYPES = (
    nn.Tanh,
    nn.Sigmoid,
    nn.Hardtanh,
    nn.Softsign,
    nn.Threshold,
    nn.Hardsigmoid,
)


class _TemperedSoftmax(nn.Module):
    r"""Softmax over the hidden units with a temperature factor, :math:`h = \mathrm{softmax}(\tau z)`.

    The outputs at each point sum to 1. The larger ``tau``, the more the
    unit with the largest input dominates, so that each unit is active only
    on its own range of the path parameter. No path in popcornn uses this
    class: ``MLP(activation="softmax")`` uses ``_SquaredSoftmax``.
    """

    def __init__(self, tau: float = 1.0):
        """Store the temperature factor.

        Parameters
        ----------
        tau : float, default 1.0
            Factor multiplying the inputs before the softmax.
        """
        super().__init__()
        self.tau = float(tau)

    def forward(self, z):
        """Apply the softmax along the last dimension of ``z``."""
        if self.tau == 1.0:
            return torch.softmax(z, dim=-1)
        return torch.softmax(self.tau * z, dim=-1)

    def extra_repr(self):
        """Show ``tau`` when the module is printed."""
        return f"tau={self.tau}"


class _SquaredSoftmax(nn.Module):
    r"""Softmax of the negative squared inputs over the hidden units, :math:`h = \mathrm{softmax}(-\tau z^2)`.

    This is the activation of ``MLP(activation="softmax")``. The outputs
    at each point sum to 1, and the unit whose input is closest to zero gets
    the largest weight. Since each hidden unit's input is a linear function
    of the path parameter, each unit is strongest near the ``t`` where its
    input crosses zero, so the units act as bumps placed along the path. The
    larger ``tau``, the narrower the bumps.
    """

    def __init__(self, tau: float = 1.0):
        """Store the sharpness factor.

        Parameters
        ----------
        tau : float, default 1.0
            Factor multiplying the squared inputs; larger values give
            narrower bumps.
        """
        super().__init__()
        self.tau = float(tau)

    def forward(self, z):
        """Apply the activation along the last dimension of ``z``."""
        if self.tau == 1.0:
            return torch.softmax(-(z**2), dim=-1)
        return torch.softmax(-self.tau * z**2, dim=-1)

    def extra_repr(self):
        """Show ``tau`` when the module is printed."""
        return f"tau={self.tau}"


class _SharpActivation(nn.Module):
    r"""A sharpened version of an activation function :math:`\sigma`, with the same behavior far from zero.

    The sharpening factor :math:`\kappa` narrows the range of inputs over which the
    activation changes shape, to about :math:`1/\kappa` of its original width,
    which lets the network represent sharper features along the path. The
    form depends on whether :math:`\sigma` levels off for large inputs:

    - bounded :math:`\sigma` (tanh, sigmoid, ...): :math:`\sigma(\kappa z)`, which keeps
      the plateau values;
    - unbounded :math:`\sigma` that grows like :math:`z` for large :math:`z` (GELU, SiLU,
      ReLU, Softplus, ...): :math:`\sigma(\kappa z)/\kappa`, which keeps that
      slope.

    The weights and their initialization are unchanged.
    ``MLP(kappa=...)`` uses this class when ``kappa`` is not 1.
    """

    def __init__(
        self, base_activation: nn.Module, kappa: float, bounded: bool | None = None
    ):
        r"""Wrap an activation.

        Parameters
        ----------
        base_activation : torch.nn.Module
            The activation :math:`\sigma` to sharpen, for example ``nn.GELU()``.
        kappa : float
            Sharpening factor :math:`\kappa`; 1 leaves :math:`\sigma` unchanged.
        bounded : bool or None, default None
            Which form to use. If None, it is True when ``base_activation``
            is one of ``Tanh``, ``Sigmoid``, ``Hardtanh``, ``Softsign``,
            ``Threshold`` or ``Hardsigmoid``, and False otherwise.
        """
        super().__init__()
        self.base = base_activation
        self.kappa = float(kappa)
        if bounded is None:
            bounded = isinstance(base_activation, _BOUNDED_ACTIVATION_TYPES)
        self.bounded = bool(bounded)

    def forward(self, z):
        """Apply the sharpened activation elementwise."""
        if self.kappa == 1.0:
            return self.base(z)
        if self.bounded:
            return self.base(self.kappa * z)
        return self.base(self.kappa * z) / self.kappa

    def extra_repr(self):
        """Show ``kappa`` and ``bounded`` when the module is printed."""
        return f"kappa={self.kappa}, bounded={self.bounded}"


@register_path("mlp")
class MLP(BasePath):
    r"""The neural-network path: a straight line plus a learned correction that vanishes at both ends.

    The configuration at path parameter ``t`` is

    .. math::

       x(t) = x_\text{base}(t) + (1 - t)\, t \cdot \text{MLP}(2t - 1;\, \theta),

    where :math:`x_\text{base}` is the straight line from reactant to product and
    MLP is a small fully connected neural network (multi-layer perceptron)
    with trainable parameters :math:`\theta`, one input and ``D`` outputs. The
    factor :math:`(1 - t)\,t` is zero at ``t = 0`` and ``t = 1``, so the path
    starts at the reactant and ends at the product whatever the network
    outputs. The network's input is rescaled from ``[0, 1]`` to ``[-1, 1]``
    so that it is centered on the midpoint of the path. Coordinates of fixed
    atoms get no correction, so they follow the straight line.

    This is popcornn's standard representation, used by the example
    configurations, and is selected with ``name: mlp``. See
    :ref:`the mlp path <mlp-default>`.

    References
    ----------
    Hegazy et al., 2026, "Neural Network Path Optimization for Finding
    Transition States on a Machine Learned Potential",
    `arXiv:2611.22272 <https://arxiv.org/abs/2611.22272>`__, Eq. 2.
    """

    def __init__(
        self,
        width: int = 128,
        depth: int = 2,
        activation: str = "gelu",
        kappa: float = 1.0,
        base: BasePath = None,
        **kwargs,
    ):
        r"""Build the network.

        Parameters
        ----------
        width : int, default 128
            Number of units in each hidden layer. With the default depth and
            activation, a width of 128 makes the smallest singular value of
            the path Jacobian (the derivative of the midpoint configuration
            with respect to the network's parameters, over the coordinates of
            the free atoms) close to 1 for a newly initialized network,
            whatever the system; the recipe for the
            convergence threshold assumes this value. The calibration holds
            only for ``depth=2``, ``activation="gelu"`` and ``kappa=1``:
            changing any of these four settings changes that singular value
            (to 0.46 with ``depth=3``, for example), so recompute it and
            rederive the threshold; see
            :ref:`settings other than the defaults <sigma-min-other-settings>`.
        depth : int, default 2
            Number of linear layers. The default, 2, is one hidden layer:
            ``Linear(1, width)``, the activation, ``Linear(width, D)``.
        activation : str, default "gelu"
            The activation between the linear layers: the name of an
            elementwise activation class in ``torch.nn.modules.activation``
            (``"gelu"``, ``"tanh"``, ``"silu"``, ...), case-insensitive. The
            special value
            ``"softmax"`` uses a softmax over the hidden units,
            :math:`h = \mathrm{softmax}(-\kappa z^2)`, and needs ``depth=2``.
        kappa : float, default 1.0
            Sharpness of the activation. For an ordinary activation, a value
            other than 1 narrows its transition region by a factor ``1/kappa``. In the developers'
            tests, ``kappa = 10`` with GELU helped on reactions where the
            default stalled, and ``kappa`` of 100 or more made the
            optimization unstable. Any value other than 1 changes the
            calibration of the convergence threshold (see ``width``). For ``"softmax"`` it is the factor
            :math:`\kappa` in the formula above: 1 gives nearly uniform weights,
            about 10 or more gives each hidden unit its own range of ``t``.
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
            If ``activation="softmax"`` and ``depth`` is not 2, or
            ``activation`` is not one of the names above.
        """
        super().__init__(**kwargs)

        if activation.lower() == "softmax":
            # Special case: a normalized basis of bumps along the path, with
            # kappa used as the softmax's sharpness. See _SquaredSoftmax.
            if depth != 2:
                raise ValueError(
                    f"activation='softmax' requires depth=2 (softmax in interior "
                    f"layers loses the partition-of-unity geometry); got depth={depth}"
                )
            self.activation = _SquaredSoftmax(tau=kappa)
        else:
            # The elementwise activations: the classes left out need
            # constructor arguments, mix the hidden units, hold their own
            # float32 weights (PReLU) or are random while training (RReLU).
            activation_dict = {
                name.lower(): getattr(nn, name)
                for name in nn.modules.activation.__all__
                if name
                not in (
                    "Threshold",
                    "GLU",
                    "PReLU",
                    "RReLU",
                    "MultiheadAttention",
                    "Softmin",
                    "Softmax",
                    "Softmax2d",
                    "LogSoftmax",
                )
            }
            if activation.lower() not in activation_dict:
                raise ValueError(
                    f"Unknown activation {activation!r}; choose 'softmax' or one "
                    f"of {sorted(activation_dict)}."
                )
            base_activation = activation_dict[activation.lower()]()
            if kappa != 1.0:
                self.activation = _SharpActivation(base_activation, kappa)
            else:
                self.activation = base_activation
        self.kappa = float(kappa)
        # Layer sizes: one input (the rescaled t), depth - 1 hidden layers of
        # `width` units, and D outputs. The size does not depend on the system
        # except for the output layer.
        input_sizes = [1] + [width] * (depth - 1)
        output_sizes = [*input_sizes[1:], self.final_position.shape[-1]]
        # Linear layers at even positions, the (shared) activation module
        # between them.
        self.mlp = nn.Sequential(
            *(
                nn.Linear(
                    input_sizes[i // 2],
                    output_sizes[i // 2],
                    dtype=self.dtype,
                    bias=True,
                )
                if i % 2 == 0
                else self.activation
                for i in range(depth * 2 - 1)
            )
        )
        self.mlp.to(self.device)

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
        # and product exactly, whatever the network's weights.
        # The network's input is rescaled to t' = 2t - 1 in [-1, 1], so at the
        # midpoint t = 0.5 each first-layer unit's input is just its bias.
        out = self.mlp(2 * time - 1) * (1 - time) * time
        # Fixed atoms get no correction and follow the base path.
        if self.fix_positions is not None:
            out[:, self.fix_positions] = 0.0
        base_out = self.base.get_positions(time)
        return base_out + out


# class ResNetLayer(nn.Module):
#     def __init__(
#         self,
#         output_size: int,
#         n_embed: int,
#         activation: str = "selu",
#     ):
#         super().__init__()
#         self.activation = activation_dict[activation]
#         self.layer = nn.Sequential(
#             nn.Linear(output_size, output_size * n_embed, dtype=torch.float64, bias=True),
#             self.activation,
#             nn.Linear(output_size * n_embed, output_size, dtype=torch.float64, bias=True),
#         )
#         # self.layer = SwiGLU(output_size, output_size)

#     def forward(self, x):
#         return x + self.layer(x)

# class SwiGLU(nn.Module):
#     def __init__(self, in_features, out_features):
#         super().__init__()
#         self.fc1 = nn.Linear(in_features, out_features)
#         self.fc2 = nn.Linear(in_features, out_features)
#         self.activation = nn.SiLU()

#     def forward(self, x):
#         return self.fc1(x) * self.activation(self.fc2(x))
