"""The ``"sine"`` integration envelope."""

from __future__ import annotations

import torch

from .base_envelope import register_envelope


@register_envelope("sine")
def sine_envelope(s):
    r"""The ``"sine"`` integration envelope, :math:`e(s) = (1 - \cos \pi s)/2`.

    Smooth at the midpoint of the integral, where its slope is zero at
    :math:`s = 1`.

    Parameters
    ----------
    s : torch.Tensor
        Values in [0, 1].

    Returns
    -------
    torch.Tensor
        :math:`e(s)`, of the shape of ``s``.
    """
    return (1 - torch.cos(torch.pi * s)) / 2
