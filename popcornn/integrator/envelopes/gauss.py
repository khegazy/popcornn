"""The ``"gauss"`` integration envelope."""

from __future__ import annotations

import math

import torch

from .base_envelope import register_envelope


@register_envelope("gauss")
def gauss_envelope(s, variance):
    r"""The ``"gauss"`` integration envelope, a Gaussian about the midpoint that is 0 at :math:`s = 0`.

    .. math::

       e(s) = \exp\!\big(-16 (1 - s)^2/\sigma\big) - (1 - s)\exp(-16/\sigma),

    with :math:`\sigma` the ``variance``. The linear term makes it 0 at :math:`s = 0`,
    and leaves a corner of size :math:`\exp(-16/\sigma)` at the midpoint.

    Parameters
    ----------
    s : torch.Tensor
        Values in [0, 1].
    variance : float
        :math:`\sigma > 0`, a width parameter, not the Gaussian's variance: the
        variance in :math:`s` is :math:`\sigma/32`, since
        :math:`\exp(-16 (1 - s)^2/\sigma) = \exp\!\big(-(1 - s)^2/(2 \sigma/32)\big)`.

    Returns
    -------
    torch.Tensor
        :math:`e(s)`, of the shape of ``s``.

    Raises
    ------
    ValueError
        If ``variance`` is not positive.
    """
    if variance <= 0:
        raise ValueError(
            f"integration_envelope.variance must be > 0; it is {variance}."
        )
    return torch.exp(-16 * (1 - s) ** 2 / variance) - (1 - s) * math.exp(-16 / variance)
