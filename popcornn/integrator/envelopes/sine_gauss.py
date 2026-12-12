"""The ``"sine_gauss"`` integration envelope."""

from __future__ import annotations

from .base_envelope import register_envelope
from .gauss import gauss_envelope
from .sine import sine_envelope


@register_envelope("sine_gauss")
def sine_gauss_envelope(s, variance):
    """The ``"sine_gauss"`` integration envelope, ``sine_envelope`` times ``gauss_envelope``.

    Parameters
    ----------
    s : torch.Tensor
        Values in [0, 1].
    variance : float
        The ``variance`` of ``gauss_envelope``, > 0.

    Returns
    -------
    torch.Tensor
        :math:`e(s)`, of the shape of ``s``.

    Raises
    ------
    ValueError
        If ``variance`` is not positive.
    """
    return sine_envelope(s) * gauss_envelope(s, variance)
