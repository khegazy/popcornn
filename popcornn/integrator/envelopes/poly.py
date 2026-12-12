"""The ``"poly"`` integration envelope."""

from __future__ import annotations

from .base_envelope import register_envelope


@register_envelope("poly")
def poly_envelope(s, order=1.0):
    """The ``"poly"`` integration envelope, :math:`e(s) = s^p` with ``order`` :math:`p > 0`.

    It has a corner at the midpoint of the integral (its slope at :math:`s = 1`
    is :math:`p`, and the weight is mirrored there), which costs the adaptive
    quadrature extra refinement.

    Parameters
    ----------
    s : torch.Tensor
        Values in [0, 1].
    order : float, default 1.0
        The power :math:`p`.

    Returns
    -------
    torch.Tensor
        :math:`e(s)`, of the shape of ``s``.

    Raises
    ------
    ValueError
        If ``order`` is not positive.
    """
    if order <= 0:
        raise ValueError(f"integration_envelope.order must be > 0; it is {order}.")
    return s**order
