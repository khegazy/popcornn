"""The input checks of the integration envelopes, which raise ``ValueError`` and return None otherwise.

Each function holds a check that would otherwise sit in the middle of the
function it protects; the callers import this module and call
``checks.<name>``.
"""

from __future__ import annotations

import inspect
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from .base_envelope import IntegrationEnvelope


def unknown_parameters(name: str, parameters: dict, defaults: dict) -> None:
    """Check that every parameter given is one the envelope function takes.

    Parameters
    ----------
    name : str
        The envelope's name.
    parameters : dict
        The parameters given.
    defaults : dict
        The function's parameters after ``s``, with their defaults.

    Raises
    ------
    ValueError
        If a parameter is not in ``defaults``.
    """
    for parameter in parameters:
        if parameter not in defaults:
            raise ValueError(
                f"The {name!r} integration envelope does not use {parameter}."
            )


def missing_parameters(name: str, values: dict) -> None:
    """Check that every parameter without a default was given.

    Parameters
    ----------
    name : str
        The envelope's name.
    values : dict
        Each parameter's value: the one given, or the function's default.

    Raises
    ------
    ValueError
        If a value is ``inspect.Parameter.empty``.
    """
    for parameter, value in values.items():
        if value is inspect.Parameter.empty:
            raise ValueError(f"The {name!r} integration envelope needs {parameter}.")


def scheduler_keys(name: str, schedulers: dict, settings: dict) -> None:
    """Check that every scheduler is for a parameter of the envelope.

    Parameters
    ----------
    name : str
        The envelope's name.
    schedulers : dict
        The schedulers by parameter name.
    settings : dict
        The envelope's scheduled parameters, ``strength`` and its own.

    Raises
    ------
    ValueError
        If a scheduler's key is not in ``settings``.
    """
    stray = set(schedulers) - set(settings)
    if stray:
        raise ValueError(
            f"integration_envelope.schedulers has keys {sorted(stray)}, which "
            f"are not parameters of the {name!r} envelope: {list(settings)}."
        )


def settings(envelope: IntegrationEnvelope) -> tuple[float, dict[str, float]]:
    """Check the current, possibly scheduled, values of an envelope and return them.

    Parameters
    ----------
    envelope : IntegrationEnvelope
        The envelope.

    Returns
    -------
    tuple of (float, dict)
        ``strength`` and the envelope's other parameters by name.

    Raises
    ------
    ValueError
        If ``strength`` is below 0, or the envelope rejects its parameters,
        does not return a tensor of the shape of ``s``, or is not 0 at
        s = 0 and 1 at s = 1 (to 1e-10).
    """
    parameters = {name: setting.value for name, setting in envelope.settings.items()}
    strength = parameters.pop("strength")
    if strength < 0:
        raise ValueError(
            f"integration_envelope.strength must be >= 0; it is {strength} "
            "(scheduled values included)."
        )
    # s = 0 and s = 1, of shape [N, 1] like the s of __call__, where an
    # envelope that returns another shape would broadcast w(t) L(t) to
    # [N, N].
    s = torch.tensor([[0.0], [1.0]], dtype=torch.float64)
    ends = envelope.function(s, **parameters)
    if not (
        isinstance(ends, torch.Tensor)
        and ends.shape == s.shape
        and torch.allclose(ends.to(s.dtype), s, rtol=0.0, atol=1e-10)
    ):
        raise ValueError(
            f"The {envelope.name!r} integration envelope must return a tensor of "
            f"the shape of s, 0 at s = 0 and 1 at s = 1; at s = {s.tolist()} "
            f"with {parameters} it gives {ends!r}."
        )
    return strength, parameters
