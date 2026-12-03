"""The shared part of popcornn's three registration functions.

``register_integrand`` (path integrands), ``register_scheduler`` (schedulers)
and ``register_integration_envelope`` (integration envelopes) each make a
user-defined class or function usable by name in a config. They differ only in what they
accept; ``register`` does the rest.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import logging


def register(
    registry: dict,
    builtins: frozenset,
    name: str,
    value,
    *,
    valid: bool,
    expected: str,
    caller: str,
    kind: str,
    logger: logging.Logger,
    fold_case: bool = False,
) -> None:
    """Add ``value`` to ``registry`` under ``name``.

    Parameters
    ----------
    registry : dict
        The registry, from name to class or function.
    builtins : frozenset
        The built-in names, which cannot be replaced.
    name : str
        The name to register.
    value : type or callable
        What to register; it has a ``__name__``.
    valid : bool
        Whether ``value`` is of the kind the caller accepts.
    expected : str
        What ``value`` must be, for the error when it is not, for example
        ``"integrand_class must be a subclass of PathIntegrand"``.
    caller : str
        The public function's name, which starts every message.
    kind : str
        What the registry holds, for example ``"integrand"``.
    logger : logging.Logger
        The caller's logger, for the warning on replacing a user name.
    fold_case : bool, default False
        Store and look up the name in lower case (schedulers).

    Raises
    ------
    TypeError
        If ``name`` is not a str, or ``valid`` is False.
    ValueError
        If ``name`` is a built-in name.
    """
    if not isinstance(name, str):
        raise TypeError(f"{caller}: name must be a str; got {name!r}.")
    if not valid:
        raise TypeError(f"{caller}: {expected}; got {value!r}.")
    key = name.lower() if fold_case else name
    if key in builtins:
        raise ValueError(
            f"{caller}: {name!r} is a built-in {kind}'s name; choose another name."
        )
    if key in registry:
        logger.warning(
            f"{caller}: {name!r} named {registry[key].__name__}; "
            f"it now names {value.__name__}."
        )
    registry[key] = value
