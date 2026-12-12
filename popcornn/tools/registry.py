"""The shared part of popcornn's four registration functions.

``register_integrand`` (integrands), ``register_scheduler`` (schedulers),
``register_integration_envelope`` (integration envelopes) and
``register_potential`` (potentials) each make a user-defined class or
function usable by name in a config. They differ only in what they accept.
This module holds what they share: the name must be a str that is not a
built-in name, and registering a user name again replaces the earlier entry
and logs a warning. A built-in registers itself through the same function
when its module is first imported: a value defined in popcornn's own package
under a name that is not registered yet skips those two checks. Users call
the four functions; this module has nothing to call directly.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import logging


def _register(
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
    """Check ``name`` and ``value``, then add ``value`` to ``registry`` under ``name``.

    Replacing a name that a user registered earlier logs a warning. A
    ``value`` defined in popcornn's own package, under a name that is not
    registered yet, is a built-in registering itself on the first import of
    its module (for example ``@register_potential("uma")`` above
    ``UMAPotential``), so it is stored without the built-in-name check. Every
    other call, including a popcornn value under a built-in name already
    registered or under a user's name, goes through both checks.

    Parameters
    ----------
    registry : dict
        The registry, from name to class or function.
    builtins : frozenset
        The built-in names, which cannot be replaced.
    name : str
        The name to register.
    value : type or callable
        What to register; it must have a ``__name__``, which the warning
        on replacement shows.
    valid : bool
        Whether ``value`` is of the kind the caller accepts.
    expected : str
        What ``value`` must be, for the error when it is not, for example
        ``"integrand_class must be a subclass of PathIntegrand"``.
    caller : str
        The name of the calling registration function, which starts every
        message.
    kind : str
        What the registry holds, for example ``"integrand"``.
    logger : logging.Logger
        The caller's logger, for the warning on replacing a user name.
    fold_case : bool, default False
        Store and look up the name in lower case, as for schedulers, whose
        names are matched case-insensitively.

    Raises
    ------
    TypeError
        If ``name`` is not a str, or ``valid`` is False.
    ValueError
        If ``name`` is a built-in name, unless ``value`` is defined in
        popcornn's own package and ``name`` is not registered yet (a
        built-in registering itself).
    """
    if not isinstance(name, str):
        raise TypeError(f"{caller}: name must be a str; got {name!r}.")
    if not valid:
        raise TypeError(f"{caller}: {expected}; got {value!r}.")
    key = name.lower() if fold_case else name
    if key not in registry and value.__module__.split(".")[0] == "popcornn":
        registry[key] = value
        return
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
