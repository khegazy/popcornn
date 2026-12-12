"""The shared part of popcornn's five registration functions.

``register_integrand`` (integrands), ``register_scheduler`` (schedulers),
``register_integration_envelope`` (integration envelopes),
``register_potential`` (potentials) and ``register_path`` (paths) each make a
user-defined class or function usable by name in a config. They differ only
in what they accept. This module holds what they share: the name must be a
str that is not a built-in name, and registering a user name again replaces
the earlier entry and logs a warning.

Potentials and paths also have built-ins that sit one per file in their
package. This module finds their names from the files
(``_builtin_names``), registers a built-in class when it is defined in the
file of its name (``_register`` with ``package``), and looks a name up,
importing a built-in's file on first use (``_lookup``). Users call the five
registration functions; this module has nothing to call directly.
"""

from __future__ import annotations

import importlib
import importlib.util
import pkgutil
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import logging


def _builtin_names(package: str, exclude: set[str]) -> frozenset[str]:
    """Return the names of the modules of ``package``, except ``exclude``: the built-in components that sit one per file.

    Parameters
    ----------
    package : str
        The dotted name of the package, for example ``"popcornn.paths"``.
        It must already be imported or being imported.
    exclude : set of str
        The modules that are not components, such as the base class's.

    Returns
    -------
    frozenset of str
        The module names, which are the config names of the built-ins:
        ``uma.py`` is ``"uma"``.
    """
    folders = importlib.util.find_spec(package).submodule_search_locations
    return frozenset(module.name for module in pkgutil.iter_modules(folders)) - exclude


def _lookup(
    registry: dict, builtins: frozenset, name: str, package: str, kind: str
) -> type:
    """Return the class registered under ``name`` (case-insensitive), importing its module first if it is a built-in not yet imported.

    Parameters
    ----------
    registry : dict
        The registry, from lower-case name to class.
    builtins : frozenset
        The built-in names, which are the modules of ``package``.
    name : str
        The name to look up.
    package : str
        The dotted name of the package whose modules are the built-ins.
    kind : str
        What the registry holds, ``"potential"`` or ``"path"``; the error
        names it, and the ``register_<kind>`` decorator and the user guide
        section ``Your own <kind>``.

    Raises
    ------
    ValueError
        If ``name`` is neither registered nor a built-in; the message lists
        the available names.
    """
    name = name.lower()
    if name not in registry and name in builtins:
        # The module's decorator registers the class. It is imported only now
        # because some built-ins need optional packages.
        importlib.import_module(f"{package}.{name}")
    if name not in registry:
        raise ValueError(
            f"Unknown {kind} {name!r}. Available: "
            f"{', '.join(sorted(registry.keys() | builtins))}. To use your own, "
            f"register it with @register_{kind} (see 'Your own {kind}' in the "
            "user guide)."
        )
    return registry[name]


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
    package: str | None = None,
) -> None:
    """Check ``name`` and ``value``, then add ``value`` to ``registry`` under ``name``.

    Replacing a name that a user registered earlier logs a warning.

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
    package : str, optional
        The package whose modules are the built-ins, for potentials and
        paths. A ``value`` defined in the module of that name,
        ``<package>.<name>``, is a built-in registering itself when its
        module is imported; it is stored without the built-in-name check and
        without the warning on replacement.

    Raises
    ------
    TypeError
        If ``name`` is not a str, or ``valid`` is False.
    ValueError
        If ``name`` is a built-in name and ``value`` is not that built-in's own.
    """
    if not isinstance(name, str):
        raise TypeError(f"{caller}: name must be a str; got {name!r}.")
    if not valid:
        raise TypeError(f"{caller}: {expected}; got {value!r}.")
    key = name.lower() if fold_case else name
    if package is not None and getattr(value, "__module__", None) == f"{package}.{key}":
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
