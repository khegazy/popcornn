"""The shared part of popcornn's registration and lookup of names.

``register_potential``, ``register_path``, ``register_loss``,
``register_envelope`` and ``register_scheduler`` (all decorators) each make a
user-defined class or function usable by name in a config. They differ only
in what they accept. This module holds what they share, one rule for all five
kinds. The name must be a str that is not a built-in name, and registering a
user name again replaces the earlier entry and logs a warning. Names are
case-insensitive: a registry stores each name in lower case, and ``_lookup``,
which the entry point of every kind calls (``get_potential``, ``get_path``,
``build_loss_terms``, ``IntegrationEnvelope`` and ``build_scheduler``), lowers
the name it is given and raises one error that lists the available names.

A registry's ``builtins`` is a dict from each built-in name to what defines
it: a module name, or a module and qualified class name. A built-in registers
itself with its own decorator when its module is imported, and nothing else
can take its name: not a user's class, and not another built-in. Potentials,
paths and envelopes sit one per file, so ``_builtin_names`` finds their names
from the files and gives module names. The losses and schedulers do not, so
``popcornn.loss`` and ``popcornn.optimization.scheduler`` fill
``BUILTIN_LOSSES`` and ``BUILTIN_SCHEDULERS`` from what their modules register,
with the module and qualified name of each class.
A built-in whose module is not imported yet is imported by ``_lookup`` when it
is first used, which matters for the potentials, because some need optional
packages. Users call the registration functions; this module has nothing to
call directly.

The module also holds the one check of configuration keys, ``_call_with_config``,
which every place that passes a config dict to a constructor calls: when the keys
do not fit the constructor, it raises a ``TypeError`` that names where in the
config the mistake is and what the valid keys are.
"""

from __future__ import annotations

import difflib
import importlib
import importlib.util
import inspect
import pkgutil
from collections.abc import Mapping
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import logging
    from collections.abc import Callable


def _builtin_names(package: str, exclude: set[str]) -> dict[str, str]:
    """Return the built-in components of ``package``, which sit one per file: each module's name, with its dotted module name.

    Parameters
    ----------
    package : str
        The dotted name of the package, for example ``"popcornn.path"``.
        It must already be imported or being imported.
    exclude : set of str
        The modules that are not components, such as the base class's.

    Returns
    -------
    dict of str to str
        The config name of each built-in, which is its module's name
        (``uma.py`` is ``"uma"``), and the dotted name of that module
        (``"popcornn.potential.uma"``).
    """
    folders = importlib.util.find_spec(package).submodule_search_locations
    return {
        module.name: f"{package}.{module.name}"
        for module in pkgutil.iter_modules(folders)
        if module.name not in exclude
    }


_KEYWORD_KINDS = (
    inspect.Parameter.POSITIONAL_OR_KEYWORD,
    inspect.Parameter.KEYWORD_ONLY,
)


def _accepted_keys(function) -> tuple[dict[str, inspect.Parameter], bool]:
    """Return the keyword parameters of ``function``, and whether they are all it accepts.

    For a class, a ``**kwargs`` in its ``__init__`` is followed up the chain of
    base classes, since popcornn's components pass theirs to
    ``super().__init__(**kwargs)``, so that a potential's keys are its own and
    ``BasePotential``'s. The second value is False when a ``**kwargs`` leads
    nowhere (a function, or a class whose chain ends at ``object``, such as
    ``IntegrationEnvelope``): then any key might be valid.
    """
    if not inspect.isclass(function):
        parameters = list(inspect.signature(function).parameters.values())
        return (
            {p.name: p for p in parameters if p.kind in _KEYWORD_KINDS},
            all(p.kind is not inspect.Parameter.VAR_KEYWORD for p in parameters),
        )
    keys: dict[str, inspect.Parameter] = {}
    closed = True  # a class with no __init__ at all takes no keys
    for base in function.__mro__:
        init = vars(base).get("__init__")
        if init is None or base is object:
            continue
        parameters = list(inspect.signature(init).parameters.values())[1:]  # no self
        for parameter in parameters:
            if parameter.kind in _KEYWORD_KINDS:
                keys.setdefault(parameter.name, parameter)
        closed = all(p.kind is not inspect.Parameter.VAR_KEYWORD for p in parameters)
        if closed:
            break
    return keys, closed


def _call_with_config(
    function,
    config,
    where: str,
    what: str | None = None,
    *,
    hidden=(),
    keys_from=None,
    **supplied,
):
    """Return ``function(**config, **supplied)``, with a clear ``TypeError`` if the config's keys do not fit ``function``.

    Every place that passes a config dict to a constructor calls it, so that
    a mistake in a config is reported in the config's terms: where it is, what
    the component is called, which key is wrong, and which keys are valid. The
    call is made first and the keys are examined only if it raised a
    ``TypeError``, so a valid config is never rejected here. A ``TypeError``
    raised inside the constructor's own code, whose message does not name one
    of the keys found wrong, is re-raised unchanged.

    Parameters
    ----------
    function : callable
        Usually a class, such as ``PathIntegrator``.
    config : Mapping
        The user's keys, for example ``integrator_params``. Anything else
        raises ``TypeError``.
    where : str
        Where the config sits in the user's configuration, for the message,
        for example ``"integrator_params"`` or
        ``"integrator_params.loss_kwargs.pvre"``.
    what : str, optional
        What the component is called in a config, for example
        ``"loss 'pvre'"``; None for a ``where`` that says it already.
    hidden : iterable of str, default ()
        Keys that ``function`` takes but the caller supplies itself, though
        they are inside ``config``: not listed as valid and not reported as
        missing. ``get_path`` hides ``images``, ``device`` and ``dtype``.
    keys_from : callable, optional
        The class that ``function`` builds from ``config``, when ``function``
        is ``get_path`` or ``get_potential``: its keys are listed as valid
        with those of ``function``. Only ``function``'s own keys are checked;
        the class's keys are checked by the call that ``function`` makes.
    **supplied
        Arguments the caller adds to ``config``. They are likewise not
        listed or reported as missing, and a key of ``config`` that is also
        one of them is reported as set by popcornn.

    Raises
    ------
    TypeError
        If ``config`` is not a mapping, or the call of ``function`` raised a
        ``TypeError`` because ``config`` has a key it does not take (with a
        suggestion when a valid key is close), lacks one it requires, or holds
        one of ``supplied``; the message names ``where`` and ``what``, the
        problems and the valid keys.
    """
    if not isinstance(config, Mapping):
        raise TypeError(f"{where} must be a dict of keys; got {config!r}.")
    try:
        return function(**config, **supplied)
    except TypeError as error:
        try:
            keys, closed = _accepted_keys(function)
            listed = (
                keys if keys_from is None else {**keys, **_accepted_keys(keys_from)[0]}
            )
        except ValueError:  # a partial whose positional arguments do not bind
            raise error from None
        skipped = {*hidden, *supplied}
        own = [name for name in keys if name not in skipped]
        shown = [name for name in listed if name not in skipped]
        problems = []  # (key, text)
        for key in config:
            if key in supplied:
                problems.append((key, f"the key {key!r} is set by popcornn; remove it"))
            elif key not in keys:
                close = difflib.get_close_matches(str(key), own, n=1)
                # Without a closed list of keys, a key that nothing close to it
                # explains may be one that the constructor takes from its own
                # **kwargs.
                if closed or close:
                    hint = f" (did you mean {close[0]!r}?)" if close else ""
                    problems.append((key, f"unknown key {key!r}{hint}"))
        missing = [
            name
            for name in own
            if keys[name].default is inspect.Parameter.empty and name not in config
        ]
        if missing:
            problems.append(
                (missing[0], f"missing required key(s) {', '.join(map(repr, missing))}")
            )
        # Only an error of the call itself, or one that names a key found wrong
        # (raised by a base class's constructor, below one that took another
        # key from its own **kwargs), is about the config. A TypeError raised
        # by the constructor's own code is not, even when a key that it takes
        # from its **kwargs looks unknown here. The error of a call that does
        # not bind has no frame below this one.
        if error.__traceback__.tb_next is not None and not any(
            f"'{key}'" in str(error) for key, _ in problems
        ):
            raise
        raise TypeError(
            f"{where}{f' ({what})' if what else ''}: "
            f"{'; '.join(text for _, text in problems)}. "
            f"Valid keys: {', '.join(shown) or 'none'}."
        ) from error


def _lookup(registry: dict, builtins: dict, name: str, kind: str):
    """Return what is registered under ``name`` (case-insensitive), importing its module first if it is a built-in not yet imported.

    Every kind of registry looks its names up with this function.

    Parameters
    ----------
    registry : dict
        The registry, from lower-case name to class or function.
    builtins : dict of str to str
        The built-in names, each with its module name; ``_lookup`` imports it.
    name : str
        The name to look up, in any case; the error shows it as given.
    kind : str
        What the registry holds, for example ``"potential"``; the error names
        it, the ``register_<kind>`` decorator and the user guide section
        ``Your own <kind>``.

    Raises
    ------
    ValueError
        If ``name`` is neither registered nor a built-in; the message lists
        the available names.
    """
    key = name.lower() if isinstance(name, str) else name
    if key not in registry and key in builtins:
        # The module's decorator registers the class. It is imported only now
        # because some built-ins need optional packages.
        importlib.import_module(builtins[key])
    if key not in registry:
        raise ValueError(
            f"Unknown {kind} {name!r}. Available: "
            f"{', '.join(sorted(registry.keys() | builtins.keys()))}. To use your own, "
            f"register it with @register_{kind} (see 'Your own {kind}' in the "
            "user guide)."
        )
    return registry[key]


def _register(
    registry: dict,
    builtins: dict[str, str],
    name: str,
    value,
    *,
    valid: bool,
    expected: str,
    caller: str,
    kind: str,
    logger: logging.Logger,
) -> None:
    """Check ``name`` and ``value``, then add ``value`` to ``registry`` under ``name``.

    Replacing a name that a user registered earlier logs a warning.

    Parameters
    ----------
    registry : dict
        The registry, from name to class or function.
    builtins : dict of str to str
        The built-in names, which cannot be replaced, each with what defines
        it: a module name (a ``value`` defined in that module is the built-in
        registering itself), or a module and qualified class name (only that
        class is). The built-in registering itself when its module is imported
        is stored without the built-in-name check and without the warning on
        replacement.
    name : str
        The name to register.
    value : type or callable
        What to register; it must have a ``__name__``, which the warning
        on replacement shows.
    valid : bool
        Whether ``value`` is of the kind the caller accepts.
    expected : str
        What ``value`` must be, for the error when it is not, for example
        ``"the decorated class must be a subclass of BaseLoss"``.
    caller : str
        The name of the calling registration function, which starts every
        message.
    kind : str
        What the registry holds, for example ``"loss"``.
    logger : logging.Logger
        The caller's logger, for the warning on replacing a user name.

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
    key = name.lower()
    # A built-in's entry is the module that defines it, or that module and the
    # class's qualified name; the second form tells apart the built-ins of one
    # module.
    module = getattr(value, "__module__", None)
    home = builtins.get(key)
    if home is not None and home in (
        module,
        f"{module}.{getattr(value, '__qualname__', None)}",
    ):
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


def _register_by_decorator(
    name: str,
    *,
    kind: str,
    registry: dict,
    builtins: dict[str, str],
    logger: logging.Logger,
    base: type | None = None,
    valid: Callable[[object], bool] | None = None,
    expected: str | None = None,
    overrides: tuple[str, ...] = (),
    keywords: tuple[str, ...] = (),
) -> Callable:
    """Return the decorator that registers a class or function under ``name``, for ``register_<kind>``.

    The decorator checks the value, adds it to ``registry`` with ``_register``
    and returns it unchanged. The value must be a subclass of ``base`` or, for
    a kind that is not a class, satisfy ``valid``. A subclass of ``base`` must
    also define the methods of ``overrides`` and accept the ``keywords`` in its
    constructor, so that a mistake in a class a user writes is reported where
    the class is registered.

    Parameters
    ----------
    name : str
        The name to register, as the caller was given it.
    kind : str
        What the registry holds, ``"potential"`` for example; the caller is
        ``register_<kind>``, which starts every message.
    registry : dict
        The registry, from name to class or function.
    builtins : dict of str to str
        The built-in names, each with its module name, or module and
        qualified class name.
    logger : logging.Logger
        The caller's logger, for the warning on replacing a user name.
    base : type, optional
        The base class that the decorated class must subclass; the error
        names it. Give it, or ``valid`` and ``expected``.
    valid : callable, optional
        Returns whether the decorated value is of the kind the caller
        accepts, when that is not a subclass of one class.
    expected : str, optional
        What the value must be, for the error when ``valid`` returns False.
    overrides : tuple of str, default ()
        The methods that a subclass of ``base`` must define itself, because
        the one it inherits from ``base`` is a placeholder.
    keywords : tuple of str, default ()
        The keyword arguments that a subclass of ``base`` must accept in its
        constructor, which are the ones the caller's entry point passes.

    Raises
    ------
    TypeError
        If ``name`` is a class or function, which is the decorator written
        without its name, ``@register_<kind>``. ``name`` that is not a str,
        a value that is not valid, a subclass that does not define a method of
        ``overrides`` and a subclass whose constructor does not accept the
        ``keywords`` raise when the decorator is applied.
    ValueError
        If neither ``base`` nor both ``valid`` and ``expected`` are given.
    """
    if base is not None:
        expected = f"the decorated class must be a subclass of {base.__name__}"
    elif valid is None or expected is None:
        raise ValueError("Give base, or both valid and expected.")
    caller = f"register_{kind}"
    if callable(name):
        raise TypeError(
            f"{caller}: give the {kind}'s name, @{caller}('name'); got {name!r}."
        )

    def decorator(value):
        is_valid = (
            isinstance(value, type) and issubclass(value, base)
            if base is not None
            else valid(value)
        )
        if is_valid and base is not None:
            for method in overrides:
                if getattr(value, method) is getattr(base, method):
                    raise TypeError(
                        f"{caller}: {value.__name__} must define {method}; the "
                        f"one it inherits from {base.__name__} is a placeholder."
                    )
            try:
                inspect.signature(value).bind_partial(**dict.fromkeys(keywords))
            except TypeError as error:
                raise TypeError(
                    f"{caller}: the constructor of {value.__name__} must accept "
                    f"the keywords {', '.join(keywords)} (for example, a **kwargs "
                    f"parameter passed to super().__init__(**kwargs)) ({error})."
                ) from error
        _register(
            registry,
            builtins,
            name,
            value,
            valid=is_valid,
            expected=expected,
            caller=caller,
            kind=kind,
            logger=logger,
        )
        return value

    return decorator
