"""The input checks of the tools package, which raise or log a warning and return None.

Each function holds a check that would otherwise sit in the middle of the
function it protects; the callers import this module and call
``checks.<name>``. A function that logs takes the caller's ``logger``, so that
the record keeps the name of the module that logs it.
"""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import logging
    import types


def unknown_name(
    registry: dict, builtins: dict, key: str, name: str, kind: str
) -> None:
    """Check that ``key`` is registered, naming the available names if not.

    Parameters
    ----------
    registry : dict
        The registry, from lower-case name to class or function.
    builtins : dict of str to str
        The built-in names, each with its module name.
    key : str
        The lower-cased name looked up.
    name : str
        The name as given, shown in the message.
    kind : str
        What the registry holds, for example ``"potential"``.

    Raises
    ------
    ValueError
        If ``key`` is not in ``registry``.
    """
    if key not in registry:
        raise ValueError(
            f"Unknown {kind} {name!r}. Available: "
            f"{', '.join(sorted(registry.keys() | builtins.keys()))}. To use your own, "
            f"register it with @register_{kind} (see 'Your own {kind}' in the "
            "user guide)."
        )


def replaced_name(
    logger: logging.Logger,
    registry: dict,
    key: str,
    caller: str,
    name: str,
    value: object,
) -> None:
    """Log a warning if registering ``value`` replaces what ``key`` already names.

    Parameters
    ----------
    logger : logging.Logger
        The caller's logger.
    registry : dict
        The registry, from lower-case name to class or function.
    key : str
        The lower-cased name being registered.
    caller : str
        The name of the registration function, which starts the message.
    name : str
        The name as given.
    value : type or callable
        What is being registered.
    """
    if key in registry:
        logger.warning(
            f"{caller}: {name!r} named {registry[key].__name__}; "
            f"it now names {value.__name__}."
        )


def decorated_class(
    caller: str,
    value: type,
    base: type,
    overrides: tuple[str, ...],
    keywords: tuple[str, ...],
) -> None:
    """Check that a registered class defines the methods it must and accepts the constructor keywords.

    Parameters
    ----------
    caller : str
        The name of the registration function, which starts every message.
    value : type
        The decorated class, a subclass of ``base``.
    base : type
        The base class.
    overrides : tuple of str
        The methods that ``value`` must define itself, because the one it
        inherits from ``base`` is a placeholder.
    keywords : tuple of str
        The keyword arguments that ``value``'s constructor must accept.

    Raises
    ------
    TypeError
        If ``value`` does not define a method of ``overrides``, or its
        constructor does not accept the ``keywords``.
    """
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


def neighbor_cutoff(cutoff: float | None) -> None:
    """Check that a periodic neighbor list has a cutoff.

    Parameters
    ----------
    cutoff : float or None
        The cutoff distance.

    Raises
    ------
    ValueError
        If ``cutoff`` is None.
    """
    if cutoff is None:
        raise ValueError(
            "A periodic neighbor list needs a cutoff: with periodic boundary "
            "conditions every atom has infinitely many periodic copies, so "
            "there is no finite sum over all pairs. Set the potential's cutoff."
        )


def shadowed_module(source: str, path: Path, imported: types.ModuleType) -> None:
    """Check that a file does not share its module name with a module imported from another file.

    The same file again is already imported, which registered its
    components; another file with this name would replace it.

    Parameters
    ----------
    source : str
        The file as the user gave it, shown in the message.
    path : pathlib.Path
        The file.
    imported : types.ModuleType
        The module already in ``sys.modules`` under the file's name.

    Raises
    ------
    ImportError
        If ``imported`` does not come from ``path``.
    """
    if Path(getattr(imported, "__file__", None) or "").resolve() != path.resolve():
        raise ImportError(
            f"--import {source!r}: a module named {path.stem!r} is "
            "already imported from another file; rename the file."
        )


def image_count(raw_images: object) -> None:
    """Check that there are at least two images.

    Parameters
    ----------
    raw_images : sequence
        The images given.

    Raises
    ------
    ValueError
        If fewer than two are given.
    """
    if len(raw_images) < 2:
        raise ValueError(
            f"Need at least two images, the reactant and the product; got "
            f"{len(raw_images)}."
        )


def unsupported_image_type(image_type: type) -> None:
    """Raise ``ValueError`` for images of a type ``process_images`` cannot handle.

    Parameters
    ----------
    image_type : type
        The type of the first image.

    Raises
    ------
    ValueError
        Always.
    """
    raise ValueError(
        f"Cannot handle images of type {image_type.__name__}; give ase.Atoms, "
        "lists, a numpy array or a torch tensor."
    )
