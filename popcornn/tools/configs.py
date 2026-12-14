"""Reading YAML configuration files, and importing the files that define your own components."""

from __future__ import annotations

import importlib
import importlib.util
import os
import re
import sys
from pathlib import Path

import yaml


class _ConfigLoader(yaml.SafeLoader):
    """``yaml.SafeLoader`` that also reads exponent-only numbers as floats.

    PyYAML follows YAML 1.1, whose float pattern needs a decimal point, so it
    reads ``1e-5`` and ``1E5`` as strings (``1.0e-5`` is a float). YAML 1.2
    reads them as floats, and so does this loader: an argument such as
    ``eta_min: 1e-5`` or ``lr: 1e-3`` then reaches its class as a number.
    """


_ConfigLoader.add_implicit_resolver(
    "tag:yaml.org,2002:float",
    re.compile(r"^[-+]?(?:[0-9][0-9_]*(?:\.[0-9_]*)?|\.[0-9_]+)[eE][-+]?[0-9]+$"),
    list("-+0123456789."),
)


def import_run_config(name):
    """Load a YAML configuration file safely, reading numbers such as ``1e-5`` as floats.

    The run configurations of ``examples/run.py`` are read with it. The
    configuration is not checked here.

    Parameters
    ----------
    name : str or os.PathLike
        Path to the YAML file.

    Returns
    -------
    dict or list or None
        The file's contents as plain Python data (whatever the top level of
        the file is; None for an empty file). A popcornn run configuration is
        a dict with the keys ``initialization_params`` and
        ``optimization_params`` (see
        :ref:`the configuration reference <initialization_params>`).
    """
    with Path(name).open() as file:
        # _ConfigLoader is a SafeLoader: it builds only plain data, never objects.
        return yaml.load(file, Loader=_ConfigLoader)


def import_modules(sources):
    """Import each Python module or ``.py`` file in ``sources``, so that the components it registers can be named in a configuration.

    ``examples/run.py`` calls it with its ``--import`` options before it builds
    ``Popcornn``. Importing a file that decorates a class with
    ``register_loss``, ``register_potential``, ``register_path``,
    ``register_scheduler`` or ``register_envelope`` is what makes the name
    usable.

    Parameters
    ----------
    sources : str, os.PathLike, or iterable of them
        Each is a module name that Python can import (``"my_losses"``, found
        on ``sys.path``), or a path ending in ``.py``, which is loaded from
        that file and registered in ``sys.modules`` under its file name
        without the ``.py``. Importing the same file again returns the module
        that is already imported. A single str is one source, not a list of
        characters.

    Returns
    -------
    list of module
        The imported modules, in the order of ``sources``.

    Raises
    ------
    FileNotFoundError
        If a ``.py`` path is not a file; the message names it.
    ModuleNotFoundError
        If a module cannot be imported; the message names what was given and
        the module Python could not find.
    ImportError
        If a file's name (without ``.py``) is already a module in
        ``sys.modules`` that does not come from that file, which loading the
        file would replace.
    """
    if isinstance(sources, str | os.PathLike):
        sources = [sources]
    modules = []
    for source in map(str, sources):
        if source.endswith(".py"):
            path = Path(source)
            if not path.is_file():
                raise FileNotFoundError(f"--import: no file {source!r}.")
            imported = sys.modules.get(path.stem)
            if imported is not None:
                # The same file again is already imported, which registered its
                # components; another file with this name would replace it.
                if (
                    Path(getattr(imported, "__file__", None) or "").resolve()
                    != path.resolve()
                ):
                    raise ImportError(
                        f"--import {source!r}: a module named {path.stem!r} is "
                        "already imported from another file; rename the file."
                    )
                modules.append(imported)
                continue
            spec = importlib.util.spec_from_file_location(path.stem, path)
            module = importlib.util.module_from_spec(spec)
            sys.modules[path.stem] = module
            try:
                spec.loader.exec_module(module)
            except BaseException:
                del sys.modules[path.stem]  # a file that failed is not imported
                raise
        else:
            try:
                module = importlib.import_module(source)
            except ModuleNotFoundError as error:
                raise ModuleNotFoundError(
                    f"--import {source!r}: {error} (a file needs its '.py' "
                    "ending; a module must be on sys.path)."
                ) from error
        modules.append(module)
    return modules
