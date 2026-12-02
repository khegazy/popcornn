"""Reading YAML configuration files."""

from __future__ import annotations

import re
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


def import_yaml(address):
    """Load a YAML file safely, reading numbers such as ``1e-5`` as floats.

    Parameters
    ----------
    address : str or os.PathLike
        Path to the YAML file.

    Returns
    -------
    dict or list or None
        The file's contents as plain Python data (whatever the top level of
        the file is; None for an empty file).
    """
    with Path(address).open() as file:
        # _ConfigLoader is a SafeLoader: it builds only plain data, never objects.
        return yaml.load(file, Loader=_ConfigLoader)


def import_run_config(name):
    """Load a run configuration file, such as those read by ``examples/run.py``.

    It returns ``import_yaml(name)`` unchanged; the configuration is not
    checked here.

    Parameters
    ----------
    name : str or os.PathLike
        Path to the YAML configuration file.

    Returns
    -------
    dict
        The configuration. A popcornn run configuration has the keys
        ``initialization_params`` and ``optimization_params`` (see
        [the configuration reference][initialization_params]).
    """
    return import_yaml(name)
