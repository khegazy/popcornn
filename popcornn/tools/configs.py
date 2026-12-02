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
    """Load a YAML file safely, reading ``1e-5``-style numbers as floats."""
    with Path(address).open() as file:
        # _ConfigLoader is a SafeLoader: it builds only plain data, never objects.
        return yaml.load(file, Loader=_ConfigLoader)


def import_run_config(name):
    """
    Load the run config used by ``examples/run.py``.

    Currently equivalent to ``import_yaml``; kept as a separate
    function so future config validation can hook in here without
    touching every call site.
    """
    return import_yaml(name)
