"""The command-line parser of the example run script."""

from __future__ import annotations

import argparse


def build_default_arg_parser() -> argparse.ArgumentParser:
    """Return the command-line parser used by ``examples/run.py``.

    It has two options. ``--config`` (or ``-c``) is the path to a YAML
    configuration file, ``config.yaml`` by default. ``--import`` names a Python
    module or a path to a ``.py`` file that defines your own losses,
    potentials, paths, schedulers or envelopes, and may be repeated; the
    script gives them to :func:`~popcornn.tools.import_modules` before it
    builds ``Popcornn``, so that the YAML file can use their names. They are
    collected in ``args.imports``, an empty list by default. A script can add
    its own options to the returned parser before calling ``parse_args``.

    Returns
    -------
    argparse.ArgumentParser
        The parser.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        "-c",
        help="Path to YAML configuration file.",
        type=str,
        default="config.yaml",
    )
    parser.add_argument(
        "--import",
        dest="imports",
        action="append",
        default=[],
        metavar="MODULE_OR_FILE",
        help="A Python module name, or the path to a .py file, to import before "
        "the run, so that your own losses, potentials, paths, schedulers and "
        "envelopes registered in it can be named in the configuration. "
        "May be given more than once.",
    )
    return parser
