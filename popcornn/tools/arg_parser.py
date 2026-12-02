"""The command-line parser of the example run script."""

from __future__ import annotations

import argparse


def build_default_arg_parser() -> argparse.ArgumentParser:
    """Return the command-line parser used by ``examples/run.py``.

    It has one option, ``--config`` (or ``-c``): the path to a YAML
    configuration file, ``config.yaml`` by default. A script can add its own
    options to the returned parser before calling ``parse_args``.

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
    return parser
