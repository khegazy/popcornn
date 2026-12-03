"""Sphinx configuration for the popcornn documentation.

Build locally (from the repository root)::

    pip install -e ".[docs]"
    sphinx-build -W --keep-going -b html docs docs/_build/html
"""

from __future__ import annotations

import importlib.metadata
import os
import sys
from pathlib import Path

# The docstring examples and the generated pages must not depend on the
# machine: no GPU.
os.environ["CUDA_VISIBLE_DEVICES"] = ""

DOCS = Path(__file__).resolve().parent
sys.path.insert(0, str(DOCS / "_ext"))

project = "popcornn"
author = "The popcornn authors"
copyright = "2024-2026, The popcornn authors"  # noqa: A001 (Sphinx setting name)
release = importlib.metadata.version("popcornn")
version = release

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.intersphinx",
    "sphinx.ext.mathjax",
    "numpydoc",
    "myst_parser",
    "sphinx_design",
    "sphinx_copybutton",
    "llms_txt",
    "popcornn_config",
]

source_suffix = {".rst": "restructuredtext", ".md": "markdown"}
exclude_patterns = ["_build", "**/.ipynb_checkpoints"]
templates_path = ["_templates"]

# Types come from the docstrings (numpydoc), not from the annotations.
autodoc_typehints = "none"
autodoc_member_order = "bysource"
autosummary_generate = True
# The packages of these MLIPs are optional and not installed where the site is
# built; their wrappers' pages are generated from the docstrings alone.
autodoc_mock_imports = [
    "orb_models",
    "torchani",
    "newtonnet",
    "fairchem.core.common.relaxation",
]
# Every listed object gets its own page, named by its public import path.
autosummary_imported_members = False

numpydoc_show_class_members = False
numpydoc_xref_param_type = False
numpydoc_validation_checks: set[str] = set()

myst_enable_extensions = [
    "dollarmath",
    "amsmath",
    "colon_fence",
    "deflist",
    "attrs_inline",
]
myst_heading_anchors = 3

nitpicky = False
# Unqualified Python names in docstrings and pages resolve in these modules.
default_role = "py:obj"

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "torch": ("https://docs.pytorch.org/docs/stable/", None),
    "padaquad": ("https://khegazy.github.io/padaquad/", None),
}

html_theme = "pydata_sphinx_theme"
html_title = f"popcornn {release}"
html_theme_options = {
    "github_url": "https://github.com/khegazy/popcornn",
    # The method paper, linked from the header of every page.
    "icon_links": [
        {
            "name": "Paper (arXiv:2611.22272)",
            "url": "https://arxiv.org/abs/2611.22272",
            "icon": "fa-solid fa-file-lines",
        }
    ],
    "use_edit_page_button": True,
    "navigation_with_keys": False,
    "show_toc_level": 2,
    "header_links_before_dropdown": 6,
    "secondary_sidebar_items": ["page-toc", "edit-this-page", "sourcelink"],
}
html_context = {
    "github_user": "khegazy",
    "github_repo": "popcornn",
    "github_version": "main",
    "doc_path": "docs",
}
html_static_path: list[str] = []

html_baseurl = "https://khegazy.github.io/popcornn/"

# llms.txt (an index of the pages) and llms-full.txt (every page as plain
# text, generated API pages included) are written to the site's root for
# agents by docs/_ext/llms_txt.py.
llms_txt_summary = (
    "popcornn finds a chemical reaction's transition state between a relaxed "
    "reactant and product by optimizing a neural-network reaction path on an "
    "energy model (analytic surfaces, pair potentials, or machine-learned "
    "interatomic potentials such as UMA, MACE and Orb)."
)


def _hide_private_bases(app, name, obj, options, bases):  # noqa: ARG001 (Sphinx event signature)
    """Leave private base classes (``_TSLoss``) out of a class's "Bases" line."""
    bases[:] = [base for base in bases if not base.__name__.startswith("_")]


def setup(app):
    """Connect the event handlers of this configuration."""
    app.connect("autodoc-process-bases", _hide_private_bases)
