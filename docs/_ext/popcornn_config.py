"""Sphinx extension: build the configuration reference from the docstrings.

Each section of a popcornn configuration is passed to one constructor or
method, whose numpydoc ``Parameters`` section documents its keys. The
``popcornn-config`` directive reads that section when the site is built and
writes one ``confval`` entry per key, named ``<prefix>.<key>`` (for example
``integrator_params.rtol``), so the configuration page cannot disagree with the
code and every key can be linked with ``{confval}`` (MyST) or ``:confval:``
(reStructuredText).

Usage, in a MyST page::

    ```{popcornn-config} popcornn.tools.integrator.PathIntegrator
    :prefix: integrator_params
    :exclude: track_loss, track_ts, device, dtype
    ```

The target is a class (its ``__init__`` is read) or a function or method.
Each entry's default is the one the docstring's type line states
(``float, default 1.0``), otherwise the signature's (so ``None`` is shown),
except for a key whose description starts with "Required".
``:exclude:`` lists the parameters that popcornn fills in itself, which are
not configuration keys. The build fails if a parameter of the signature is
neither documented nor excluded, or if a documented or excluded name is not a
parameter, so a new or renamed key cannot go missing from the page.
"""

from __future__ import annotations

import importlib
import inspect
import re
from typing import TYPE_CHECKING, ClassVar

from docutils import nodes
from docutils.statemachine import StringList
from numpydoc.docscrape import FunctionDoc
from sphinx.util.docutils import SphinxDirective

if TYPE_CHECKING:
    from sphinx.application import Sphinx

# "float, default 1.0" -> ("float", "1.0"); "int, optional" -> ("int", None).
_TYPE_DEFAULT = re.compile(
    r"^(?P<type>.*?)(?:,\s*default[:=]?\s*(?P<default>.+)|,\s*optional)?$"
)


def _resolve(dotted: str):
    """Import ``dotted`` (``module.attr`` or ``module.Class.method``) and return it."""
    parts = dotted.split(".")
    for split in range(len(parts) - 1, 0, -1):
        try:
            obj = importlib.import_module(".".join(parts[:split]))
        except ImportError:
            continue
        for attr in parts[split:]:
            obj = getattr(obj, attr)
        return obj
    raise ImportError(f"popcornn-config: cannot import {dotted!r}")


def config_entries(
    dotted: str, exclude: set[str]
) -> tuple[str, list[tuple[list[str], str, str | None, list[str]]]]:
    """Return the target's source file and ``(names, type, default, description)`` per key.

    Raises
    ------
    ValueError
        If the documented and excluded names do not match the signature's
        parameters exactly.
    """
    obj = _resolve(dotted)
    func = obj.__init__ if inspect.isclass(obj) else obj
    parameters = inspect.signature(func).parameters
    signature = {
        name
        for name, p in parameters.items()
        if name != "self" and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)
    }
    entries, documented = [], set()
    for param in FunctionDoc(func, config={})["Parameters"]:
        names = [n.strip() for n in param.name.split(",")]
        if names[0].startswith("*"):
            # ``**kwargs``: the target's own keys, documented on its page.
            continue
        documented.update(names)
        if set(names) & exclude:
            continue
        match = _TYPE_DEFAULT.match(param.type.strip())
        default = match["default"]
        # A key documented without a default shows the signature's, so that a
        # default of None is shown too; a key whose description starts with
        # "Required" shows none.
        first = names[0]
        if (
            default is None
            and first in parameters
            and parameters[first].default is not inspect.Parameter.empty
            and not " ".join(param.desc).startswith("Required")
        ):
            default = repr(parameters[first].default)
        entries.append((names, match["type"], default, list(param.desc)))
    missing = signature - documented - exclude
    unknown = (documented | exclude) - signature
    if missing or unknown:
        raise ValueError(
            f"popcornn-config {dotted}: parameters not documented: {sorted(missing)}; "
            f"documented or excluded but not parameters: {sorted(unknown)}"
        )
    return inspect.getsourcefile(func), entries


class PopcornnConfig(SphinxDirective):
    """Write one ``confval`` per documented parameter of the target."""

    required_arguments = 1
    option_spec: ClassVar[dict] = {
        "prefix": lambda arg: arg.strip(),
        "exclude": lambda arg: {
            name.strip() for name in arg.split(",") if name.strip()
        },
    }

    def run(self) -> list[nodes.Node]:
        """Parse the generated ``confval`` directives in place of this one."""
        prefix = self.options["prefix"]
        source, entries = config_entries(
            self.arguments[0], self.options.get("exclude", set())
        )
        # Rebuild the page when the docstring's module changes.
        self.env.note_dependency(source)
        lines = []
        for names, type_, default, desc in entries:
            signatures = "\n              ".join(f"{prefix}.{name}" for name in names)
            lines.append(f".. confval:: {signatures}")
            if type_:
                lines.append(f"   :type: ``{type_}``")
            if default is not None:
                lines.append(f"   :default: ``{default}``")
            lines.append("")
            lines.extend(f"   {line}" if line else "" for line in desc)
            lines.append("")
        if type(self.state).__module__.startswith("myst_parser"):
            # In a MyST page the nested text is parsed as Markdown; the
            # docstrings are reStructuredText, so hand them over as such.
            lines = ["```{eval-rst}", *lines, "```"]
        container = nodes.section()
        self.state.nested_parse(
            StringList(lines, source=self.arguments[0]), 0, container
        )
        return container.children


def setup(app: Sphinx) -> dict[str, bool]:
    """Register the ``popcornn-config`` directive."""
    app.add_directive("popcornn-config", PopcornnConfig)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
