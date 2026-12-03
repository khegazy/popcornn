"""Sphinx extension: write ``llms.txt``, ``llms-core.txt`` and ``llms-full.txt`` for agents.

After an HTML build, this renders the pages to plain text with the translator
of Sphinx's ``text`` builder, from the pages the HTML build parsed (so the
generated configuration entries and API docstrings are included, not the
directives that generate them). Each link between pages keeps its target
after its text, ``text <path#anchor>`` relative to the site's URL, so a
cross-reference stays usable without the HTML. Three files are written to the site's root, following
https://llmstxt.org/:

- ``llms.txt``: the site's title, summary and version, then one link per page,
  in the order of the site's navigation, grouped into sections.
- ``llms-core.txt``: the text of the pages needed to set up and run popcornn:
  getting started (with the quick reference), the configuration reference and
  the examples.
- ``llms-full.txt``: the text of every page except the release notes and the
  development pages, which a user's run does not need.

Configuration (in ``conf.py``): ``html_baseurl`` is the site's URL, and
``llms_txt_summary`` the one-paragraph summary at the top of each file.
"""

from __future__ import annotations

from pathlib import Path
from types import MethodType
from typing import TYPE_CHECKING

from sphinx.util.osutil import SEP
from sphinx.writers import text as text_writer
from sphinx.writers.text import TextTranslator

if TYPE_CHECKING:
    from docutils import nodes
    from sphinx.application import Sphinx
    from sphinx.environment import BuildEnvironment

# The sections of llms.txt: (heading, first path component of the pages).
# Pages are listed in navigation order within their section; the root page
# opens "Start here", and any page not matched goes to "Optional".
SECTIONS = (
    ("Start here", ("getting_started", "configuration")),
    ("User guide", ("user_guide", "examples", "theory", "glossary")),
    ("API reference", ("reference",)),
    ("Optional", ("release_notes", "about", "development")),
)
CORE = ("getting_started", "configuration", "examples")
NOT_IN_FULL = ("release_notes", "development")


# Paragraphs are written as one line each: the text builder's wrapping at 70
# columns would break link targets at their hyphens.
_NO_WRAP = 10**6


class _LinkedTextTranslator(TextTranslator):
    """The ``text`` builder's translator, adapted for agents.

    Links between pages are written as `` <path#anchor>`` after their text,
    relative to the site's URL given at the top of each file; links to an API
    object's page are not, since their text already names the object. Tables
    are written as Markdown pipe rows, without the padded grid of the ``text``
    builder, which would take a third of the file.
    """

    def depart_table(self, node: nodes.Element) -> None:  # noqa: ARG002 (visitor signature)
        """Write the table as ``| cell | cell |`` rows, one line per row."""
        rows = []
        for i, line in enumerate(self.table.lines):
            cells = list(dict.fromkeys(line))  # a spanning cell once, in order
            rows.append(
                "| " + " | ".join(" ".join(c.text.split()) for c in cells) + " |"
            )
            if i + 1 == self.table.separator:
                rows.append("|" + " --- |" * len(cells))
        self.add_text("\n".join(rows) + "\n")
        del self.table
        self.end_state(wrap=False)

    def depart_reference(self, node: nodes.Element) -> None:
        """Append `` <target>`` unless the text already is the target."""
        uri = node.get("refuri") or (
            f"{self.builder.current_docname}.html#{node['refid']}"
            if node.get("refid")
            else ""
        )
        if uri and node.astext() != uri and not uri.startswith("reference/generated/"):
            self.add_text(f" <{uri}>")


def _navigation_order(env: BuildEnvironment) -> list[str]:
    """Return every document in toctree order from the root, then any others."""
    order, seen = [], set()

    def visit(docname: str) -> None:
        if docname in seen:
            return
        seen.add(docname)
        order.append(docname)
        for child in env.toctree_includes.get(docname, []):
            visit(child)

    visit(env.config.root_doc)
    return order + sorted(set(env.found_docs) - seen)


def _write_llms_files(app: Sphinx, exception: Exception | None) -> None:
    """Render the pages to text and write the three files to the HTML output."""
    if exception is not None or app.builder.name != "html":
        return
    env = app.env
    base = app.config.html_baseurl.rstrip("/") + "/"
    text_builder = app.registry.create_builder(app, "text", env)
    text_builder.init()
    # Resolve every internal link to the page's path from the site's root.
    text_builder.get_target_uri = lambda docname, typ=None: f"{docname}.html"  # noqa: ARG005
    text_builder.get_relative_uri = lambda from_, to, typ=None: f"{to}.html"  # noqa: ARG005

    def render(docname: str) -> str:
        """Return one page as plain text, as ``TextBuilder.write_doc`` renders it."""
        text_builder.current_docname = docname
        text_builder.secnumbers = env.toc_secnumbers.get(docname, {})
        doctree = env.get_and_resolve_doctree(docname, text_builder)
        visitor = _LinkedTextTranslator(doctree, text_builder)
        # Add the visitors of other extensions' nodes, as
        # SphinxComponentRegistry.create_translator does. (Registering this
        # class with app.set_translator does not work: the PyData theme
        # replaces every registered translator with its HTML one.)
        for name, (visit, depart) in app.registry.translation_handlers.get(
            "text", {}
        ).items():
            setattr(visitor, f"visit_{name}", MethodType(visit, visitor))
            if depart:
                setattr(visitor, f"depart_{name}", MethodType(depart, visitor))
        maxwidth, text_writer.MAXWIDTH = text_writer.MAXWIDTH, _NO_WRAP
        try:
            doctree.walkabout(visitor)
        finally:
            text_writer.MAXWIDTH = maxwidth
        return visitor.body.strip()

    project, version = app.config.project, app.config.release
    header = (
        f"# {project} {version}\n\n> {app.config.llms_txt_summary}\n\n"
        f"Links are written as text <target>, with targets relative to {base}\n\n"
    )
    sections = {heading: [] for heading, _ in SECTIONS}
    core, full = [], []
    for docname in _navigation_order(env):
        top = docname.split(SEP)[0]
        heading = next(
            (h for h, tops in SECTIONS if top in tops),
            "Start here" if docname == env.config.root_doc else "Optional",
        )
        title = env.titles[docname].astext() if docname in env.titles else docname
        url = f"{base}{docname}.html"
        sections[heading].append(f"- [{title}]({url})")
        if top in NOT_IN_FULL:
            continue
        page = f"<!-- {url} -->\n\n{render(docname)}\n"
        full.append(page)
        if top in CORE or docname == env.config.root_doc:
            core.append(page)

    index = [
        header.rstrip("\n"),
        "",
        (
            f"Plain-text copies of the pages: [llms-core.txt]({base}llms-core.txt) "
            "(getting started, quick reference, configuration reference, examples) and "
            f"[llms-full.txt]({base}llms-full.txt) (every page, API reference included)."
        ),
    ]
    for heading, lines in sections.items():
        index += ["", f"## {heading}", "", *lines]
    outdir = Path(app.outdir)
    (outdir / "llms.txt").write_text("\n".join(index) + "\n", encoding="utf-8")
    (outdir / "llms-core.txt").write_text(header + "\n".join(core), encoding="utf-8")
    (outdir / "llms-full.txt").write_text(header + "\n".join(full), encoding="utf-8")


def setup(app: Sphinx) -> dict[str, bool]:
    """Register the summary setting and the build-finished hook."""
    app.add_config_value("llms_txt_summary", "", "html")
    app.connect("build-finished", _write_llms_files)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
