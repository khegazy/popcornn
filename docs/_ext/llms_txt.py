"""Sphinx extension: write ``llms.txt`` and ``llms-full.txt`` for agents.

After an HTML build, this renders every page to plain text with the writer of
Sphinx's ``text`` builder, from the pages the HTML build parsed (so the
generated configuration entries and API docstrings are included, not the
directives that generate them), and writes two files to the site's root,
following
https://llmstxt.org/:

- ``llms.txt``: the site's title and summary, then one link per page, in the
  order of the site's navigation.
- ``llms-full.txt``: every page's text, in the same order, each preceded by
  its URL.

Configuration (in ``conf.py``): ``html_baseurl`` is the site's URL, and
``llms_txt_summary`` the one-paragraph summary at the top of both files.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from sphinx.util.osutil import SEP

if TYPE_CHECKING:
    from sphinx.application import Sphinx
    from sphinx.environment import BuildEnvironment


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
    """Render the pages to text and write the two files to the HTML output."""
    if exception is not None or app.builder.name != "html":
        return
    env = app.env
    text_builder = app.registry.create_builder(app, "text", env)
    text_builder.init()

    def render(docname: str) -> str:
        """Return one page as plain text, as ``TextBuilder.write_doc`` renders it."""
        text_builder.current_docname = docname
        text_builder.secnumbers = env.toc_secnumbers.get(docname, {})
        doctree = env.get_and_resolve_doctree(docname, text_builder)
        visitor = text_builder.create_translator(doctree, text_builder)
        doctree.walkabout(visitor)
        return visitor.body.strip()

    base = app.config.html_baseurl.rstrip("/") + "/"
    summary = app.config.llms_txt_summary
    index, full = (
        [f"# {app.config.project}", "", f"> {summary}", "", "## Pages", ""],
        [],
    )
    for docname in _navigation_order(env):
        title = env.titles[docname].astext() if docname in env.titles else docname
        url = f"{base}{docname.replace(SEP, '/')}.html"
        index.append(f"- [{title}]({url})")
        full.append(f"<!-- {url} -->\n\n{render(docname)}\n")
    outdir = Path(app.outdir)
    (outdir / "llms.txt").write_text("\n".join(index) + "\n", encoding="utf-8")
    header = f"# {app.config.project}\n\n> {summary}\n\n"
    (outdir / "llms-full.txt").write_text(header + "\n".join(full), encoding="utf-8")


def setup(app: Sphinx) -> dict[str, bool]:
    """Register the summary setting and the build-finished hook."""
    app.add_config_value("llms_txt_summary", "", "html")
    app.connect("build-finished", _write_llms_files)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
