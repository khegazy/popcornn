# Writing docstrings, comments and pages

Popcornn's documentation site is built with Sphinx from its docstrings
(autodoc, autosummary and numpydoc) and from the MyST Markdown pages in
`docs/`; {doc}`index` explains how the site is built and how to build it
locally. The readers are chemists and materials scientists who know reaction
paths, transition states and interatomic potentials, but not necessarily
neural networks, numerical integration or PyTorch internals. Write for them
first; future contributors second.

These rules adapt [padaquad's docstring rules](https://github.com/khegazy/padaquad)
to that audience.

## Format

1. **NumPy format** ([numpydoc](https://numpydoc.readthedocs.io/en/latest/format.html)),
   written in reStructuredText (RST), not Markdown. Sections, in this order
   and only when they have content: summary line, extended summary,
   `Parameters`, `Returns` (or `Yields`), `Raises`, `Warns`, `See Also`,
   `Notes`, `References`, `Examples`. Never the Google format (`Args:`) or a
   section underlined with a different length than its title.
2. **The summary line is one sentence** that says what the object does or is,
   in plain words. It fits on one line.
3. **Constructor arguments are documented in `__init__`'s docstring**; the
   class docstring says what the object is and how it is used. A class's page
   shows the class docstring first and `__init__` as its first member, then
   the class's own public methods (`docs/_templates/autosummary/class.rst`).
4. **Types come from the docstring** (`name : type`), written for people:
   `torch.Tensor or None`, `list of ase.Atoms`, `dict`, `float, optional`.
   The type line is `type, default X` or `type, optional`; the configuration
   page reads the default from it (rule 20). A required argument has the bare
   type, and its description starts with "Required." Say what a default
   does: "None uses ...".
5. **Each parameter gets a short entry**: what it controls, its shape and
   units, its default behavior and, when it is not obvious, when a user would
   change it. Aim for four lines or fewer, except for configuration keys
   (rule 21). A longer explanation goes on a docs page, and the docstring
   links to it (see *Links* below).
6. **Every physical quantity has its units.** For atomic systems popcornn uses
   ASE's units: positions in Å, energies in eV, forces in eV/Å. The analytic
   two-dimensional potentials (Müller–Brown, Wolfe–Schlegel, ...) are
   unitless.
7. **Every tensor has its shape**, written with these letters:
   - `N`: the number of points along the path being evaluated at once.
   - `D`: the number of coordinates of one configuration. For a molecule or
     crystal with `n_atoms` atoms it is `3 * n_atoms` (positions are
     flattened); for a two-dimensional analytic potential it is 2.
   - `K`: the number of energy terms a potential splits its energy into
     (`energies_decomposed`); see {term}`Tensor shapes` in the glossary for
     which potentials provide it.

   Write shapes as ``` ``[N, D]`` ```.
8. **Examples sections** are optional. Add one to the main entry points
   (`Popcornn`, `get_potential`, `get_path`, the `register_*` functions).
   Every example must run as written: `pytest --doctest-modules popcornn`
   runs them all.

## Words

9. **One word per concept**, from the {doc}`/glossary`. The most important:
   - *path*: the continuous curve of configurations from reactant to product
     that popcornn optimizes. Not "trajectory" or "string".
   - *path parameter* `t`: the number from 0 (reactant) to 1 (product) that
     labels points along the path. The code calls it `time`; prose says "the
     path parameter `t`" and, at first use on a page, notes that it is not
     physical time.
   - *images*: the input structures (reactant, product and optional
     intermediates). Not "frames" or "endpoints" for the whole set.
   - *configuration*: the positions of all atoms at one point on the path.
   - *potential*: the energy model (an analytic function or a machine-learned
     interatomic potential, MLIP). Use "potential", not "calculator" or
     "model", in prose.
   - *path loss*: the quantity evaluated at each point on the path whose
     integral over `t` is the loss. *Path integral*: that integral.
   - *loss*: the number the optimizer minimizes. A *loss term* is one weighted
     path loss.
   - *stage*: one call's worth of optimization settings in `optimize_path`;
     a run is one or more stages, run in order.
   - *iteration*: one optimizer step.
   - *transition state (TS)*: the highest energy point between reactant and
     product on the path, as popcornn reports it.
   - *minimum-energy path (MEP)*.
10. **Define every technical term at first use** on a page or in a docstring
    that a chemist might not know: quadrature, adaptive quadrature, autograd,
    learning rate, scheduler, integration envelope, Huber loss, out-of-memory
    (OOM). One clause is enough: "adaptive quadrature (numerical integration
    that places more evaluation points where the integrated function changes quickly)".
11. **No jargon, no telegraphic fragments.** Complete sentences. Do not write
    "fwd pass", "harness", "kink", "snaps onto", or symbols in place of words
    in prose.

## Content

12. **Say what, then why and when.** A docstring says what the object does,
    what the user controls, and what goes wrong if it is misused (the
    `Raises` section lists the errors a user can trigger).
13. **Public docstrings do not mention** private names (anything starting with
    `_`), bug or issue IDs, "historical", "Phase N", removed features, or
    internal reasoning about how the code was developed. Private docstrings may
    name private code and are written for contributors.
14. **Public or private.** A name is public only if a user would call, set,
    subclass or read it. Everything else starts with `_`, which also hides it
    from the site. Making a name private or public updates every reference to
    it (code, tests, docs, examples) and is listed in `CHANGELOG.md`. A new
    public object also gets a line in the autosummary table of its page in
    `docs/reference/`, which gives it its own page.
15. **Formulas** use LaTeX. In a docstring, inline math is the role
    ``` :math:`\int_0^1 |v \cdot F|\,dt` ```, and a displayed equation is a
    `.. math::` block with a blank line before and after it and the formula
    indented under it. A docstring with a backslash is a raw string
    (`r"""..."""`). In a MyST page, write `$...$` and `$$...$$`. Code names
    stay in double backticks, ``` ``energies`` ```: in RST, single backticks
    make a cross-reference, not code.
16. **Citations** give the authors, year, venue and a DOI or arXiv link, for
    example: Hegazy et al., 2026,
    ``` `arXiv:2611.22272 <https://arxiv.org/abs/2611.22272>`__ ``` in a
    docstring (the double underscore keeps two links with the same text from
    clashing), or [arXiv:2611.22272](https://arxiv.org/abs/2611.22272) in a
    page. Cite only a source that was opened and found to contain the cited
    statement, equation or table; give its number. A formula that is
    popcornn's own is labeled "popcornn's own derivation" and derived on the
    page where it is used.
17. **Comments** explain why the code does something, or a step a reader
    could not follow from the code alone. They do not restate the code, and
    they are complete sentences.

## Links

18. **Docstrings link with Sphinx roles**, which resolve from any page:
    - another documented object, by the path it is documented at in the
      {doc}`/reference/index` (the package that re-exports it, otherwise its
      module): ``` :class:`~popcornn.integrator.PathIntegrator` ```,
      ``` :func:`~popcornn.paths.get_path` ```,
      ``` :meth:`~popcornn.Popcornn.optimize_path` ```,
      ``` :data:`~popcornn.loss.base_loss.LOSSES` ```. The `~` shows
      only the last part of the name; give your own text with
      ``` :class:`the integrator <popcornn.integrator.PathIntegrator>` ```.
    - a configuration key, by its entry on {doc}`/configuration`:
      ``` :confval:`integrator_params.rtol` ```.
    - a section of a page, by the label above its heading (written `(label)=`
      in MyST): ``` :ref:`how to choose them <integrator-tolerances>` ```.
    - a glossary term: ``` :term:`Transition state` ```.
    - a page: ``` :doc:`/user_guide/memory` ```.

    MyST pages use the same roles in braces, for example
    ``` {confval}`integrator_params.rtol` ```. Markdown links (`[text](url)`)
    and mkdocs-style cross-references (`[text][target]`) do not work in
    docstrings.
19. Links from `CHANGELOG.md` are absolute GitHub URLs, because the
    changelog is also rendered as {doc}`/release_notes`.

## Configuration keys

20. **Each configuration key is documented once**, in the `Parameters`
    section of the function that receives it: `Popcornn.__init__`
    (`initialization_params`), `Popcornn._optimize` (the keys of a stage),
    `get_path` (`path_params.name`), `get_potential`
    (`potential_params.name`), `PathIntegrator.__init__`
    (`integrator_params`) and `PathOptimizer.__init__` (`optimizer_params`).
    The `popcornn-config` directive (`docs/_ext/popcornn_config.py`) turns
    each parameter into an entry of {doc}`/configuration` named
    `<section>.<key>`, with the type and default from the type line (rule 4).
    The build fails if a parameter is neither documented nor excluded, so a
    new key cannot go missing from the page. The other keys of `path_params`
    and `potential_params` are the constructor arguments of the chosen class,
    documented on its page.
21. **A key's entry says everything about the key**: what it controls, its
    units, its default, the errors a wrong value raises, and when to change
    it, with any measured number and where it was measured. It is written for
    the configuration page, so it names other keys with `:confval:`. Prose
    pages explain when and why to change a key and link to its entry instead
    of repeating its default. Parameters that share a type and default may be
    documented together (`ts_search_rtol, ts_search_atol : float, optional`);
    give them separate entries when their defaults differ, so that each entry
    shows its own default.
