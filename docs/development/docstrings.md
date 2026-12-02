# Writing docstrings, comments and pages

Popcornn's documentation site is built from its docstrings (mkdocstrings,
`docstring_style: numpy`) and from the pages in `docs/`. The readers are
chemists and materials scientists who know reaction paths, transition states
and interatomic potentials, but not necessarily neural networks, numerical
integration or PyTorch internals. Write for them first; future contributors
second.

These rules adapt [padaquad's docstring rules](https://github.com/khegazy/padaquad)
to that audience.

## Format

1. **NumPy format** ([numpydoc](https://numpydoc.readthedocs.io/en/latest/format.html)).
   Sections, in this order and only when they have content: summary line,
   extended summary, `Parameters`, `Returns` (or `Yields`), `Raises`,
   `Warns`, `See Also`, `Notes`, `References`, `Examples`. Never the Google
   format (`Args:`) or a section underlined with a different length than its
   title.
2. **The summary line is one sentence** that says what the object does or is,
   in plain words. It fits on one line.
3. **Constructor arguments are documented in `__init__`'s docstring**; the
   class docstring says what the object is and how it is used. The site merges
   the two (`merge_init_into_class`).
4. **Types come from the docstring** (`name : type`), written for people:
   `torch.Tensor or None`, `list of ase.Atoms`, `dict`, `float, optional`.
   Say what a default does: `default 1e-3` or "If None, ...".
5. **Each parameter gets a short entry**: what it controls, its shape and
   units, its default behavior and, when it is not obvious, when a user would
   change it. Aim for four lines or fewer. A longer explanation goes on a docs
   page, and the docstring links to it (see *Links* below).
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
     (`energies_decomposed`); see the [glossary](../glossary.md#tensor-shapes)
     for which potentials provide it.
   Write shapes as ``[N, D]``.
8. **Examples sections** are optional. Add one to the main entry points
   (`Popcornn`, `get_potential`, `get_path`, the `register_*` functions).
   Every example must run as written; the author runs it before committing.

## Words

9. **One word per concept**, from the [glossary](../glossary.md). The most
   important:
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
   - *integrand*: the quantity evaluated at each point on the path whose
     integral over `t` is the loss. *Path integral*: that integral.
   - *loss*: the number the optimizer minimizes. A *loss term* is one weighted
     integrand.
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
    that places more evaluation points where the integrand changes quickly)".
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
    it (code, tests, docs, examples) and is listed in `CHANGELOG.md`.
15. **Formulas** use LaTeX between dollar signs, `$\int_0^1 |v \cdot F|\,dt$`,
    in pages and docstrings alike. A docstring with a backslash is a raw string
    (`r"""..."""`). Short code names stay in double backticks: ``energies``.
16. **Citations** give the authors, year, venue and a DOI or arXiv link, for
    example: Hegazy et al., 2026, [arXiv:2611.22272](https://arxiv.org/abs/2611.22272).
    Cite only a source that was opened and found to contain the cited
    statement, equation or table; give its number. A formula that is
    popcornn's own is labeled "popcornn's own derivation" and derived on the
    page where it is used.
17. **Comments** explain why the code does something, or a step a reader
    could not follow from the code alone. They do not restate the code, and
    they are complete sentences.

## Links

18. A docstring links to a section of a docs page by the section heading's
    anchor, which the `autorefs` plugin resolves from any page:
    `[choosing the threshold][choosing-threshold]` links to the heading
    whose anchor is `choosing-threshold`. It links to another documented object
    by its full name:
    ``[`PathIntegrator`][popcornn.tools.integrator.PathIntegrator]``. Relative
    file links do not work from docstrings, because the reference pages are
    generated at a different folder depth.
19. Links from `CHANGELOG.md` are absolute GitHub URLs, because the
    changelog is also rendered under `docs/example_docs/about/`.
