# Development

```{toctree}
:hidden:

docstrings
```

## Set up

```bash
git clone https://github.com/khegazy/popcornn.git
cd popcornn
pip install -e ".[dev,docs]"
pre-commit install          # lint and format with ruff on every commit
git config blame.ignoreRevsFile .git-blame-ignore-revs  # git blame skips formatting-only commits
```

To check the whole repository by hand, run `pre-commit run --all-files`.

## Checks every change must pass

```bash
pytest -m "not slow"                      # the tests CI runs
pytest --doctest-modules popcornn --continue-on-collection-errors  # the docstring examples
ruff check . && ruff format --check .     # lint and formatting
sphinx-build -W --keep-going -b html docs docs/_build/html   # the website
```

Tests marked `slow` (more than about 10 s of CPU time each) are skipped by CI;
run the slow tests of the files your change touches as well. The docstring
examples of an MLIP wrapper whose package you have not installed fail to
import; the collection errors of those modules are expected.

### How long the tests take

The table is kept in `tests/README.md` and shown here.

```{include} ../../tests/README.md
:start-after: <!-- timings -->
```

## Source map

What each folder of `popcornn/` holds, and where to find the total loss, the
path evaluation, the integral, the TS search and the schedules, is on the
page {doc}`/reference/source_map` ("Where the code is").

## How the website is built

The site is built with [Sphinx](https://www.sphinx-doc.org/) and the
[PyData theme](https://pydata-sphinx-theme.readthedocs.io/). Its sources are
in `docs/`:

- **Prose pages** (`getting_started/`, `user_guide/`, `examples/`, `theory/`)
  are MyST Markdown. Link a configuration key with ``{confval}`integrator_params.rtol` ``,
  an API object with ``{class}`popcornn.Popcornn` ``, a section with
  ``{ref}`label` ``, and a glossary term with ``{term}`Transition state` ``.
- **API pages** (`reference/`) are generated from the docstrings by
  `autosummary` and `numpydoc`, one page per object. {doc}`docstrings` gives
  the rules for writing docstrings.
- **The configuration reference** (`configuration.md`) is generated from the
  `Parameters` sections of the functions that receive each configuration
  section, by the `popcornn-config` directive in `docs/_ext/popcornn_config.py`.
  The build fails if a parameter is undocumented, so a new key cannot go
  missing from the page. Document a new key in its function's docstring; do
  not add it to the page by hand.
- **For agents**, `docs/_ext/llms_txt.py` writes `llms.txt` (an index of the
  pages) and `llms-full.txt` (every page, API pages included, rendered as plain
  text) to the site's root after each HTML build.

The build fails on any warning. To check the external links as well, run
`sphinx-build -b linkcheck docs docs/_build/linkcheck`.

## Publishing the website

`.github/workflows/docs.yaml` builds the site on every pull request and push
to `main`, and fails on any warning. It deploys to GitHub Pages only when a
release is published, or when someone runs the workflow by hand.

One-time setup:

1. Merge the pull request that adds the workflow into `main`. GitHub offers
   the "Run workflow" button only for workflows on the default branch.
2. In the repository's **Settings → Pages**, under **Build and deployment**,
   set **Source** to **GitHub Actions**.
3. A deploy started by a release runs on the release's tag (for example
   `v0.7.0`), and the `github-pages` environment may allow only the default
   branch to deploy. In **Settings → Environments → github-pages**, under
   **Deployment branches and tags**, add a rule of type **Tag** with the
   pattern `v*`.

To publish without a release, open the **Actions** tab, choose **docs**, click
**Run workflow** on `main`, and wait for the **build** and **deploy** jobs.
Publishing a GitHub release deploys the site too, and also uploads the package
to PyPI (`.github/workflows/release.yaml`), so only take that route when you
mean to release a new version.
