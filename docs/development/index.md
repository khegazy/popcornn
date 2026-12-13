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

(source-map)=
## Source map

What each folder of `popcornn/` holds. Each folder's `__init__.py` lists
what it exports.

| Folder or file | Holds |
| --- | --- |
| `popcornn.py` | The {class}`~popcornn.Popcornn` class. `Popcornn.__init__` builds the path, and `Popcornn._optimize` builds a stage's potential, integrator and optimizer and runs its iterations. |
| `recipe.py` | {func}`~popcornn.default_stages` and {func}`~popcornn.find_ts`, the ready-made stages and the one-call TS search for ASE users. |
| `path/` | The path representations. `base_path.py` has `BasePath`, `PathOutput` and `register_path`; `linear.py`, `mlp.py`, `planted_softmax.py` and `soft_one_hot.py` have one built-in path each; `get_path` is in `__init__.py`. |
| `potential/` | The potentials. `base_potential.py` has `BasePotential`, `PotentialOutput` and `register_potential`; one file per built-in potential; `calculator.py` has the checks on your own ASE calculator; `get_potential` is in `__init__.py`. |
| `loss/` | The path losses and the TS losses. `base_loss.py` has `BaseLoss` and `register_loss`; `pvre.py`, `vre.py`, `geodesic.py`, `energy.py` and `force.py` have the built-in path losses; `terms.py` builds and sums weighted losses; `ts_time.py` and `ts_region.py` have the two TS losses. |
| `integrator/` | `path_integrator.py`: `PathIntegrator` integrates the weighted path losses along the path. |
| `integrator/envelopes/` | The integration envelope: `base_envelope.py` has `IntegrationEnvelope` and `register_envelope`; one file per built-in envelope function. |
| `optimization/` | `optimizer.py` has `PathOptimizer`, which takes the optimizer steps of a stage; `scheduler.py` has the schedulers; `initialize_path.py` fits the path through intermediate images before the first stage. |
| `tools/` | Shared helpers: `images.py` (reading the structures), `ase.py` (periodic wrapping, neighbor lists, conversion to `ase.Atoms`), `configs.py` and `arg_parser.py` (the YAML file and command line of `examples/run.py`), and `registry.py` (the registration code the five `register_*` functions share). |

Where to find:

- **The total loss.** `build_loss_terms` in `loss/terms.py` turns the names,
  scales and arguments of `integrator_params` into a list of `LossTerm`s,
  each holding its weight as a `ScheduledValue`. `evaluate_loss_sum` in the
  same file evaluates the weighted sum, $\sum_i c_i\,\ell_i(t)$, times the
  integration envelope's weight if there is one. `PathIntegrator.__init__`
  in `integrator/path_integrator.py` calls `build_loss_terms`, and
  `PathIntegrator.integrate_path` calls `evaluate_loss_sum`. The TS losses
  are separate terms with their own weights: `_TSLoss.__init__` in
  `loss/terms.py` builds them with `build_loss_terms`, and
  `PathOptimizer.optimization_step` in `optimization/optimizer.py` adds their
  gradients to the path integral's.
- **How the path is evaluated.** `BasePath.forward` in `path/base_path.py`
  calls the subclass's `get_positions`, wraps the positions into the cell
  for periodic systems, calls the attached potential for the energies and
  forces, and computes velocities with `BasePath.calculate_velocities`.
  The losses reach it through `_resolve_variables` in `loss/terms.py`, which
  evaluates the path once for all the variables the losses require.
- **How the integral is computed.** `PathIntegrator.integrate_path` passes a
  function of `t` to padaquad's adaptive quadrature. The function returns
  either the gradient of the weighted loss at each point
  (`integrate_gradient: true`, and `integrate_path` stores the integrated
  gradient in each parameter's `.grad`) or the loss with its autograd graph
  (`false`, and padaquad calls `.backward()` on it).
- **The TS search.** `BasePath.ts_search` in `path/base_path.py`. It reads
  the energies that `integrate_path` recorded at its quadrature points (a
  `SamplesCache`), and `PathOptimizer.optimization_step` calls it after
  every integral.
- **Schedules.** `optimization/scheduler.py`: `build_scheduler` builds a
  scheduler from its settings dict, `ScheduledValue` holds a number that a
  scheduler changes, and `Anneal` is popcornn's own scheduler.
  `PathOptimizer.__init__` collects every scheduled value of a stage (the
  loss weights and the envelope's parameters) in its `scheduled_values`, and
  `optimization_step` steps them once per iteration.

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
