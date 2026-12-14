(source-map)=
# Where the code is

What each folder of `popcornn/` holds. Each folder's `__init__.py` lists
what it exports.

| Folder or file | Holds |
| --- | --- |
| `popcornn.py` | The {class}`~popcornn.Popcornn` class. `Popcornn.__init__` builds the path, and `Popcornn._optimize` builds a stage's potential, integrator and optimizer and runs its iterations. |
| `recipe.py` | {func}`~popcornn.default_stages` and {func}`~popcornn.find_ts`, the ready-made stages and the one-call TS search for ASE users. |
| `checks.py` | The input checks and warnings of `popcornn.py` and `recipe.py`, as functions that those files call as `checks.<name>`. Every folder below that has long checks keeps them in its own `checks.py` in the same way. |
| `path/` | The path representations. `base_path.py` has `BasePath`, `PathOutput` and `register_path`; `ts_search.py` has the TS search, `TSSearch` (which `BasePath` inherits), its result `TSResult` and the `SamplesCache` that it reads; `linear.py`, `mlp.py`, `planted_softmax.py` and `soft_one_hot.py` have one built-in path each; `checks.py` has the input checks of the paths; `get_path` is in `__init__.py`. |
| `potential/` | The potentials. `base_potential.py` has `BasePotential`, `PotentialOutput` and `register_potential`; one file per built-in potential; `calculator.py` finds the potential that runs your own ASE calculator's model; `checks.py` has the input checks of the potentials; `get_potential` is in `__init__.py`. |
| `loss/` | The path losses and the TS losses. `base_loss.py` has `BaseLoss` and `register_loss`; `pvre.py`, `vre.py`, `geodesic.py`, `energy.py` and `force.py` have the built-in path losses; `terms.py` builds and sums weighted losses; `ts_time.py` and `ts_region.py` have the two TS losses; `checks.py` has the input checks of the losses. |
| `integrator/` | `path_integrator.py`: `PathIntegrator` integrates the weighted path losses along the path; `checks.py` has its input checks. |
| `integrator/envelopes/` | The integration envelope: `base_envelope.py` has `IntegrationEnvelope` and `register_envelope`; one file per built-in envelope function; `checks.py` has the input checks of the envelopes. |
| `optimization/` | `optimizer.py` has `PathOptimizer`, which takes the optimizer steps of a stage; `scheduler.py` has the schedulers; `initialize_path.py` fits the path through intermediate images before the first stage; `checks.py` has the input checks of the optimization. |
| `tools/` | Shared helpers: `images.py` (reading the structures), `ase.py` (periodic wrapping, neighbor lists, conversion to `ase.Atoms`), `configs.py` and `arg_parser.py` (the YAML file and command line of `examples/run.py`), `registry.py` (the registration code the five `register_*` functions share), and `checks.py` (the input checks of these files). |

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
- **The TS search.** `TSSearch.ts_search` in `path/ts_search.py`, the
  `BasePath.ts_search` method. It reads
  the energies that `integrate_path` recorded at its quadrature points (a
  `SamplesCache`), or evaluates the path at the points you give it, stores
  the result as `path.ts` (a `TSResult`), and `PathOptimizer.optimization_step` calls it after
  every integral.
- **Schedules.** `optimization/scheduler.py`: `build_scheduler` builds a
  scheduler from its settings dict, `ScheduledValue` holds a number that a
  scheduler changes, and `Anneal` is popcornn's own scheduler.
  `PathOptimizer.__init__` collects every scheduled value of a stage (the
  loss weights and the envelope's parameters) in its `scheduled_values`, and
  `optimization_step` steps them once per iteration.
