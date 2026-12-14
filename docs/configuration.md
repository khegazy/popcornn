(configuration-reference)=
# Configuration reference

Every setting of a popcornn run, one entry per key. The entries are generated
from the docstrings of the functions that receive each section, so they always
match the installed version. Link to any entry by its full name, for example
{confval}`optimizer_params.threshold`.

A run has two parts. In a YAML file they are the two top-level sections:

```yaml
initialization_params:      # passed to Popcornn(...)
  images: configs/gg3.xyz
  path_params: {name: mlp}
optimization_params:        # passed to Popcornn.optimize_path(*stages)
  - potential_params: {name: repel}        # stage 0
    integrator_params: {loss_names: geodesic}
    optimizer_params: {optimizer: {name: adam, lr: 0.01}, threshold: 0.1}
    track_ts: false
  - potential_params: {name: uma, model_name: uma-s-1p1, task_name: omol}
    integrator_params: {loss_names: pvre}
    optimizer_params: {optimizer: {name: adam, lr: 0.01}, threshold: 0.1}
```

In Python the same dicts are passed directly:

```python
from popcornn import Popcornn
from popcornn.tools import import_run_config

config = import_run_config("config.yaml")
run = Popcornn(**config["initialization_params"])
converged = run.optimize_path(*config["optimization_params"])
```

Reading the entries:

- **YAML and Python values.** The entries use Python's spelling. In YAML,
  `None` is `null`, `True` and `False` are `true` and `false`, and a string
  that looks like a number, such as the norm `'2'`, must be quoted.
- **Units.** Atomic systems use ASE's units: positions in Å, energies in eV,
  forces in eV/Å. The two-dimensional analytic surfaces are unitless.
- **The path parameter `t`** runs from 0 at the reactant to 1 at the product.
  It labels points along the path; it is not physical time.
- **Unknown keys are errors.** A misspelled key in any section raises
  `TypeError`: in `initialization_params` when `Popcornn(...)` is called, and
  in a stage (its own keys, `potential_params`, `integrator_params`,
  `optimizer_params`, or a TS-loss dict) when the stage is built, before its
  first iteration. The message names where the key sits
  (`initialization_params`, `integrator_params`,
  `integrator_params.loss_kwargs.bond_length`, `optimizer_params.ts_time_loss`,
  ...), the component, the valid keys and, when one is close, a suggestion such
  as `did you mean 'max_batch'?`. A required key that is missing raises an
  error that names it in the same way. Where the config sets something that
  would be ignored, popcornn raises an error (`loss_scales`, `loss_kwargs` or
  `loss_schedulers` without `loss_names`) or logs a warning (`ts_search_rtol`
  or `ts_search_atol` in a stage with `track_ts` off, `start_threshold_after`
  with no `threshold`, `optimize_path` called with no stages).

(initialization_params)=
## `initialization_params`

The arguments of {class}`~popcornn.Popcornn`: the input structures, the path
representation, and the settings shared by every stage.

```{popcornn-config} popcornn.Popcornn
:prefix: initialization_params
```

(path_params)=
### `path_params`

The path representation. `name` picks it, and every other key is passed to
that representation's class: see {doc}`reference/paths` for each class's
keys, such as `width` and `depth` of {class}`~popcornn.path.MLP`.

```{popcornn-config} popcornn.path.get_path
:prefix: path_params
```

(optimization_params)=
## `optimization_params`

A list with one dict per *stage*. A stage is one round of optimization with
its own potential, loss and optimizer; stages run in order, and each starts
from the path the previous stage ended with. {doc}`user_guide/stages`
explains the usual two-stage recipe.

```{popcornn-config} popcornn.Popcornn._optimize
:prefix: optimization_params
:exclude: stage_idx
```

(potential_params)=
### `potential_params`

The energy model of the stage. `name` picks it, and every other key is passed
to that potential's class: see {doc}`reference/potentials` for each class's
keys, such as `model_name` and `task_name` of
{class}`~popcornn.potential.uma.UMA`. In Python, `calculator` can take the place of `name`: your own ASE calculator object (see {ref}`your-own-ase-calculator`).

```{popcornn-config} popcornn.potential.get_potential
:prefix: potential_params
```

(integrator_params)=
### `integrator_params`

The loss of the stage (which path losses are integrated along the path, and
with which weights) and the numerical integration that evaluates it.
popcornn integrates by *adaptive quadrature* from the
[padaquad](https://khegazy.github.io/padaquad/) package: it splits the range
of `t` into panels and keeps splitting a panel until its error estimate is
small enough. {doc}`user_guide/losses` describes the path losses.

```{popcornn-config} popcornn.integrator.PathIntegrator
:prefix: integrator_params
:exclude: track_loss, track_ts, device, dtype
```

(optimizer_params)=
### `optimizer_params`

The optimizer, its learning-rate schedule, the convergence check, and the
transition-state (TS) losses.

```{popcornn-config} popcornn.optimization.PathOptimizer
:prefix: optimizer_params
:exclude: path, integrator, track_ts
```

(scheduler-dict)=
## Scheduler dict

A *scheduler* changes a value once per iteration. Every value popcornn can
schedule (the learning rate {confval}`optimizer_params.lr_scheduler`, the
weight of each path loss {confval}`integrator_params.loss_schedulers`,
and the parameters of the {confval}`integrator_params.integration_envelope`)
takes a dict of the same form:

```yaml
loss_schedulers:
  vre:
    name: anneal        # popcornn's anneal, or a torch.optim.lr_scheduler class
    end_value: 0.0
    total_iters: 200
```

This one lowers the weight of a `vre` term from its configured scale to 0 over
200 iterations, then holds it there; the convergence check waits until then
({confval}`optimizer_params.start_threshold_after`). `name` is any class of
`torch.optim.lr_scheduler` except
`reducelronplateau`, popcornn's own {class}`~popcornn.optimization.Anneal`
(`anneal`), or a class added with
{func}`~popcornn.optimization.register_scheduler`. Every other key is passed to the
class's constructor. The scheduled value starts from its configured value,
every scheduler steps once per iteration, and each stage restarts them. See
{doc}`user_guide/schedules` for examples.
