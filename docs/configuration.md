# Configuration reference

A popcornn run is set up by two groups of settings. In a YAML
configuration file they are the two top-level sections:

```yaml
initialization_params:
  # ... the images and the path
optimization_params:
  - # ... first optimization stage
  - # ... second optimization stage
  - # ...
```

The example script `examples/run.py` reads such a file with
`popcornn.tools.import_run_config`, passes `initialization_params` to the
constructor `Popcornn(...)`, and passes the list `optimization_params`, one
dict per stage, to `Popcornn.optimize_path(*stages)`. A *stage* is one
round of optimization with its own potential, loss and optimizer settings;
stages run in order, and each starts from the path the previous one ended
with. For atomic systems the script writes the final path to
`popcornn_path.xyz` and the transition state (TS) to `popcornn_ts.xyz`;
for the two-dimensional analytic potentials it draws the path on the
potential's contours in `popcornn_path.pdf`. All three files go to the
current directory. The same dicts work from your own Python code; see
[Getting started](getting-started.md).

This page lists every setting once. Longer explanations live on the pages
it links to. Units: for atomic systems popcornn uses ASE's units, so
positions are in Å, energies in eV and forces in eV/Å; the analytic
two-dimensional potentials are unitless. The *path parameter* `t` labels
points along the path from 0 (reactant) to 1 (product); it is not physical
time.

## `initialization_params`

These are the arguments of `Popcornn(...)`.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `images` | `str` or list | required | The input structures: the reactant first, the product last, and optional intermediate structures between them, all with the same atoms. One of: the name of an `.xyz` or `.traj` file (read with ASE), a `.json` file (a list of coordinate lists), a `.npy` file (an array of coordinates) or a `.pt` file (a tensor of coordinates); a list of `ase.Atoms`; or a list of coordinate lists, as for the two-dimensional potentials. A relative file name is read from the current directory. With intermediate images, the path is first fitted through them at evenly spaced values of `t`; they are a starting guess, not fixed points of the final path. |
| `unwrap_positions` | `bool` | `true` | For periodic `ase.Atoms` images only: move each atom of each image, by whole cell vectors, to the periodic copy closest to the same atom in the previous image (the minimum-image convention), so that no atom appears to jump across the cell. The `ase.Atoms` objects you pass are changed in place. Turn it off, and unwrap the images yourself, if an atom really moves more than half a cell between two consecutive images. |
| `path_params` | `dict` | required | The path representation. See [`path_params`](#path_params). Leaving it out raises `ValueError`. |
| `track_loss` | `bool` | `false` | Also compute the loss itself (the path integral) at every iteration, for the `loss` column of the progress table and the metrics file. The optimizer needs only the loss's gradient, so with the default `integrate_gradient: true` this is a second numerical integral per iteration, with its own tolerances `loss_rtol` and `loss_atol` (see [`integrator_params`](#integrator_params)). The loss never affects the optimization or the convergence check. |
| `track_ts` | `bool` | `true` | Run the TS search at every iteration and once at the end of each stage (see [How the TS is found](advanced.md#how-the-ts-is-found)). It is needed for `get_ts()`, for the TS losses, and for the `barrier`, `force`, `ts_time` and `peaks` columns of the progress table. It costs one evaluation of the path and potential at a few points per iteration, and makes every integral compute the energies, forces and velocities even when the integrands do not need them. This is the value of every stage that does not set its own `track_ts`. |
| `num_record_points` | `int` | `101` | The number of evenly spaced points from `t = 0` to `t = 1` that `get_discrete_path()` returns when called without an argument. |
| `device` | `str` or `null` | `null` | Where the path, the potential and the integrals run, for example `cuda`, `cuda:1` or `cpu`. `null` uses `cuda` when a GPU is available and `cpu` otherwise. |
| `dtype` | `str` | `float32` | The floating-point precision, `float32` or `float64`. Anything else raises `ValueError`. `float64` doubles the memory of every tensor. |
| `seed` | `int` or `null` | `0` | Seed of PyTorch's global random number generator, which sets the path network's starting weights and the integrator's random starting mesh (unless `initial_mesh` is set). `null` leaves the generator as it is, so runs differ. A run on a GPU can still differ slightly from run to run, because some GPU operations are not deterministic. |
| `log_path` | `str` or `null` | `null` | Folder for the per-stage metrics files `stage_<i>_metrics.jsonl`, one line of JSON per iteration. An existing file of the same name is overwritten. See [Logging per-iteration state](advanced.md#logging-per-iteration-state). |
| `log_file` | `str` or `null` | `null` | Text file that also receives the progress table. It is appended to, and its folder is created if needed. |
| `quiet` | `bool` | `false` | Do not print the progress table to the screen. With `log_file` set it then goes only to the file; without it, popcornn leaves the output to your own `logging` configuration. |

### `path_params`

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `name` | `str` | required | The path representation: `mlp` (the neural-network path that the examples use), `linear` (the straight line from reactant to product, which has nothing to optimize), or one of the experimental neural-network variants `softmax`, `planted_softmax` and `soft_one_hot`. Case-insensitive. See [Paths](paths.md). |
| other keys | | | The representation's own settings. For `mlp`: `width` (default `128`), `depth` (default `2`), `activation` (default `gelu`) and `kappa` (default `1.0`). These defaults are part of the convergence recipe; change any of them only together with `threshold` (see [Changing the path network](convergence.md#changing-the-path-network)). [Paths](paths.md) describes every representation's settings. |

## `optimization_params`

`optimization_params` is a list of dicts, one per stage. A common pattern
has two stages:

1. A cheap stage on the `repel` potential with the `geodesic` integrand,
   which removes atom clashes from the starting path (geodesic
   interpolation; see [Loss functions](loss-functions.md#geodesic)).
2. The stage on a machine-learned interatomic potential (MLIP) that finds
   the TS.

A stage dict has these keys; any other key raises `TypeError`.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `potential_params` | `dict` | required | The potential. See [`potential_params`](#potential_params). Leaving it out, or its `name`, raises `ValueError`. |
| `integrator_params` | `dict` | required | The integrands of the loss and the numerical integration. See [`integrator_params`](#integrator_params). |
| `optimizer_params` | `dict` | required | The optimizer, the convergence check and the TS losses. See [`optimizer_params`](#optimizer_params). |
| `num_optimizer_iterations` | `int` | `1000` | The most iterations (optimizer steps) the stage runs. It usually ends earlier when the convergence check fires. |
| `track_ts` | `bool` | the `initialization_params` value | Whether this stage runs the TS search and may use a TS loss. With it off, the stage clears any TS found by an earlier stage, its stage-end line shows `barrier=—  ts_force_norm=—`, and `get_ts()` raises `ValueError` if this is the last stage. Turn it off in geodesic interpolation stages, whose `repel` potential has no meaningful TS. A value that is not `true` or `false` raises `TypeError`. |
| `ts_search_rtol`, `ts_search_atol` | `float` or `null` | `null` | The relative and absolute tolerances of the integral that the TS search at the end of the stage reads its points from (see `rtol` and `atol` under [`integrator_params`](#integrator_params)). Setting either one runs that integral on a copy of the stage's integrator, which starts from `initial_mesh` rather than from the stage's last mesh; its error test, like the stage's, is on the gradient of the loss. The TS search at each iteration reads the points of that iteration's gradient integral, so these settings do not change it. `null` uses the stage's `rtol` and `atol`. Both apply only with `track_ts` on. |

### `potential_params`

| Key | Description |
| --- | --- |
| `name` | Required, case-insensitive. Analytic surfaces: `muller_brown`, `wolfe_schlegel`, `schwefel`, `sphere`, `constant`. Pair potentials for atoms: `lennard_jones`, `morse`, `harmonic`, `repel`. MLIPs: `uma`, `mace`, `newtonnet`, `leftnet` (or `left`), `orb`, `escaip`, `ani`. Any other name raises `ValueError`. |
| other keys | The potential's own settings, for example `model_name` and `task_name` for `uma`, or `model_path` for `mace` and `newtonnet`. See [Potentials](potentials.md). |

### `integrator_params`

popcornn computes the loss and its gradient by *quadrature*: numerical
integration that evaluates the integrand at a set of points along `t` and
sums them with weights. It uses *adaptive quadrature*, which splits the
range of `t` into pieces (*panels*) and keeps splitting a panel until the
estimated error on it is small enough, so that more points go where the
integrand changes quickly. The quadrature comes from the
[padaquad](https://github.com/khegazy/padaquad) package.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `path_integrand_names` | `str` or list | required | The integrand of the loss, or a list of integrands whose weighted sum is integrated: `pvre`, `pvre_pseudo_huber`, `pvre_huber`, `pvre_squared`, `pvre_mag`, `vre`, `vre_error`, `geodesic`, `E`, `F_mag`, or a name added with `register_integrand`. Each name may appear once. See [Loss functions](loss-functions.md) and [Custom integrands](custom-integrands.md). Leaving it out raises `ValueError` at the first iteration. |
| `path_integrand_scales` | `float` or list | all `1.0` | The weight of each integrand, one per name. |
| `path_integrand_kwargs` | `dict` | `{}` | Constructor arguments per integrand name, for example `{pvre_pseudo_huber: {delta: 0.05}}`. A key that is not in `path_integrand_names` raises `ValueError`. |
| `path_integrand_schedulers` | `dict` | `{}` | A scheduler of each weight, keyed by integrand name, for example `{vre: {name: anneal, end_value: 0.1, total_iters: 100}}`; each starts from the name's scale. See [Scheduler dict](#scheduler-dict). |
| `integration_envelope` | `dict` or `null` | `null` | A weight on the path integral that depends on `t`, used to emphasize the ends of the path early in a stage. Keys: `name` (`sine`, `poly`, `gauss`, `sine_gauss`, or a name added with `register_integration_envelope`), `strength`, the envelope's own parameters (`order` for `poly`; `variance` for `gauss` and `sine_gauss`) and `schedulers` of these, keyed by parameter. `null` weights every `t` by 1. See [Integration envelope](advanced.md#integration-envelope). |
| `method` | `str` | `gk7` | The quadrature rule on each panel: where in the panel the integrand is evaluated, with which weights, and how the error is estimated. `gk7` is the Gauss–Kronrod rule with 7 points per panel; its error estimate is the difference from the 3-point Gauss rule, which uses 3 of the same points. The example configurations all use `gk7`. padaquad also offers `gk15`, `gk21` and `gk31` (more points per panel), the Clenshaw–Curtis rules `cc5` to `cc65`, and the Runge–Kutta rules `adaptive_heun`, `fehlberg2`, `bosh3` and `dopri5`. |
| `rtol` | `float` | `1.0` | Relative tolerance of the gradient integral. Each panel is accepted on its own once the norm of its error estimate is below the larger of `atol` and `rtol` times the norm of the current estimate of the whole integral, so the error of the whole integral can be several times that. At `1.0` the gradient norm that the convergence check reads is noisy near convergence. A smaller value costs more points per iteration (about 1.7 times at `0.1` in a Müller–Brown test) and did not make the stopping iteration less variable there. See [Convergence](convergence.md#integrator-tolerances) for why the default is 1, and [If a stage does not converge](convergence.md#if-a-stage-does-not-converge). |
| `atol` | `float` | `0.0` | Absolute tolerance of the gradient integral; see `rtol`. |
| `norm` | `str` | `'2'` | The vector norm of the gradient: `'2'` is the Euclidean (L2) norm and `'max'` the largest absolute entry (L∞ norm). It is used both in the accept test above and to reduce the gradient to the single number that the convergence check compares with `threshold`. Quote it in YAML (`norm: '2'`) so that it is read as a string; any other value, the number 2 included, raises `ValueError`. |
| `integrate_gradient` | `bool` | `true` | How the gradient is computed. `true` integrates the gradient itself: at each point the integrand is the gradient of the loss with respect to the path's parameters, so the quadrature places its points where the gradient changes quickly. `false` integrates the loss and then differentiates the integral (PyTorch's automatic differentiation of the weighted sum of point values that forms the integral), so the points go where the loss changes quickly and `track_loss` costs nothing extra. Both give the same gradient up to the integration error. `false` needs much less memory per call, but `rtol` and `atol` then bound the error of the loss, not of the gradient; see [What one call costs](memory-and-oom.md#what-one-call-costs). |
| `max_iter` | `int` | `5` | The most times any one panel may be split, after which it is accepted even if it fails the tolerance. This bounds the work on an integrand whose error estimate never gets small enough, for example around the corners of `pvre`. |
| `loss_rtol` | `float` | `0.0` | Relative tolerance of the `track_loss` integral, independent of `rtol`. |
| `loss_atol` | `float` | `1e-4` | Absolute tolerance of the `track_loss` integral, independent of `atol`. These tolerances are usually tighter than the gradient's, so the loss integral can use more points than the gradient integral. With the defaults, padaquad often logs "The integral did not converge" for this integral (5 times in 20 Müller–Brown iterations, measured on a CPU); the warning concerns only the reported loss, and `loss_atol: 1.0e-2` removed it there. |
| `max_batch` | `int` or `null` | `null` | The most points passed to the path and potential in one call. `null` lets padaquad choose: it starts small, grows the batch by factors of 10 while more points are waiting, and keeps a smaller size once a call runs out of memory; each integral starts from the size the previous one ended with. Set it on a CPU. See [`max_batch`](memory-and-oom.md#2-max_batch). |
| `initial_mesh` | list or `null` | `null` | The starting panel boundaries of the first integral of the stage: increasing values of `t`, for example `[[0.0], [0.3], [0.7], [1.0]]`, cut or extended to the integration bounds. Later integrals start from the previous integral's refined panels as usual. `null` lets padaquad draw a random starting mesh, so a run then depends on the random seed; a fixed mesh removes that dependence. A mesh that is not increasing raises `ValueError`. |
| `trade_speed_for_memory` | `bool` | `true` | Hold fewer integrand values in GPU memory at once, at some cost in time. Never changes the result. See [Memory options](memory-and-oom.md#memory-options). |
| `evaluation_buffer` | `int` or `null` | `5368709120` (5 GiB) | With `trade_speed_for_memory: true`, the bytes of integrand values that may wait on the GPU. See [Memory options](memory-and-oom.md#memory-options). |
| `result_device` | `str` or `null` | `cpu` | Where the integrand values of accepted panels are stored. See [Memory options](memory-and-oom.md#memory-options). |
| `record_evaluations` | `bool` | `true` | Keep the integrand values of accepted panels. Always on while `track_ts` is on. See [Memory options](memory-and-oom.md#memory-options). |
| `runtime_checks` | `bool` | `false` | padaquad's checks while integrating: raise `ValueError` naming the points where the integrand is NaN or infinite, and check padaquad's own bookkeeping once per call. `false` skips them, which saves time and temporary memory as large as one call's output; a NaN or infinite value then reaches the gradient unnoticed. Turn it on to find where a path or potential produces NaN or infinite values. |

### `optimizer_params`

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `optimizer` | `dict` | required | The optimizer: `{name: <class of torch.optim>, <argument>: <value>, ...}`, for example `{name: adam, lr: 0.01}`. The name is case-insensitive (`adam`, `sgd`, `adamw`, ...); an unknown name raises `ValueError`, which lists the names. The other keys go to the class, for example `lr`, the *learning rate*, which sets the size of each step in the path's parameters. Leaving `optimizer` out raises `ValueError`. |
| `lr_scheduler` | `dict` or `null` | `null` | A scheduler of the learning rate; see [Scheduler dict](#scheduler-dict). `null` keeps it constant. |
| `threshold` | `float` or `null` | `null` | The convergence threshold on the norm (taken with `integrator_params.norm`) of the path integral's gradient with respect to the path's parameters; it is not a force. The stage ends once that norm is below `threshold` on `patience` consecutive iterations, counted from `start_threshold_after`. `null` turns the check off, and the stage runs all `num_optimizer_iterations`. Any other value that is not a finite number above 0 raises `ValueError`. See [Convergence](convergence.md). |
| `patience` | `int` | `1` | The number of consecutive iterations the norm must stay below `threshold`. Above 1, a stage is much less likely to stop at `rtol: 1.0`; see [How to pick `patience`](convergence.md#how-to-pick-patience). A value that is not an integer of at least 1 raises `ValueError`. |
| `start_threshold_after` | `int` or `null` | `null` | The iteration (counting from 0) from which the `threshold` check runs. `null` starts it once every scheduled loss weight and integration-envelope parameter has stopped changing. A schedule that never stops (for example `cosineannealinglr`), or whose end popcornn cannot tell (`lambdalr`, `multiplicativelr`, or a class added with `register_scheduler`), needs it set when `threshold` is set, otherwise building the stage raises `ValueError`. A start at or after `num_optimizer_iterations` logs a warning, since the check can then never end the stage. See [Schedulers](advanced.md#schedulers). |
| `ts_time_loss` | `dict` or `null` | `null` | The TS loss: integrands evaluated at the TS found at each iteration. Keys: `names` (required), `scales`, `kwargs` and `schedulers`. Needs `track_ts` on in the stage, otherwise `ValueError`. See [Transition-state losses](advanced.md#transition-state-losses). |
| `ts_region_loss` | `dict` or `null` | `null` | The TS region loss: integrands integrated over a window around the TS. Keys: `names` and `window` (both required), `scales`, `kwargs`, `schedulers`, `rtol` (default `0.01`) and `atol` (default `0.0`). Needs `track_ts` on in the stage, otherwise `ValueError`. See [TS region loss](advanced.md#ts-region-loss). |

A key that is not in this table raises `TypeError`, and so does an unknown
key inside `ts_time_loss` or `ts_region_loss`.

#### Scheduler dict

A *scheduler* is a rule that changes a value once per iteration. Every
value popcornn can schedule (the learning rate, the weight of each
integrand, the integration envelope's parameters) takes a dict of the same
form:

```yaml
path_integrand_schedulers:
  pvre:
    name: cosineannealinglr   # any torch.optim.lr_scheduler class, or anneal
    T_max: 100
```

`name` is any class of `torch.optim.lr_scheduler` (case-insensitive)
except `reducelronplateau`, popcornn's `anneal` (`end_value`,
`total_iters`, `shape`), or a class added with `register_scheduler`
(example in [Custom schedulers](advanced.md#custom-schedulers)). Every
other key is passed to the class's constructor, so each class takes its
own arguments (`T_max`, `gamma`, `milestones`, ...). The scheduled value
starts from its configured value (the scale, the parameter or the
learning rate). Every scheduler steps once per iteration, and each stage
restarts them. See [Schedulers](advanced.md#schedulers) for the details.

## Shipped example: `gg3.yaml`

`examples/configs/gg3.yaml` finds the TS of a 13-atom organic reaction
(`gg3`) on the UMA potential. Run it from the `examples` folder, since the
image file name is relative: `python run.py --config configs/gg3.yaml`.

```yaml
initialization_params:
  images: configs/gg3.xyz
  path_params:
    name: mlp
    width: 128
    depth: 2
    activation: gelu
  track_loss: true
  track_ts: true
  num_record_points: 101
  device: cuda
  dtype: float32
  seed: 0
optimization_params:
  - potential_params:
      name: repel
    integrator_params:
      path_integrand_names: geodesic
      rtol: 1.0
    optimizer_params:
      optimizer:
        name: adam
        lr: 0.01
      threshold: 0.1
    num_optimizer_iterations: 1000
    track_ts: false  # no TS search while interpolating
  - potential_params:
      name: uma
      model_name: uma-s-1p1
      task_name: omol
    integrator_params:
      path_integrand_names: pvre
      rtol: 1.0
    optimizer_params:
      optimizer:
        name: adam
        lr: 0.01
      threshold: 0.1
    num_optimizer_iterations: 1000
```

The two stages:

1. **Removing clashes.** The `repel` potential with the `geodesic`
   integrand moves the path away from configurations where atoms overlap.
   Its `threshold: 0.1` is an empirical value, not derived from a target
   force, since the recipe of [Convergence](convergence.md) holds for
   `pvre` only. `track_ts` is off, since the repulsive potential has no
   meaningful TS.
2. **Finding the TS.** The `pvre` integrand on UMA. `threshold: 0.1`
   (a bound on the gradient norm, not a force) corresponds to about
   0.05 eV/Å for the Euclidean norm of the force over all coordinates at
   the TS, which is stricter than an fmax (largest force on one atom) of
   0.05 eV/Å (see [force norm](glossary.md#force-norm)), with
   `rtol: 1.0` and the default `atol: 0.0`; [Convergence](convergence.md)
   explains where these numbers come from and how approximate they are.

The defaults fill in the rest: `method: gk7`, `norm: '2'`, `patience: 1`,
no learning-rate scheduler, and no TS losses.
