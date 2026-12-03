# Configuration reference

Popcornn reads a YAML config split into two top-level sections:

```yaml
initialization_params:
  # ... how to set up the path
optimization_params:
  - # ... first optimization stage
  - # ... second optimization stage
  - # ...
```

The `examples/run.py` driver passes `initialization_params` to
`Popcornn(...)` and unpacks `optimization_params` (a list) into
`Popcornn.optimize_path(*params)`. You can mirror this from your own
Python code; see [Getting Started](getting-started.md).

## `initialization_params`

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `images` | `str` or list | required | Path to an `xyz`/`traj`/`json`/`npy`/`pt` file, or a list of ASE `Atoms` objects, or a 2D coordinate list. First frame is the reactant, last is the product. Intermediate frames are non-fixed guesses the path is fitted through. |
| `unwrap_positions` | `bool` | `True` | For periodic systems, unwrap the product against the reactant using the minimum-image convention. Disable if any atom moves more than half a cell. |
| `path_params` | `dict` | `{}` | See below. |
| `track_loss` | `bool` | `False` | Run a detached scalar-loss integral each iteration (`∫L dt`). Required for the per-iteration `loss` column of the progress table. Costs one extra forward pass per iter. |
| `track_ts` | `bool` | `True` | Run the transition-state search, `path.ts_search`, each iteration and once at the end of each stage. Populates `path.ts_time`, `path.ts_energy`, `path.ts_force`, `path.ts_force_mag`, and `path.barrier`, which are `None` when the path has no TS (no peak between the endpoints higher than both; see [Advanced](advanced.md)). Required for the TS losses and for the per-iteration `barrier`, `force`, `ts_time` and `peaks` columns. This is the value for every stage that does not set its own `track_ts` (see below). Records the integrand values (whatever `record_evaluations` says) and costs one extra forward pass per iter. |
| `num_record_points` | `int` | `101` | Number of frames sampled along the optimized path by `get_discrete_path()`. |
| `device` | `str` or `None` | auto | `cuda` or `cpu`. `None` picks `cuda` if available. |
| `dtype` | `"float32"` or `"float64"` | `"float32"` | PyTorch dtype. |
| `seed` | `int` or `None` | `0` | RNG seed for reproducibility. `None` to skip seeding. |
| `log_path` | `str` or `None` | `None` | Directory for the per-stage metrics files `stage_<i>_metrics.jsonl` (one JSON row per iteration). See [Advanced](advanced.md#logging-per-iteration-state). |
| `log_file` | `str`, path, or `None` | `None` | Text file that also receives the progress table. Appended to; its folder is created if needed. |
| `quiet` | `bool` | `False` | Stop printing the progress table to the screen. With `log_file` set it goes only to the file; without it, popcornn leaves the output to your own `logging` configuration. |

### `path_params`

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `name` | `"mlp"` or `"linear"` | required | Path representation. See [Paths](paths.md). |
| `width` | `int` | `128` | (`mlp` only) Hidden layer width. The default is calibrated so `σ_min(J_path) ≈ 1`, which makes the [threshold derivation](derivation.md) system-independent. Don't change unless you know why. |
| `depth` | `int` | `2` | (`mlp` only) Number of `Linear` layers. `depth=2` is `Linear(1, width) → GELU → Linear(width, 3N)`. |
| `activation` | `str` | `"gelu"` | Any activation in `torch.nn` (case-insensitive). |

## `optimization_params`

`optimization_params` is a **list of dicts**. Each dict is one stage
of optimization. Common two-stage pattern:

1. A cheap repulsive stage to resolve atom clashes (geodesic
   interpolation).
2. The expensive MLIP stage that finds the actual transition state.

Each stage has four sub-blocks:

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `potential_params` | `dict` | `{}` | Energy model. See below. |
| `integrator_params` | `dict` | `{}` | Path-integral and loss settings. See below. |
| `optimizer_params` | `dict` | `{}` | Adam / scheduler / convergence settings. See below. |
| `num_optimizer_iterations` | `int` | `1000` | Hard iteration cap. Actual run usually stops earlier when the convergence trigger fires. |
| `track_ts` | `bool` | the `initialization_params` value | Whether this stage runs the TS search, each iteration and at its end, and may use a TS loss. Overrides `initialization_params.track_ts` for this stage. With it off, the stage-end line shows `barrier=—  ts_force_norm=—`, the path's TS fields are cleared, and `get_ts()` raises `ValueError` if this is the last stage. Turn it off in geodesic interpolation stages, which have no meaningful TS. |

### `potential_params`

| Key | Description |
| --- | --- |
| `name` | One of: `wolfe_schlegel`, `muller_brown`, `schwefel`, `constant`, `sphere`, `lennard_jones`, `repel`, `morse`, `harmonic`, `mace`, `newtonnet`, `ani`, `leftnet`, `orb`, `escaip`, `uma`, `chgnet`. See [Potentials](potentials.md). |

Each potential takes its own extra keys (e.g. UMA needs `model_name`
and `task_name`; NewtonNet needs a `model_path`).

### `integrator_params`

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `path_integrand_names` | `str` or list | `None` | Per-point integrand (or list of them). Options: `geodesic`, `pvre`, `pvre_squared`, `pvre_huber`, `pvre_pseudo_huber`, `pvre_mag`, `vre`, `vre_error`, `E`, `E_mean`, `F_mag`, or a name added with `register_integrand`. See [Loss functions](loss-functions.md) and [Custom integrands](custom-integrands.md). |
| `path_integrand_scales` | float or list | `1.0` | Per-term weighting when `path_integrand_names` is a list. |
| `path_integrand_kwargs` | `dict` | `{}` | Per-term constructor kwargs, e.g. `{pvre_pseudo_huber: {delta: 0.05}}`. |
| `path_integrand_schedulers` | `dict` | `{}` | Per-term schedulers of `path_integrand_scales`, keyed by name, e.g. `{vre: {name: anneal, end_value: 0.1, total_iters: 100}}`; each starts from the term's scale. See [Scheduler dict](#scheduler-dict). |
| `integration_envelope` | `dict` or `None` | `None` | The integration envelope, a weight in time on the path integral: `name` (`sine`, `poly`, `gauss`, `sine_gauss`, or a name added with `register_integration_envelope`), `strength`, the envelope's parameters (`order` for `poly`, `variance` for `gauss` and `sine_gauss`), and `schedulers` of these, keyed by parameter. `None` weights every time by 1. See [Advanced](advanced.md#integration-envelope), and [Custom envelopes](advanced.md#custom-envelopes) to write your own. |
| `method` | `str` | `"gk7"` | Adaptive Gauss–Kronrod rule. `gk7` is 7-point, the popcornn default. |
| `rtol` | `float` | `0.5` | Relative tolerance. |
| `atol` | `float` | `2.5e-3` | Absolute tolerance. |
| `norm` | `"2"` or `"max"` | `"2"` | Vector norm used both to reduce the integrated gradient to the scalar convergence signal (compared against `threshold`) and as padaquad's panel accept/reject norm. `"2"` is the L2 norm `|g|_2`; `"max"` is the L∞ norm. Quote it in YAML (`norm: '2'`) so it parses as a string. |
| `max_batch` | `int` or `None` | `None` | Max number of points passed to the path and potential in one call (with `integrate_gradient: true` it limits per-call memory, not the total). `None` lets padaquad find it on the first call (test calls of 10, 100 and 1,000 points, then it grows the batch until a call runs out of memory, then backs off) and reuse it on every later call; a size reduced after an out-of-memory error is kept for the rest of the stage. Pin it on a CPU. See [Memory & OOM](memory-and-oom.md). |
| `initial_mesh` | list of `[t]` or `None` | `None` | Starting mesh of each integral's first call: increasing times, for example `[[0.0], [0.3], [0.7], [1.0]]`, cut or extended to the integration bounds. Later calls start from the previous call's refined mesh as usual. `None` lets padaquad draw a random starting mesh, so a run then depends on the random seed and on how padaquad draws the mesh; a fixed mesh removes both. padaquad rejects a mesh that is not increasing. |
| `trade_speed_for_memory` | `bool` | `true` | Compute the quadrature once `evaluation_buffer` bytes of integrand values are waiting and move them off the GPU, so the GPU holds at most the buffer plus one call's values instead of a refinement pass's. Never changes the result. Ignored with `integrate_gradient: false`. See [Memory & OOM](memory-and-oom.md#memory-options). |
| `evaluation_buffer` | `int` or `None` | `5368709120` (5 GiB) | With `trade_speed_for_memory: true`, bytes of integrand values that may wait on the GPU before their quadrature is computed. A pass that fits is integrated once; `None` computes it after every call (least memory, about 0.2 ms per call). Ignored with `integrate_gradient: false`. See [Memory & OOM](memory-and-oom.md#memory-options). |
| `result_device` | `str` or `None` | `cpu` | Where the integrand values of accepted panels and the per-panel results are stored; `None` keeps them on the integration device. See [Memory & OOM](memory-and-oom.md#memory-options). |
| `record_evaluations` | `bool` | `true` | Keep the integrand values of accepted panels. popcornn does not read them, so `false` saves memory for very large systems, but the next call's starting mesh is built with padaquad's `power_law` merge rule. Always on while `track_ts` is on. See [Memory & OOM](memory-and-oom.md#memory-options). |
| `runtime_checks` | `bool` | `false` | padaquad's checks while integrating (padaquad's default is `true`): raise naming the points where the integrand is NaN or Inf, and check padaquad's own bookkeeping once per call. `false` skips them, saving time and temporary arrays as large as a call's output; a NaN or Inf value then reaches the gradient. Turn it on to find where a path or potential produces NaN or Inf. |

### `optimizer_params`

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `optimizer` | `dict` | required | `{"name": "<torch.optim class>", ...kwargs}`. Names are case-insensitive (`adam`, `sgd`, `lbfgs`, …). All extra keys forward to the optimizer constructor (`lr`, `weight_decay`, …). |
| `lr_scheduler` | `dict` or `None` | `None` | A scheduler of the learning rate; see [Scheduler dict](#scheduler-dict). |
| `threshold` | `float` or `None` | `None` | `|g|_2` convergence trigger. `None` disables the trigger and runs the full `num_optimizer_iterations`. See [Convergence](convergence.md) for the derivation. |
| `patience` | `int` | `1` | Number of consecutive iterations the trigger must hold before the stage exits. |
| `start_threshold_after` | `int` or `None` | `None` | The iteration (counting from 0) from which the `threshold` check runs. `None` starts it once every scheduled loss weight and integration-envelope parameter has stopped changing; a schedule that never stops (for example `cosineannealinglr`) needs it set when `threshold` is set. A start at or after `num_optimizer_iterations` logs a warning, since the check can then never end the stage. See [Advanced](advanced.md#schedulers). |
| `ts_time_loss` | `dict` or `None` | `None` | The TS loss: integrands evaluated at the predicted transition-state time each iteration. Keys: `names` (required; a name or list, for example `F_mag` or `E`, built-in or [registered](custom-integrands.md)), `scales` (weights, default all `1.0`), `kwargs` (constructor arguments per name) and `schedulers` (a [scheduler](#scheduler-dict) of the weight per name). Needs `track_ts` on in the stage, else `ValueError`. It is optimized but never used for the convergence check, so a large weight can keep the stage from converging. See [Advanced](advanced.md#transition-state-losses). |
| `ts_region_loss` | `dict` or `None` | `None` | The TS region loss: integrands integrated over a window around the predicted transition-state time each iteration. Keys: `names` (required, as for `ts_time_loss`), `window` (required: `{name: fixed, half_width: h}`, `{name: samples, n_samples: k}`, `{name: energy, delta_energy: dE}` or `{name: barrier_fraction, fraction: a}`), `scales` (default all `1.0`), `kwargs`, `schedulers`, `rtol` (default `0.01`) and `atol` (default `0.0`) of the region integral. Needs `track_ts` on in the stage, else `ValueError`. Never used for the convergence check. See [Advanced](advanced.md#ts-region-loss). |

#### Scheduler dict

A scheduler has the form:

```yaml
path_integrand_schedulers:
  pvre:
    name: cosineannealinglr   # any torch.optim.lr_scheduler class, or anneal
    T_max: 100
```

`name` is any class of `torch.optim.lr_scheduler` (case-insensitive)
except `reducelronplateau`, popcornn's `anneal` (`end_value`,
`total_iters`, `shape`), or a class added with `register_scheduler`
(example in [Custom schedulers](advanced.md#custom-schedulers));
every other key is passed to the class's constructor, so each class
takes its own arguments (`T_max`, `gamma`, `milestones`, …). The
scheduled value starts from its configured value (the scale, parameter
or learning rate). Every scheduler steps once per optimization
iteration, and each stage restarts them. See
[Advanced](advanced.md#schedulers).

## Shipped example: `gg3.yaml`

The current production config for the 13-atom organic `gg3` reaction
(UMA potential):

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
      rtol: 0.5
      atol: 0.05
    optimizer_params:
      optimizer:
        name: adam
        lr: 5.0e-3
      threshold: 0.1
    num_optimizer_iterations: 1000
    track_ts: false
  - potential_params:
      name: uma
      model_name: uma-s-1p1
      task_name: omol
    integrator_params:
      path_integrand_names: pvre_pseudo_huber
      path_integrand_kwargs:
        pvre_pseudo_huber:
          delta: 0.05
      rtol: 0.5
      atol: 2.5e-3
    optimizer_params:
      optimizer:
        name: adam
        lr: 5.0e-3
      threshold: 5.0e-3
    num_optimizer_iterations: 1000
```

Two stages:

1. **Stage 1 (clash resolution).** `repel` + `geodesic`, `threshold =
   0.1`, `atol = threshold/2 = 0.05`. Triggers when `|g|_2` drops
   below 0.1 — a geometric check, not a chemistry one. `track_ts:
   false`, since the repulsive potential has no meaningful TS.
2. **Stage 2 (saddle search).** UMA-driven, `pvre_pseudo_huber` with
   $\delta = 0.05$, `threshold = 5e-3`. All numbers come from the
   $F_2^{\text{target}} = 0.05$ derivation chain in
   [Convergence](convergence.md): $\delta = F_2 \cdot 1 = 0.05$,
   `threshold` $= \delta \cdot 2 \cdot \sigma_{\min} \cdot F_2 \approx
   0.05 \cdot 2 \cdot 1 \cdot 0.05 = 5\!\times\!10^{-3}$.

Defaults fill in the rest: `method=gk7`, `norm='2'`, `patience=1`,
no LR scheduler, `width=128` for the path-MLP.
