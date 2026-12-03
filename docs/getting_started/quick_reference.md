# Quick reference

One page for readers who know what popcornn does and want the essentials:
a minimal run, the keys that matter, what comes back, what the errors mean,
and where each topic lives. Agents can also read the whole site as plain
text: it provides [`/llms.txt`](https://khegazy.github.io/popcornn/llms.txt)
(an index of the pages) and
[`/llms-full.txt`](https://khegazy.github.io/popcornn/llms-full.txt) (every
page in one file).

## Minimal run

Python ({class}`~popcornn.Popcornn`, then
{meth}`~popcornn.Popcornn.optimize_path` with one dict per stage):

```python
from popcornn import Popcornn

mep = Popcornn(
    images="my_reaction.xyz", path_params={"name": "mlp"}
)  # charge=0 spin=1 in each frame
converged = mep.optimize_path(
    {
        "potential_params": {
            "name": "uma",
            "model_name": "uma-s-1p1",
            "task_name": "omol",
        },
        "integrator_params": {"path_integrand_names": "pvre"},
        "optimizer_params": {
            "optimizer": {"name": "adam", "lr": 0.01},
            "threshold": 0.1,
        },
    }
)
ts = mep.get_ts()  # ase.Atoms with energy and forces
path = mep.get_discrete_path()  # list of ase.Atoms, positions only
```

YAML, run with `python run.py --config my.yaml` from a copy of
`examples/` (the file passes `initialization_params` to `Popcornn` and the
list `optimization_params` to `optimize_path`; load it yourself with
{func}`~popcornn.tools.import_run_config`):

```yaml
initialization_params:
  images: my_reaction.xyz      # reactant first, product last
  path_params: {name: mlp}
optimization_params:
  - potential_params: {name: repel}                 # optional clash-removal stage
    integrator_params: {path_integrand_names: geodesic}
    optimizer_params: {optimizer: {name: adam, lr: 0.01}, threshold: 0.1}
    track_ts: false
  - potential_params: {name: uma, model_name: uma-s-1p1, task_name: omol}
    integrator_params: {path_integrand_names: pvre}
    optimizer_params: {optimizer: {name: adam, lr: 0.01}, threshold: 0.1}
```

Before running: the reactant and product must be minima of the TS stage's
potential and settings ({ref}`relax-the-endpoints`), aligned, with the
same atoms in the same order; for UMA `omol`, set `charge` and `spin`
(multiplicity) in every frame's `atoms.info` ({ref}`tags-charge-and-spin`).

## Required keys

| Key | Why |
| --- | --- |
| {confval}`initialization_params.images` | The reactant, optional intermediates, and the product ({ref}`accepted-inputs`). |
| {confval}`path_params.name` | No default; `mlp` for every real run ({ref}`available-representations`). |
| {confval}`potential_params.name` | Per stage; plus that potential's own required keys, for example `model_name` and `task_name` for `uma` ({doc}`../user_guide/potentials`). |
| {confval}`integrator_params.path_integrand_names` | Per stage; without it the stage raises `ValueError` ({ref}`loss-functions`). |
| {confval}`optimizer_params.optimizer` | Per stage: a `torch.optim` class name and its arguments. |

## Keys you will change most

| Key | Change it when | Read |
| --- | --- | --- |
| {confval}`optimizer_params.threshold` | You target another TS force, use another path network, or another loss. | {ref}`choosing-threshold` |
| {confval}`integrator_params.rtol`, {confval}`integrator_params.atol` | Rarely; the recipe ties them to the threshold. | {ref}`integrator-tolerances` |
| {confval}`optimization_params.num_optimizer_iterations` | The force at the TS is still falling at the end of a stage. | {ref}`if-a-stage-does-not-converge` |
| {confval}`optimization_params.track_ts` | Off only in an interpolation stage followed by another stage. | {ref}`multi-stage-optimization` |
| {confval}`integrator_params.max_batch` | Out of memory, or any run on a CPU beyond the 2D surfaces. | {ref}`max-batch` |
| {confval}`initialization_params.device`, {confval}`initialization_params.dtype` | CPU runs; precision. | {ref}`cpu-offload` |
| {confval}`initialization_params.track_loss`, {confval}`initialization_params.log_path` | To see the loss, or to get a metrics file. | {ref}`logging-per-iteration-state` |
| {confval}`optimizer_params.lr_scheduler` | To decay the learning rate toward the end of a stage. | {ref}`schedulers` |
| {confval}`integrator_params.path_integrand_schedulers`, {confval}`integrator_params.integration_envelope` | To change the loss during a stage. | {doc}`../user_guide/schedules` |
| {confval}`optimizer_params.ts_time_loss`, {confval}`optimizer_params.ts_region_loss` | To act on the TS directly (the paper did not use them). | {ref}`transition-state-losses` |
| `width`, `depth`, `activation`, `kappa` in `path_params` | Rarely; each changes the threshold. | {ref}`sigma-min-other-settings` |

## What comes back

| Output | What it is |
| --- | --- |
| `optimize_path(...)` return value, also `mep.converged` | One bool per stage: True if the convergence check ended the stage. Not proof of a TS. |
| `mep.get_ts()` | The TS of the last stage's final path, on its potential: `ase.Atoms` with energy and forces (or a dict for bare coordinates). Raises `ValueError` without a TS. |
| `mep.get_discrete_path()` | The path at evenly spaced `t`, positions only. |
| `mep.path(t, return_energies=True)` | Energies (and forces) anywhere on the path, on the last stage's potential. |
| `mep.path.ts_force_mag` | fmax at the TS (the `force` column is the norm over all coordinates). |
| Progress table (stdout) | One row per iteration; `grad` is the gradient norm, not a force. |
| `<log_path>/stage_<i>_metrics.jsonl` | One JSON line per iteration with every logged value. |
| `popcornn_path.xyz`, `popcornn_ts.xyz`, `popcornn_path.pdf` | The files `examples/run.py` writes. |

Details: {ref}`output-structures`, {ref}`progress-table`,
{ref}`force-norm`.

## What the errors mean

| Error | Usual meaning | Read |
| --- | --- | --- |
| `TypeError` when a stage is built | A misspelled key in a stage dict, `optimizer_params`, or a TS-loss dict. | {ref}`configuration-reference` |
| `ValueError` from `get_ts()` | No TS: the last stage ran with `track_ts: false`, or the path has no peak above both endpoints. | {ref}`when-there-is-no-ts` |
| `ValueError` when images are read | The images differ in atoms, cell, `pbc`, constraints, tags, charge or spin, or use an unsupported constraint or file ending. | {doc}`../user_guide/structures` |
| `ValueError` about schedules with no end step | A schedule never stops changing; set `start_threshold_after`. | {ref}`convergence-waits-for-the-schedules` |
| `ValueError` for a TS loss | The stage runs with `track_ts` off. | {ref}`transition-state-losses` |
| `ValueError: optimizer got an empty parameter list` | The `linear` path cannot be optimized. | {ref}`linear` |
| `ImportError` or `ModuleNotFoundError` for a potential | Its package is not installed, or (`escaip`) it cannot work. | {ref}`machine-learned-interatomic-potentials` |
| `AssertionError: We can only accept pbc that is all true or all false` | UMA with slab `pbc` such as `[True, True, False]`. | {ref}`potentials-and-the-cell` |
| `torch.OutOfMemoryError` with "the batch size cannot be reduced" | One point does not fit in memory. | {ref}`which-out-of-memory-errors-stop-a-run` |
| "Killed", no traceback (CPU) | The operating system ended the process; set `max_batch`. | {ref}`max-batch` |
| `Unknown integrand 'name'` | Registered too late, or not at all. | {ref}`custom-integrands` |

Warnings that do not mean failure: {ref}`normal-run-warnings`. All
symptoms: {doc}`../user_guide/troubleshooting`.

## Common tasks

| Task | Where to look |
| --- | --- |
| Install an MLIP other than UMA | {ref}`machine-learned-interatomic-potentials` |
| Prepare periodic, fixed-atom or charged systems | {doc}`../user_guide/structures` |
| Use intermediate structures from an NEB run | {ref}`intermediate-images` |
| Choose `threshold` for another target force | {ref}`choosing-threshold` |
| Compare popcornn's force with an fmax criterion | {ref}`force-norm` |
| Change the path network and keep a valid threshold | {ref}`sigma-min-other-settings` |
| Find the MEP instead of the TS | {ref}`loss-functions` |
| Ramp a loss term in or out during a stage | {ref}`scheduler-examples` |
| Refine the TS and run an IRC | {ref}`refine-the-ts` |
| Plot the energy along the path | {ref}`output-structures` |
| Fix out-of-memory errors | {doc}`../user_guide/memory` |
| Add a restraint or custom loss | {ref}`custom-integrands` |
| Wrap a new potential | {ref}`adding-your-own-potential` |
| Look up any key | {ref}`configuration-reference` |
