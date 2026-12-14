# Quick reference

One page for readers who know what popcornn does and want the essentials:
a minimal run, the keys that matter, what comes back, what the errors mean,
and where each topic lives. Agents can also read the whole site as plain
text: it provides [`/llms.txt`](https://khegazy.github.io/popcornn/llms.txt)
(an index of the pages),
[`/llms-core.txt`](https://khegazy.github.io/popcornn/llms-core.txt) (getting
started, this page, the configuration reference and the examples) and
[`/llms-full.txt`](https://khegazy.github.io/popcornn/llms-full.txt) (every
page, API reference included). To find a class or a step in the source, see
{doc}`../reference/source_map`.

## CPU smoke test

To check an install on any machine, find the TS of the two-dimensional
Müller–Brown surface on the CPU (a few seconds; see
{doc}`first_run`):

```python
from popcornn import Popcornn

reaction_path = Popcornn(
    images=[[-0.558, 1.442], [0.623, 0.028]],  # Müller–Brown reactant, product
    path_params={"name": "mlp"},
    device="cpu",
)
converged = reaction_path.optimize_path(
    {
        "potential_params": {"name": "muller_brown"},
        "integrator_params": {
            "loss_names": "pvre",
            "max_batch": 1000,  # CPU: cap the points per call
            "trade_speed_for_memory": False,  # CPU: this option saves nothing there
        },
        "optimizer_params": {
            "optimizer": {"name": "adam", "lr": 0.01},
            "threshold": 0.1,
        },
        "num_optimizer_iterations": 1000,
    }
)
ts = reaction_path.path.ts.metrics()  # the barrier and TS force of the stage-end line
print(converged, ts["barrier"], ts["ts_force_norm"])
```

It prints `[True]`, a barrier of about 106.03 and a force norm below 0.05;
the iteration at which it stops varies with the machine. padaquad's "The
integral did not converge ... (atol=0, rtol=1)" warning may appear once;
it is expected ({ref}`normal-run-warnings`).

## Minimal run

From ASE structures with your UMA, MACE or NewtonNet calculator attached ({func}`~popcornn.find_ts`, which runs the two stages of {func}`~popcornn.default_stages`, the recipe of `gg3.yaml`):

```python
from popcornn import find_ts

# reactant, product: ase.Atoms relaxed on calc, and aligned.
reactant.calc = calc
product.calc = calc
# ts.calc is calc (ts is None if there is no TS); path: 101 Atoms with energies.
ts, path = find_ts(reactant, product)
```

Python ({class}`~popcornn.Popcornn`, then
{meth}`~popcornn.Popcornn.optimize_path` with one dict per stage):

```python
from popcornn import Popcornn

# For UMA omol, every frame's atoms.info holds charge and spin, e.g. 0 and 1.
reaction_path = Popcornn(images="my_reaction.xyz", path_params={"name": "mlp"})
converged = reaction_path.optimize_path(
    {
        # Or {"calculator": calc}, your own ASE calculator, which ts_to_atoms attaches.
        "potential_params": {
            "name": "uma",
            "model_name": "uma-s-1p1",
            "task_name": "omol",
        },
        "integrator_params": {"loss_names": "pvre"},
        "optimizer_params": {
            "optimizer": {"name": "adam", "lr": 0.01},
            "threshold": 0.1,
        },
    }
)
ts = reaction_path.ts_to_atoms(
    reaction_path.path.ts
)  # ase.Atoms with energy and forces
path = reaction_path.get_discrete_path()  # list of ase.Atoms, positions only
```

YAML, run with `python run.py --config my.yaml` from a copy of
`examples/` (the file passes `initialization_params` to `Popcornn` and the
list `optimization_params` to `optimize_path`; load it yourself with
{func}`~popcornn.tools.import_run_config`; add `--import my_losses.py` for a
file that registers your own loss, potential or path):

```yaml
initialization_params:
  images: my_reaction.xyz      # reactant first, product last
  path_params: {name: mlp}
optimization_params:
  - potential_params: {name: repel}                 # optional clash-removal stage
    integrator_params: {loss_names: geodesic}
    optimizer_params: {optimizer: {name: adam, lr: 0.01}, threshold: 0.1}
    track_ts: false
  - potential_params: {name: uma, model_name: uma-s-1p1, task_name: omol}
    integrator_params: {loss_names: pvre}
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
| {confval}`potential_params.name` | Per stage; plus that potential's own required keys, for example `model_name` and `task_name` for `uma` ({doc}`../user_guide/potentials`). In Python, {confval}`potential_params.calculator` (your ASE calculator) can replace them ({ref}`your-own-ase-calculator`). |
| {confval}`integrator_params.loss_names` | Per stage; without it the stage raises `ValueError` ({ref}`loss-functions`). |
| {confval}`optimizer_params.optimizer` | Per stage: a `torch.optim` class name and its arguments. |

## Keys you will change most

| Key | Change it when | Read |
| --- | --- | --- |
| {confval}`optimizer_params.threshold` | You target another TS force, use another path network, or another loss. | {ref}`choosing-threshold` |
| {confval}`integrator_params.rtol`, {confval}`integrator_params.atol` | Rarely; the recipe ties them to the threshold. | {ref}`integrator-tolerances` |
| {confval}`optimization_params.num_optimizer_iterations` | The force at the TS is still falling at the end of a stage. | {ref}`if-a-stage-does-not-converge` |
| {confval}`optimization_params.track_ts` | Off only in an interpolation stage followed by another stage. | {ref}`multi-stage-optimization` |
| {confval}`integrator_params.max_batch` | Out of memory, or any run on a CPU beyond the 2D surfaces. | {ref}`max-batch` |
| {confval}`initialization_params.device`, {confval}`initialization_params.dtype` | CPU runs (with `max_batch` and {confval}`integrator_params.trade_speed_for_memory` `false` in every stage); precision. | {ref}`first-run-cpu` |
| {confval}`initialization_params.track_loss`, {confval}`initialization_params.log_path` | To see the loss, or to get a metrics file. | {ref}`logging-per-iteration-state` |
| {confval}`optimizer_params.lr_scheduler` | To decay the learning rate toward the end of a stage. | {ref}`schedulers` |
| {confval}`integrator_params.loss_schedulers`, {confval}`integrator_params.integration_envelope` | To change the loss during a stage. | {doc}`../user_guide/schedules` |
| {confval}`optimizer_params.ts_time_loss`, {confval}`optimizer_params.ts_region_loss` | To act on the TS directly (the paper did not use them). | {ref}`transition-state-losses` |
| `width`, `depth`, `activation`, `kappa` in `path_params` | Rarely; each changes the threshold. | {ref}`sigma-min-other-settings` |

## What comes back

| Output | What it is |
| --- | --- |
| `optimize_path(...)` return value, also `reaction_path.converged` | One bool per stage: True if the convergence check ended the stage. Not proof of a TS. |
| `reaction_path.path.ts` | The TS of the last stage's final path, a {class}`~popcornn.path.TSResult`: `found`, and tensors `time`, `positions`, `velocities` (dx/dt), `energy`, `force`, `force_mag`, `force_norm`, `barrier`, `endpoint_energies`, and the int `n_peaks`. `found` is False without a TS. |
| `reaction_path.ts_to_atoms(ts)` | A `TSResult`, such as `reaction_path.path.ts`, as `ase.Atoms` with energy and forces (images that are `ase.Atoms` only); when the last stage took your ASE calculator, that calculator is attached. Raises `ValueError` without a TS. |
| `reaction_path.get_discrete_path()` | The path at evenly spaced `t`, positions only. |
| `reaction_path.path(t, return_energies=True)` | Energies (and forces) anywhere on the path, on the last stage's potential. |
| `reaction_path.path.ts.metrics()` | A dict with the `barrier`, `ts_force_norm`, `ts_time` and `n_peaks` of the last TS search, the values of the stage-end line ({meth}`~popcornn.path.TSResult.metrics`). |
| `reaction_path.path.ts.force_mag` | fmax at the TS, a tensor (`ts_force_norm` is the norm over all coordinates; fixed atoms are left out of both; {ref}`force-norm`). |
| Progress table (stdout) | One row per iteration; `grad` is the gradient norm, not a force. |
| `<log_path>/stage_<i>_metrics.jsonl` | One JSON line per iteration with every logged value. |
| `popcornn_path.xyz`, `popcornn_ts.xyz`, `popcornn_path.pdf` | The files `examples/run.py` writes. |

Details: {ref}`output-structures`, {ref}`progress-table`,
{ref}`force-norm`.

## What the errors mean

| Error | Usual meaning | Read |
| --- | --- | --- |
| `TypeError: ... got an unexpected keyword argument '<key>'` | A misspelled key in any section of the configuration, raised by `Popcornn(...)` or when a stage is built. A `ts_region_loss` without `window` also raises `TypeError`. | {ref}`configuration-reference` |
| `ValueError` from `ts_to_atoms()` | No TS: the last stage ran with `track_ts: false`, or the path has no peak above both endpoints. | {ref}`when-there-is-no-ts` |
| `ValueError` when images are read | The images differ in atoms, cell, `pbc`, constraints, tags, charge or spin, or use an unsupported constraint or file ending. | {doc}`../user_guide/structures` |
| `ValueError` about schedules with no end step | A schedule never stops changing; set `start_threshold_after`. | {ref}`convergence-waits-for-the-schedules` |
| `ValueError` for a TS loss | The stage runs with `track_ts` off. | {ref}`transition-state-losses` |
| `ValueError: The 'linear' path (Linear) has no trainable parameters` | The `linear` path cannot be optimized or fitted to intermediate images. | {ref}`linear` |
| `ImportError` or `ModuleNotFoundError` for a potential | Its package is not installed. | {ref}`machine-learned-interatomic-potentials` |
| `ValueError` about `pbc` "some True and some False" | UMA with slab `pbc` such as `[True, True, False]` on fairchem-core older than 2.21.0. | {ref}`potentials-and-the-cell` |
| `torch.OutOfMemoryError` with "the batch size cannot be reduced" | One point does not fit in memory. | {ref}`which-out-of-memory-errors-stop-a-run` |
| "Killed", no traceback (CPU) | The operating system ended the process; set `max_batch`. | {ref}`max-batch` |
| `TypeError: <section>: unknown key '<key>' (did you mean '<key>'?). Valid keys: ...` | A misspelled or missing key; the message starts with where it sits, such as `integrator_params` or `optimizer_params.ts_time_loss`. | {ref}`configuration-reference` |
| `ValueError: Unknown <kind> '<name>'. Available: ...` | A misspelled name of a loss, potential, path, envelope or scheduler, one popcornn does not provide, or your own that was not registered before the run was built. The message lists the available names. | {doc}`../user_guide/extending` |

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
| Add a restraint or custom loss | {ref}`custom-losses` |
| Wrap a new potential | {ref}`adding-your-own-potential` |
| Look up any key | {ref}`configuration-reference` |
| Find where a class or step is in the code | {doc}`../reference/source_map` |
