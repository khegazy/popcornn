# First run

Find the transition state (TS) of the two-dimensional Müller–Brown surface,
first from Python and then from a YAML config, and read what the run
prints. It takes a few seconds on a CPU.

## From Python

```python
from popcornn import Popcornn

reaction_path = Popcornn(
    images=[[-0.558, 1.442], [0.623, 0.028]],  # reactant, product
    path_params={"name": "mlp"},
    device="cpu",
)
converged = reaction_path.optimize_path(
    {
        "potential_params": {"name": "muller_brown"},
        "integrator_params": {
            "loss_names": "pvre",
            "rtol": 1.0,
            "max_batch": 1000,  # on a CPU, cap the points per call
            "trade_speed_for_memory": False,  # saves nothing on a CPU
        },
        "optimizer_params": {
            "optimizer": {"name": "adam", "lr": 0.01},
            "threshold": 0.1,
        },
        "num_optimizer_iterations": 1000,
    }
)
ts = reaction_path.path.ts  # the transition state: a TSResult
print(converged, ts.found, ts.time, ts.positions, ts.energy)
path = reaction_path.get_discrete_path()  # 101 points [x, y]
```

- {class}`~popcornn.Popcornn` takes the {term}`images` (here two points, the
  reactant and the product) and the path representation (`mlp`, a small
  neural network; see {ref}`paths`).
- {meth}`~popcornn.Popcornn.optimize_path` takes one dict per
  {term}`stage`: the potential, the loss (`pvre`, which targets the TS;
  see {ref}`loss-functions`), the optimizer and the stopping rule
  (`threshold`; see {ref}`convergence`). It returns one flag per stage,
  True if the stage met its threshold.
- `reaction_path.path.ts`, a {class}`~popcornn.path.TSResult`, holds the TS of
  the final path (`found` is False when there is none), and
  {meth}`~popcornn.Popcornn.get_discrete_path` returns the path itself (see
  {ref}`output-structures`).

## From a YAML config

The same run, with `track_loss` on and every path setting written out,
ships as `examples/configs/muller_brown.yaml` (see
{doc}`../examples/muller_brown`). Run it from the `examples/` folder of the
repository, since the configs name their structure files relative to it:

```bash
cd examples
python run.py --config configs/muller_brown.yaml
```

`run.py` passes the config's `initialization_params` to `Popcornn` and its
list of `optimization_params` to `optimize_path`, then draws the path on
the contours of the potential, with the TS marked, in `popcornn_path.pdf`
(for atoms it writes `popcornn_path.xyz` and `popcornn_ts.xyz` instead; see
{ref}`run-py-files`). The {ref}`configuration-reference` lists every key a
config can have.

(first-run-cpu)=
### On a CPU or a shared machine

- **Device.** Every shipped config except `loss_example.yaml` sets
  `device: cuda`; on a machine without an NVIDIA GPU, change it to
  `device: cpu` first. (`loss_example.yaml` sets no device, so it uses the
  GPU when one is available and the CPU otherwise.)
- **Threads.** On a shared machine, such as a cluster login node, limit the
  number of CPU threads: PyTorch otherwise starts one per CPU core (128 on
  a NERSC Perlmutter login node). Setting the environment variable
  `OMP_NUM_THREADS` does this, for example
  `OMP_NUM_THREADS=4 python run.py --config configs/muller_brown.yaml`.
- **Memory.** For anything larger than the two-dimensional surfaces, such
  as `lj13.yaml`, also add `max_batch: 1000` to the `integrator_params` of
  every stage. It caps the number of points passed to the potential in one
  call. Without it, popcornn searches for the largest call that fits in
  memory, and on a CPU a call that does not fit can get the process killed
  by the operating system instead of raising an error (see
  {ref}`max-batch`).
- **`trade_speed_for_memory`.** Add `trade_speed_for_memory: false` to the
  `integrator_params` of every stage. On a CPU this option saves no memory
  and only makes padaquad print a warning; turning it off does not change
  the result (see {ref}`cpu-offload`).

## What the run prints

While it runs, popcornn prints a progress table with one row per
{term}`iteration`. For `muller_brown.yaml` on a CPU, the end of the stage
looks like this (some columns cut out; the times were measured with
`OMP_NUM_THREADS=4` on a NERSC Perlmutter login node and vary from run to
run):

```text
    iter      step_s            loss            grad   ...     barrier       force     ts_time       peaks
      94      0.0463      1.7354e+02      9.3352e-02   ...    106.0346      0.0404        0.31           1
converged at iter 94  (loss_grad_norm=9.3352e-02 < threshold=1.0000e-01 for patience=1)
stage 0 done  iters=95  time=2.9s  time/iter=0.0301s  barrier=106.0346  ts_force_norm=0.0404
```

The columns you will read most:

- `grad`: the {term}`gradient norm` that the stopping rule compares with
  `threshold`, which is not a force; {ref}`Convergence <integrator-tolerances>` explains why it
  jumps up and down and why the stopping iteration varies with the
  {term}`seed`.
- `barrier`: $E_\text{TS} - E_\text{reactant}$ on the stage's potential
  (unitless here; eV for most atomistic potentials).
- `force`: the norm of the force at the TS over all coordinates (not
  fmax; see {ref}`force-norm`).
- `peaks`: the number of energy maxima found along the path. A "—" in
  `barrier` at the end of a stage means that the stage ended with no TS
  (see {ref}`when-there-is-no-ts`).

Every column is described in {ref}`progress-table`. The warnings that
padaquad prints in a normal run, such as "The integral did not converge",
do not mean that the run failed; they are explained in
{ref}`normal-run-warnings`.

**Next:** {doc}`your_reaction`.
