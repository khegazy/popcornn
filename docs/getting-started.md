# Getting started

This page goes from a clean machine to a run on your own reaction. Terms
in links are defined in the [Glossary](glossary.md).

## 1. Install

```bash
conda create --name popcornn python=3.12
conda activate popcornn

git clone https://github.com/khegazy/popcornn.git
pip install -e ./popcornn
```

`pip install -e` is an editable install: after you pull updates from the
repository, you do not need to reinstall.

This installs everything the analytic potentials, the pair potentials and
the UMA machine-learned interatomic potential ([MLIP](glossary.md#mlip))
need. Every other MLIP needs its own package; see
[Potentials](potentials.md#machine-learned-interatomic-potentials).

## 2. Run a built-in example

Example configs ship in `examples/configs/`. Run them from the `examples/`
folder, since the configs name their structure files relative to it:

```bash
cd examples
python run.py --config configs/wolfe.yaml
python run.py --config configs/muller_brown.yaml
```

These two use two-dimensional analytic surfaces and finish in seconds.
Every shipped config except `loss_example.yaml` sets `device: cuda`; on a
machine without an NVIDIA GPU, change it to `device: cpu` first.
(`loss_example.yaml` sets no device, so it uses the GPU when one is
available and the CPU otherwise.) On a CPU, for anything larger than the
two-dimensional surfaces, such as `lj13.yaml`, also add `max_batch: 1000`
to the `integrator_params` of every stage. It caps the number of points
passed to the potential in one call. Without it, popcornn searches for the
largest call that fits in memory, and on a CPU a call that does not fit
can get the process killed by the operating system instead of raising an
error (see [`max_batch`](memory-and-oom.md#2-max_batch)).

`run.py` passes the config's `initialization_params` to `Popcornn` and its
list of `optimization_params` to `Popcornn.optimize_path`, then writes the
result to the current folder:

- For two-dimensional examples, `popcornn_path.pdf`: the path drawn on the
  contours of the potential, with the transition state (TS) marked.
- For atomic systems, `popcornn_path.xyz`, the optimized path as 101
  structures (positions only, no energies or forces), and
  `popcornn_ts.xyz`, the structure at the predicted TS with its energy
  and forces. When the path has no TS (no energy peak between the
  reactant and the product that is higher than both), `run.py` warns and
  writes no `popcornn_ts.xyz`.

Open the xyz files in any molecular viewer (ASE's GUI, VMD, Avogadro,
OVITO). [Input structures](structures.md#output-structures) describes
what they contain.

A real-chemistry example, a 13-atom organic reaction on the UMA potential,
needs a GPU and access to the UMA weights (see
[Potentials](potentials.md#uma)):

```bash
python run.py --config configs/gg3.yaml
```

### What a normal run prints

While it runs, popcornn prints a progress table with one row per
[iteration](glossary.md#iteration). For `muller_brown.yaml` on a CPU, the
start and the end of the stage look like this (the columns of the TS
losses, all "—" here, are cut out):

```text
── stage 0 ──  integrand: pvre×1   lr=1.0e-02   threshold=1.0e-01   n_iter=1000   n_params=514
    iter      step_s            loss            grad   ...     barrier       force     ts_time       peaks
       0      1.1055      2.8275e+02      1.0847e+02   ...    157.1626     77.8467        0.29           2
       ...
      94      0.3027      1.7354e+02      9.3352e-02   ...    106.0346      0.0404        0.31           1
converged at iter 94  (loss_grad_norm=9.3352e-02 < threshold=1.0000e-01 for patience=1)
stage 0 done  iters=95  time=24.6s  time/iter=0.2585s  barrier=106.0346  ts_force_norm=0.0404
```

`grad` is the [gradient norm](glossary.md#gradient-norm) that the stopping
rule compares with `threshold`; `barrier` is $E_\text{TS} - E_\text{reactant}$;
`force` is the norm of the force at the TS over all coordinates (not fmax;
see [force norm and fmax](glossary.md#force-norm)); `ts_time` is the
[path parameter](glossary.md#path-parameter) `t` of the TS; and `peaks` is
the number of energy maxima found along the path. `loss` shows "—" unless
`track_loss` is on (as in `muller_brown.yaml`, `lj13.yaml` and `gg3.yaml`). The `grad` column
does not fall smoothly: it jumps up and down from one iteration to the
next, and the number of iterations to convergence varies a lot with the
`seed` (see [Convergence](convergence.md)). All columns are described in
[Logging per-iteration state](advanced.md#logging-per-iteration-state).

Two messages from padaquad, the package that computes the integrals, also
appear between the rows of a normal run. Neither means that the run
failed.

- **`trade_speed_for_memory=True with result_device on the solver's device
  (cpu) ...`** appears only when the run is on the CPU, once per stage for
  each of the two integrals described below: the gradient integral, at the
  first iteration, and the loss integral, the first time it is computed. The
  option it names saves GPU memory by moving stored values off the GPU;
  on a CPU there is nowhere to move them, so it saves nothing and costs a
  little time. The results are not affected. Setting
  `trade_speed_for_memory: false` in `integrator_params` removes the
  message on a CPU; leave it on for GPU runs (see
  [Memory options](memory-and-oom.md#memory-options)).
- **`The integral did not converge: 3 of 28 accepted steps (10.7%) do not
  meet the tolerance (atol=0.0001, rtol=0) ...`** comes from the integral of
  the loss itself, which popcornn computes only to report it: at every
  iteration with `track_loss` on, and once at the end of each stage with
  `track_ts` on. Its tolerances `atol=0.0001, rtol=0` (the integrator's
  `loss_atol` and `loss_rtol`) ask for an absolute error of $10^{-4}$,
  which is small compared with a typical loss (about 170 to 280 in the run
  above), and some pieces of the path do not reach it within the allowed
  number of refinements. Only the reported
  loss value is affected, by about the error the message prints; the
  gradient, the optimizer's steps, the stopping rule and the TS search do
  not use this integral. If a message names your own `atol` and `rtol`
  instead, it concerns the gradient integral; see
  [Convergence](convergence.md).

Both are Python `logging` warnings from padaquad's logger, so `quiet=True`
does not hide them. To hide them, add
`logging.getLogger("padaquad").setLevel(logging.ERROR)` (after
`import logging`) to your script; this also hides padaquad's other
warnings.

## 3. Run on your own reaction

Put the reactant and product, and optionally intermediate structures, in
one `.xyz` or `.traj` file, reactant first and product last. Before you
do, read [Input structures](structures.md). In short:

- The structures must have the **same atoms in the same order**.
- They must be **aligned**: popcornn does not remove rotation or
  translation between them.
- For **periodic** systems, popcornn unwraps each structure against the
  previous one, assuming that no atom moves more than half a cell
  between them; if one does, unwrap them yourself and set
  `unwrap_positions: false`. Of the MLIPs, only `uma` builds periodic
  neighbors, and it needs `pbc` True along all three cell vectors (or all False);
  for a molecule, set `pbc` False. See
  [what the potentials do with the cell](structures.md#potentials-and-the-cell).
- For UMA's molecular task, set the charge and the spin multiplicity on
  every structure (`charge=0 spin=1` on each frame's comment line of an
  extended XYZ file).

Intermediate structures are guesses: the path is first fitted through
them, then optimized freely.

A config for one reaction on UMA, following the recommended recipe of
[Convergence](convergence.md), with a target of 0.05 eV/Å for the
Euclidean norm of the force over all coordinates at the TS. This is not
fmax, the largest force on any one atom that ASE, NEB codes and Sella use;
for the same number, the norm is the stricter criterion. With fixed
atoms, the target applies to the free atoms only, and the `force` column
also counts the fixed ones (see
[force norm and fmax](glossary.md#force-norm)).

```yaml
initialization_params:
  images: my_reaction.xyz       # reactant first, product last
  path_params:
    name: mlp                   # required: the neural-network path

optimization_params:
  - potential_params:
      name: uma
      model_name: uma-s-1p1
      task_name: omol
    integrator_params:
      path_integrand_names: pvre
      rtol: 1.0                 # relative error tolerance of the integral; 1.0 and atol 0.0 are the defaults
    optimizer_params:
      optimizer:
        name: adam
        lr: 0.01
      threshold: 0.1            # 2 × F2_target (0.05 eV/Å); a gradient norm, not a force
    num_optimizer_iterations: 1000
```

`rtol` and `atol` are the integrator's relative and absolute error
tolerances: a piece of the numerical integral is split further until its
error estimate is below `atol` or `rtol` times the size of the whole
integral, whichever is larger. `rtol: 1.0` and `atol: 0.0`
are the defaults, written out because the recipe depends on them.
`threshold` is the bound on the [gradient norm](glossary.md#gradient-norm)
at which the stage stops; it is a gradient with respect to the path
network's parameters, not a force, and the recipe sets it to twice the
target force norm.

Every other setting keeps its default: among them, the `mlp` path's
`width: 128`, `depth: 2` and `activation: gelu`, the integrator's
`method: gk7` (the 7-point Gauss–Kronrod
[quadrature](glossary.md#quadrature) rule applied to each piece of the
integral; see [adaptive quadrature](glossary.md#adaptive-quadrature)) and `norm: '2'` (the gradient norm is the Euclidean norm), and
`patience: 1`. The `device` defaults to the GPU when one is available. On
a CPU, add `max_batch` to `integrator_params`, as in
[step 2](#2-run-a-built-in-example); an MLIP on a large molecule may
need a smaller value than 1000, since each point also needs the second
derivatives described in
[Concepts](concepts.md#why-use-a-neural-network-for-the-path). To
aim for another target force, see [Convergence](convergence.md), which
derives `threshold`, `rtol` and `atol` from it, and explains why, at
`rtol: 1.0`, the stopping rule is noisy. Every key is listed in the
[Configuration reference](configuration.md).

For reactions that form or break covalent bonds, add a first
[stage](glossary.md#stage) that removes atom clashes before the MLIP stage,
by [geodesic interpolation](glossary.md#geodesic-interpolation) with the
`repel` potential:

```yaml
optimization_params:
  - potential_params: {name: repel}
    integrator_params:
      path_integrand_names: geodesic
      rtol: 1.0
    optimizer_params:
      optimizer: {name: adam, lr: 0.01}
      threshold: 0.1
    num_optimizer_iterations: 1000
    track_ts: false             # no TS search in the interpolation stage
  - # ... the UMA stage above
```

These two stages are those of `examples/configs/gg3.yaml`; the
interpolation stage uses the same tolerances and threshold as the UMA stage.
Its `threshold: 0.1` is an empirical value, not derived from a target
force: the `repel` energy has no units, and the derivation of
[Convergence](convergence.md) holds only for `pvre`. The stage only needs
to remove atom clashes.
See
[why a separate repel pre-step](potentials.md#why-a-separate-repel-pre-step).

## 4. Use the Python API directly

`run.py` is a thin wrapper around the [`Popcornn`][popcornn.popcornn.Popcornn]
class, which you can call yourself:

```python
from ase.io import read, write
from popcornn import Popcornn

images = read("my_reaction.xyz", index=":")
for atoms in images:
    atoms.info.update(charge=0, spin=1)  # total charge and spin multiplicity, for UMA

mep = Popcornn(
    images=images,
    path_params={"name": "mlp"},
    track_loss=True,  # also show the loss in the progress table
)

mep.optimize_path(
    {
        "potential_params": {"name": "repel"},
        "integrator_params": {
            "path_integrand_names": "geodesic",
            "rtol": 1.0,
        },
        "optimizer_params": {
            "optimizer": {"name": "adam", "lr": 0.01},
            "threshold": 0.1,
        },
        "num_optimizer_iterations": 1000,
        "track_ts": False,  # no TS search in the interpolation stage
    },
    {
        "potential_params": {
            "name": "uma",
            "model_name": "uma-s-1p1",
            "task_name": "omol",
        },
        "integrator_params": {
            "path_integrand_names": "pvre",
            "rtol": 1.0,
        },
        "optimizer_params": {
            "optimizer": {"name": "adam", "lr": 0.01},
            "threshold": 0.1,
        },
        "num_optimizer_iterations": 1000,
    },
)

write("popcornn_path.xyz", mep.get_discrete_path())
write("popcornn_ts.xyz", mep.get_ts())
```

Each dict passed to `optimize_path` is one [stage](glossary.md#stage);
you can chain as many as you like. `optimize_path` returns one flag per
stage, True if the stage met its convergence threshold. `get_ts()` raises
`ValueError` when the path has no TS, or when the last stage ran with
`track_ts` off; `run.py` catches this and warns instead.

## 5. What happens during optimization

`Popcornn(...)` reads the images (see [Input structures](structures.md))
and builds the path. With intermediate images, it first fits the path
through them. Then each stage of `optimize_path`:

1. **Starts** from the path the previous stage left (or the initial path),
   with its own potential, integrator and optimizer.
2. **Iterates.** Each [iteration](glossary.md#iteration) computes the
   [gradient](glossary.md#gradient) of the
   [path integral](glossary.md#path-integral) of the stage's
   [loss terms](glossary.md#loss-term) with respect to the path's
   parameters, by [adaptive quadrature](glossary.md#adaptive-quadrature),
   and takes one optimizer step. The integral itself is computed only with
   `track_loss` on, for the `loss` column. With `track_ts` on (the default), it also searches the
   path for the TS.
3. **Stops** when the [gradient norm](glossary.md#gradient-norm) has stayed
   below `threshold` for `patience` consecutive iterations, or after
   `num_optimizer_iterations` iterations.
4. **Reports.** With `track_ts` on, it integrates the final path once more
   and searches it for the TS, so that the stage-end line of the progress
   table shows the barrier and the force at the TS. A stage with
   `track_ts: false` skips this and clears any TS found by an earlier
   stage.

See [Convergence](convergence.md) for choosing `threshold` and
`patience`.

## 6. Where to go next

- [Concepts](concepts.md) for the background.
- [Input structures](structures.md) for preparing the images and reading
  the output.
- [Configuration reference](configuration.md) for every key of a config.
- [Potentials](potentials.md) to install and configure an MLIP.
- [Memory & OOM](memory-and-oom.md) if a run fails because the GPU runs
  out of memory.
