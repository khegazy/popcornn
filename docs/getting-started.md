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

These two use two-dimensional analytic surfaces and finish in well under
a minute. On a shared machine, such as a cluster login node, limit the
number of CPU threads: PyTorch otherwise starts one per CPU core (128 on a
NERSC Perlmutter login node). Setting the environment variable
`OMP_NUM_THREADS` does this, for example
`OMP_NUM_THREADS=4 python run.py --config configs/wolfe.yaml`.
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
needs access to the UMA weights (see [Potentials](potentials.md#uma)) and,
in practice, a GPU: it took 12.6 min on one NVIDIA A100 (see the
README), about 5 s per iteration of the UMA stage. It also runs on a CPU
(set `device: cpu` and add `max_batch: 20` to the UMA stage's
`integrator_params`), but slowly: with 8 CPU threads on a NERSC Perlmutter
login node, its UMA stage took 105 to 366 s per iteration and over 14 GB
of memory, so the 142 iterations it needed on the GPU would take hours.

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

`step_s` is the wall-clock time of the iteration in seconds; `grad` is
the [gradient norm](glossary.md#gradient-norm) that the stopping rule
compares with `threshold`; `barrier` is $E_\text{TS} - E_\text{reactant}$,
in the potential's energy unit (eV for most atomistic potentials, see
[Units](structures.md#units); unitless for the two-dimensional surfaces,
as here); `force` is the norm of the force at the TS over all
coordinates, in eV/Å for most atomistic potentials (not fmax;
see [force norm and fmax](glossary.md#force-norm)); `ts_time` is the
[path parameter](glossary.md#path-parameter) `t` of the TS; and `peaks` is
the number of energy maxima found along the path. A "—" means that the
value does not exist at that iteration: `loss` shows "—" unless
`track_loss` is on (as in `muller_brown.yaml`, `lj13.yaml` and
`gg3.yaml`); the columns of the TS losses show "—" when no TS loss is
set; and `barrier`, `force` and `ts_time` show "—" when the TS search
found no TS at that iteration, or did not run (`track_ts: false`). A
"—" in `barrier` at the end of a stage means that the stage ended with
no TS, even if it converged; see
[when there is no TS](#when-there-is-no-ts). The `grad` column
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

**First relax the reactant and the product on the potential and settings
of the stage that will find the TS**: the same MLIP model, the same
`task_name`, and the same charge and spin. Popcornn does not do this for
you. It keeps the reactant and product fixed exactly as given, and it
measures the barrier from them (Hegazy et al., 2026,
[arXiv:2611.22272](https://arxiv.org/abs/2611.22272), Methods, section
"Input Endpoints into Popcornn": popcornn "takes optimized endpoints as
inputs" and "does not optimize the endpoints"). Structures relaxed with
DFT, with another MLIP, or with another task, charge or spin are in
general not minima of the stage's potential. With such endpoints, a run
can converge and still find no TS; see
[endpoints must be minima](structures.md#endpoints-must-be-minima) for
why, and for an example.

Relax each structure with an ASE optimizer and the potential's own ASE
calculator, then align the product to the reactant and write both, in
order, to one file. For UMA, the calculator is fairchem's
`FAIRChemCalculator`:

```python
from ase.build import minimize_rotation_and_translation
from ase.io import read, write
from ase.optimize import BFGS
from fairchem.core import FAIRChemCalculator, pretrained_mlip

# The same model, task, charge and spin as the popcornn stage that finds the TS.
predictor = pretrained_mlip.get_predict_unit("uma-s-1p1", device="cuda")  # or "cpu"
reactant, product = read("reactant.xyz"), read("product.xyz")
for atoms in (reactant, product):
    atoms.info.update(charge=0, spin=1)
    atoms.calc = FAIRChemCalculator(predictor, task_name="omol")
    BFGS(atoms).run(fmax=0.01)  # eV/Å
    atoms.calc = None  # write positions only

minimize_rotation_and_translation(reactant, product)  # rotates and moves the product
write("my_reaction.xyz", [reactant, product])  # reactant first, product last
```

`fmax` is the largest force on any one atom at which BFGS stops. The
paper relaxed its endpoints with BFGS on the MLIP without stating a
threshold; 0.01 eV/Å is the one it used to refine its TSs (Methods,
section "TS Optimization"). For a model loaded with `name: mace`, MACE's
ASE calculator is
`MACECalculator(model_paths="<the same model_path>", device="cuda", default_dtype="float32")`,
imported with `from mace.calculators import MACECalculator` (from the
[MACE README](https://github.com/ACEsuit/mace); not tested here). For a
potential without an ASE calculator, check the forces at the endpoints
with the snippet of [when there is no TS](#when-there-is-no-ts).

Then, if you have intermediate structures, add them between the reactant
and the product. Before you prepare the file, read
[Input structures](structures.md). In short:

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
- For UMA's molecular task (`omol`), set the charge and the spin
  multiplicity on every structure (`charge=0 spin=1` on each frame's
  comment line of an extended XYZ file, or `atoms.info` in Python; a
  `.traj` file keeps them only if they were set before it was written).
  A missing spin silently becomes 0, which is not a valid multiplicity,
  and nothing warns: on the reactant of `gg3.xyz`,
  UMA's energy with spin 0 differs from that with spin 1 by 0.03 eV.

Intermediate structures are guesses: the path is first fitted through
them, then optimized freely.

The config below runs one reaction on UMA. It follows the recommended
recipe of [Convergence](convergence.md), with a target of 0.05 eV/Å for
the Euclidean norm of the force over all coordinates at the TS. This is not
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
      threshold: 0.1            # 2 × the target force norm (0.05 eV/Å); a gradient norm, not a force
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
[step 2](#2-run-a-built-in-example). For an MLIP, use a much smaller
value than 1000, since each point also needs the second derivatives
described in
[Concepts](concepts.md#why-use-a-neural-network-for-the-path), and the
memory of one call grows faster than the number of points in it: start
at about 20 (enough for 13 atoms on UMA, as above), and lower it if the
process runs out of memory or is killed. To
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
stage, True if the stage met its convergence threshold. True says only
that the [gradient norm](glossary.md#gradient-norm) fell below
`threshold`; it does not say that a TS was found. `get_ts()` raises
`ValueError` when the path has no TS, or when the last stage ran with
`track_ts` off; `run.py` catches this and warns instead.

### When there is no TS {#when-there-is-no-ts}

A run without a TS ends its last stage with `barrier=—` and
`ts_force_norm=—`, and `run.py` warns with `No transition state found:
No transition state: the path has no peak between its endpoints ...`.
That message repeats the error of `get_ts()`, which lists every possible
reason; it does not say which one applies. After `run.py` has run
`optimize_path`, only two can:

1. **The last stage had `track_ts: false`.** Its rows show "—" in
   `barrier` and `peaks` throughout. Remove the setting from the stage
   that should find the TS; `track_ts: false` belongs only in an
   interpolation stage that is followed by another stage.
2. **The final path has no energy peak higher than both the reactant and
   the product.** The `peaks` column shows 0, or a peak that is not higher
   than both endpoints. The usual cause for a real reaction is a reactant
   or product that is not a minimum of the stage's potential (see
   [endpoints must be minima](structures.md#endpoints-must-be-minima)).
   Check the forces at the endpoints on the last stage's potential:

   ```python
   import numpy as np
   import torch

   t = torch.tensor([0.0, 1.0], device=mep.device, dtype=mep.dtype)
   out = mep.path(
       t, return_energies=True, return_forces=True
   )  # the last stage's potential
   forces = out.forces.detach().cpu().numpy().reshape(2, -1, 3)  # [endpoint, atom, xyz]
   print("energies:", out.energies.detach().cpu().numpy().ravel())
   print("fmax:", np.linalg.norm(forces, axis=2).max(axis=1))  # reactant, product
   ```

   An fmax well above your relaxation threshold (0.01 eV/Å in the
   snippet of [step 3](#3-run-on-your-own-reaction)) means that the
   endpoint is not relaxed on this potential: relax both endpoints as in
   step 3 and run again. If both are minima and there is still no TS,
   look at the energy profile along the path (see
   [output structures](structures.md#output-structures)) and check that
   the reactant and product did not relax into the same minimum; if they
   did not, please report the case as a
   [GitHub issue](https://github.com/khegazy/popcornn/issues).

`converged` being True for every stage does not rule out either case:
for a path whose energy only rises from the reactant to the product, the
`pvre` loss does not depend on the path's shape, so its gradient is zero
and the convergence check stops the stage as soon as the path takes that
shape.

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

- [Concepts](concepts.md) for the background, including
  [how to refine the TS and check it](concepts.md#what-about-the-transition-state)
  with a saddle-point optimizer and an IRC, and
  [what the reported barrier is](concepts.md#what-the-barrier-is).
- [Input structures](structures.md) for preparing the images and reading
  the output.
- [Configuration reference](configuration.md) for every key of a config.
- [Potentials](potentials.md) to install and configure an MLIP.
- [Memory & OOM](memory-and-oom.md) if a run fails because the GPU runs
  out of memory.
