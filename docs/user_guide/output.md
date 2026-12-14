# Output

Everything a run produces: the progress table it prints, the warnings that
appear in a normal run, the metrics file for scripts, and the structures
and files you get at the end. Read it to interpret a run while it goes, or
to post-process its results.

(progress-table)=
## The progress table

Every run prints a progress table to the screen (stdout): one header at
stage start, one row per iteration, plus the convergence and stage-end
lines. For `muller_brown.yaml` on a CPU, the start and the end of the stage
look like this (the columns of the TS losses, all "—" here, are cut out;
the times were measured with `OMP_NUM_THREADS=4` on a NERSC Perlmutter
login node and vary from run to run):

```text
── stage 0 ──  loss: pvre×1   lr=1.0e-02   threshold=1.0e-01   n_iter=1000   n_params=514
    iter      step_s            loss            grad   ...     barrier       force     ts_time       peaks
       0      0.1039      2.8275e+02      1.0847e+02   ...    157.1626     77.8467        0.29           2
       ...
      94      0.0463      1.7354e+02      9.3352e-02   ...    106.0346      0.0404        0.31           1
converged at iter 94  (loss_grad_norm=9.3352e-02 < threshold=1.0000e-01 for patience=1)
stage 0 done  iters=95  time=2.9s  time/iter=0.0301s  barrier=106.0346  ts_force_norm=0.0404
```

The columns are
`iter / step_s / loss / grad / ts_loss / ts_grad / tsr_loss / tsr_grad / tsr_t_i / tsr_t_f / barrier / force / ts_time / peaks`:

| Column | Meaning |
| --- | --- |
| `iter` | The iteration, counting from 0. |
| `step_s` | The wall-clock time of the iteration, in seconds. |
| `loss` | The path integral of the loss; "—" unless {confval}`initialization_params.track_loss` is on (as in `muller_brown.yaml`, `lj13.yaml` and `gg3.yaml`). |
| `grad` | The {term}`gradient norm` that the stopping rule compares with `threshold` (see {ref}`convergence`). It is not a force. |
| `ts_loss`, `ts_grad` | The TS loss's value and the norm of its gradient (see {ref}`transition-state-losses`). |
| `tsr_loss`, `tsr_grad`, `tsr_t_i`, `tsr_t_f` | The TS region loss's value, the norm of its gradient, and its window (see {ref}`ts-region-loss`). |
| `barrier` | $E_\text{TS} - E_\text{reactant}$ on the stage's potential, in its energy unit (eV for most atomistic potentials, see {ref}`units`; unitless for the two-dimensional surfaces). An energy difference on that potential, not a free energy (see {ref}`what-the-barrier-is`). |
| `force` | The Euclidean norm of the force at the TS over all coordinates, in eV/Å for most atomistic potentials, with the coordinates of {term}`fixed atoms` left out, as ASE leaves them out; not fmax (see {ref}`force-norm`). |
| `ts_time` | The {term}`path parameter` `t` of the TS. |
| `peaks` | The number of energy maxima the TS search found along the path. |

A "—" means that the value does not exist at that iteration: `loss` shows
"—" unless `track_loss` is on; the columns of the TS losses show "—" when
no TS loss is set; and `barrier`, `force` and `ts_time` show "—" when the
TS search found no TS at that iteration, or did not run
(`track_ts: false`). A "—" in `barrier` at the end of a stage means that the
stage ended with no TS, even if it converged; see {ref}`when-there-is-no-ts`.
The `grad` column jumps up and down instead of falling smoothly, which
{ref}`Convergence <integrator-tolerances>` explains.

The stage-end line reports the barrier (eV) and the Euclidean norm of the
force at the TS (eV/Å; fixed atoms left out, see {ref}`force-norm`) of the
final path, from the extra TS search at the end of the stage (see
{ref}`how-the-ts-is-found`):

```
stage 0 done  iters=5  time=0.4s  time/iter=0.0878s  barrier=119.2379  ts_force_norm=86.1377
```

When the path has no TS, or the stage has `track_ts` off, both values print
as `—`. Compare `ts_force_norm` with the force you aimed for (see
{ref}`convergence`).

(normal-run-warnings)=
## Warnings in a normal run

Three messages from padaquad, the package that computes the integrals,
also appear between the rows of a normal run. None of them means that the
run failed. In CPU runs of the examples of
{doc}`../getting_started/first_run`, the YAML run printed all three, and
the Python example, which has `track_loss` off, printed the first two.

- **`trade_speed_for_memory=True with result_device on the solver's device
  (cpu) ...`** appears only when the run is on the CPU, once per stage for
  each of the two integrals: the gradient integral, at the first
  iteration, and the loss integral, the first time it is computed. The
  option it names saves GPU memory by moving stored values off the GPU; on
  a CPU there is nowhere to move them, so it saves nothing and costs a
  little time. The results are not affected. Setting
  `trade_speed_for_memory: false` in `integrator_params` removes the
  message on a CPU; leave it on for GPU runs (see {ref}`memory-options`).
- **`The integral did not converge: 1 of 12 accepted steps (8.3%) do not
  meet the tolerance (atol=0, rtol=1) ...`** comes from the gradient
  integral, the one the optimizer steps on; its tolerances are the stage's
  own {confval}`integrator_params.atol` and
  {confval}`integrator_params.rtol`. In the runs above it appeared once,
  at iteration 55 of 95. One panel had been split
  {confval}`integrator_params.max_iter` times (5 by default) and still did
  not meet the tolerance, so padaquad accepted it as it was; the message's
  advice "raise max_adaptive_splits" names this limit. That panel started
  at $t = 0.315$, next to the TS at $t = 0.31$, where `pvre` has a corner
  (see {ref}`pvre`), and its error estimate does not
  shrink there as fast as on a smooth function. The extra error is of the
  kind that `rtol: 1.0` already allows (see {ref}`integrator-tolerances`).
  In a test of this run, `max_iter: 10` still gave the message (the panel
  at the cap of 10 splits) and `max_iter: 20` removed it; the stage then
  stopped at iteration 122 instead of 94, at the same barrier, 106.0346.
  Raising `max_iter` is therefore not needed. The message points to a
  problem when it counts failing steps "with a non-finite error ratio"
  (the path or potential returned NaN or infinite values; turn on
  {confval}`integrator_params.runtime_checks` to find where), or when it
  names panels "as narrow as float32 allows" (the integrated function jumps or is
  singular there). If it appears at most iterations, judge the stage by
  the `force` column, as for any noisy stage (see
  {ref}`if-a-stage-does-not-converge`).
- **`The integral did not converge: 3 of 28 accepted steps (10.7%) do not
  meet the tolerance (atol=0.0001, rtol=0) ...`** comes from the integral of
  the loss itself, which popcornn computes only to report it, at every
  iteration with `track_loss` on. Its tolerances `atol=0.0001, rtol=0`
  ({confval}`integrator_params.loss_atol` and
  {confval}`integrator_params.loss_rtol`) ask for an absolute error of
  $10^{-4}$, which is small compared with a typical loss (about 170 to 280
  in the run above), and some pieces of the path do not reach it within the
  allowed number of refinements. Only the reported loss value is affected,
  by about the error the message prints; the gradient, the optimizer's
  steps, the stopping rule and the TS search do not use this integral.

All three are Python `logging` warnings from padaquad's logger, so `quiet=True`
does not hide them. To hide them, add
`logging.getLogger("padaquad").setLevel(logging.ERROR)` (after
`import logging`) to your script; this also hides padaquad's other
warnings.

A `sequentiallr` schedule also makes torch print a deprecation warning at
each milestone; see {ref}`scheduler-examples`.

(logging-per-iteration-state)=
## Logging and the metrics file

The table is on by default, with no setup needed. It is written through
Python's standard `logging` module, at INFO, on loggers named
`popcornn.*`. Two {class}`~popcornn.Popcornn` arguments control where it
goes:

- {confval}`initialization_params.log_file` also writes the table to that
  file. The file is appended to, so a re-run adds to it; its folder is
  created if needed.
- {confval}`initialization_params.quiet` stops the screen output. With
  `log_file` set, the table then goes only to the file.

While it runs, popcornn attaches its own handlers to the `popcornn` logger
and turns off propagation to the root logger, so a root handler (fairchem
attaches one when UMA is imported) cannot print the table a second time.
Everything is removed again when the constructor or `optimize_path`
returns. A level you set yourself is respected:
`logging.getLogger("popcornn").setLevel(logging.DEBUG)` also shows the path
summary and the progress of the initial path fit, and `logging.WARNING`
hides the table.

To handle the output with your own logging configuration (for example
Hydra's job log), pass `quiet=True` and no `log_file`: popcornn then
attaches nothing, and the records follow your configuration. If you call
`logging.config.dictConfig` after importing popcornn, pass
`disable_existing_loggers=False`, otherwise it disables popcornn's loggers.

**The metrics file.** For a record of the numbers that a script can read,
set {confval}`initialization_params.log_path` to a folder. Each stage `i`
writes one line of JSON per iteration (the JSON Lines format) to
`<dir>/stage_<i>_metrics.jsonl`, overwriting a file of the same name. The
fields:

```
iter, loss, grad_norm, ts_loss, ts_grad_norm, tsr_loss, tsr_grad_norm, tsr_t_i, tsr_t_f, ts_loss_skips, lr, <scheduled values>, step_s, wall_s, converged, barrier, ts_force_norm, ts_time, n_peaks
```

`step_s` is the iteration's time and `wall_s` the time since the stage
started, in seconds; `converged` is whether the convergence check has
fired. `lr` and the scheduled values are those the iteration used. The
scheduled values are every weight and parameter that a
{ref}`scheduler <schedulers>` can change, scheduled or not:
`path_scale_<name>` for each path loss, `ts_scale_<name>` and
`tsr_scale_<name>` for each path loss of the TS loss and the TS region
loss, and `integration_envelope_strength` (with
`integration_envelope_order` or `integration_envelope_variance`) when the
stage has an integration envelope.

Rows are flushed each iteration so a killed run still leaves a valid file.
Which fields can be null:

- `barrier`, `ts_force_norm`, `ts_time` and `n_peaks` are non-null only in
  stages with `track_ts` on, and `barrier`, `ts_force_norm` and `ts_time`
  are also null on an iteration whose path has no TS.
- `loss` is non-null only when `track_loss` is on.
- `ts_loss` and `ts_grad_norm` (the `ts_loss` and `ts_grad` table columns)
  are null when the stage has no TS loss, when all its weights are 0 at that
  iteration (for example before a scheduled weight ramps up), or when the
  path has no TS; `ts_loss_skips` counts the iterations of the stage so far
  on which the TS losses were skipped.
- `tsr_loss`, `tsr_grad_norm`, `tsr_t_i` and `tsr_t_f` (the `tsr_*` table
  columns) are null in the same cases for the TS region loss (none set, all
  its weights 0 at that iteration, or no TS), and `tsr_loss` also when
  `track_loss` is off.

To follow the loss and the TS at every iteration, set `track_loss: true`
and keep `track_ts` on in `initialization_params`; a stage can override
`track_ts`. The two entries describe their cost.

(output-structures)=
## Output structures

After `optimize_path`, two methods return structures. Both return
`ase.Atoms` when the images were `ase.Atoms`, and plain numbers otherwise.

**{meth}`~popcornn.Popcornn.get_discrete_path`** evaluates the path at
evenly spaced values of `t` from 0 to 1, both included; the number of
points is its `num_record_points` argument, or by default the constructor's
{confval}`initialization_params.num_record_points`. The points are evenly
spaced in `t`, not in distance, so the structures are usually closer
together in some parts of the path than in others. Only positions are
computed: the returned `ase.Atoms` carry no energy or forces, and
`atoms.get_potential_energy()` raises `PropertyNotImplementedError`. For
bare-coordinate images it returns a list of `num_record_points` lists of
`D` numbers.

To get the energy profile along the path, evaluate the path itself with
`return_energies=True`. It uses the potential of the last stage that ran,
so run this after `optimize_path`:

```python
import torch

t = torch.linspace(0, 1, 101, device=reaction_path.device, dtype=reaction_path.dtype)
out = reaction_path.path(t, return_energies=True)  # the last stage's potential
energies = out.energies.detach().cpu().numpy().ravel()  # one energy per t
```

These are the same 101 values of `t` as `get_discrete_path()` with 101
points. All the points go to the potential in one call; on an MLIP, use
fewer points if that call runs out of memory.

{func}`~popcornn.find_ts` returns the path already evaluated this way: each `ase.Atoms` carries its own energy and forces, computed by your calculator, in a `SinglePointCalculator`, so `[atoms.get_potential_energy() for atoms in path]` is the energy profile and `ase.io.write` saves it with the structures.

**`reaction_path.path.ts`** holds the
{term}`transition state` found at the end of the last stage, as a
{class}`~popcornn.path.TSResult`: `found` (False when there is none), and
`time`, `positions`, `velocities` ($\mathrm{d}x/\mathrm{d}t$), `energy`, `force`, `force_mag`,
`force_norm`, `barrier`, `endpoint_energies` and `n_peaks`, as tensors in
the shapes that {ref}`how-the-ts-is-found` lists. For bare-coordinate images
read these fields directly, for example `path.ts.positions`.

**{meth}`~popcornn.Popcornn.ts_to_atoms`** turns a `TSResult` of atomic
images, such as `reaction_path.path.ts`, into an `ase.Atoms`. The `ase.Atoms` holds the energy and forces (eV
and eV/Å for most atomistic potentials; see {ref}`units`), so
`atoms.get_potential_energy()` and `atoms.get_forces()` work. When the last stage took your ASE calculator ({confval}`potential_params.calculator`), the calculator itself is attached, with its energy and forces computed at the TS, so the TS can go straight to a saddle-point optimizer (see {ref}`your-own-ase-calculator`); otherwise they are frozen in a `SinglePointCalculator`. Its ASE velocities are set to
$\mathrm{d}x/\mathrm{d}t$, the derivative of the positions along the path,
which is not a physical velocity; ASE stores velocities as momenta (mass
times velocity), so the `momenta` column of an XYZ file written from it
has no physical meaning. `ts_to_atoms` raises `ValueError` for bare-coordinate
images, and when there
is no TS (`ts.found` is False): the path has no energy peak between the endpoints that is higher
than both, the last stage ran with `track_ts` off, or `optimize_path` has
not run.

Every returned `ase.Atoms` carries the images' atomic numbers, cell,
periodic boundary conditions, `FixAtoms` constraint and tags, and the
charge and spin in `atoms.info` if your images set them. popcornn writes no
charge or spin that your images did not set, so a calculator you use on
the returned structures, such as UMA's for a saddle-point refinement,
fills in its own defaults as it did during the run
({ref}`tags-charge-and-spin`). Positions are wrapped into the cell for
periodic systems.

To write them yourself:

```python
from ase.io import write

write("path.xyz", reaction_path.get_discrete_path())
write("ts.xyz", reaction_path.ts_to_atoms(reaction_path.path.ts))
```

Open the xyz files in any molecular viewer (ASE's GUI, VMD, Avogadro,
OVITO).

(run-py-files)=
## Files written by `examples/run.py`

`examples/run.py` first imports the files given with `--import`, if any (they
register your own losses, potentials and paths; see {ref}`custom-losses`), then
passes the config's `initialization_params` to
{class}`~popcornn.Popcornn` and its list of `optimization_params` to
`optimize_path`, then writes these files to the current folder:

| File | Written when | Contents |
| --- | --- | --- |
| `popcornn_path.xyz` | images are `ase.Atoms` | The 101 structures of `get_discrete_path()`, positions only. |
| `popcornn_ts.xyz` | images are `ase.Atoms` and a TS was found | The structure of `ts_to_atoms(path.ts)`, with its energy and forces. Without a TS, `run.py` warns and writes no file. |
| `popcornn_path.pdf` | images are two-dimensional coordinates | The path drawn on the contours of the potential, with the TS marked when one was found. |
