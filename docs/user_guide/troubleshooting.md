# Troubleshooting

Symptoms, their usual causes, and where the full explanation lives. Each
entry is a short diagnosis; follow its link for the details and the fix.

## No transition state found

**Symptom:** the stage-end line shows `barrier=—`, `run.py` warns
`No transition state found`, or `ts_to_atoms()` raises `ValueError`.

- **Every row shows "—" in `barrier` and `peaks`.** The last stage ran
  with `track_ts: false`. See {ref}`when-there-is-no-ts`.
- **`peaks` is 0, or the peak is not higher than both endpoints.** Usually
  an endpoint is not a minimum of the stage's potential (relaxed with
  another model, task, charge or spin). Check the endpoint forces as shown
  in {ref}`when-there-is-no-ts`, then relax the endpoints
  ({ref}`relax-the-endpoints`). Why this lets a stage converge without a
  TS: {ref}`endpoints-must-be-minima`.
- **UMA `omol` with no charge or spin set.** fairchem then assumes charge 0
  and spin multiplicity 1, and warns (`task_name='omol' detected, but spin
  multiplicity is not set in atoms.info`). For an ion or an open-shell
  molecule, set both on every image. See {ref}`tags-charge-and-spin`.

## A stage never converges

**Symptom:** the stage runs all `num_optimizer_iterations` and its flag in
`optimize_path`'s return value is False.

- **The `grad` column jumps up and down.** That is expected at `rtol: 1.0`;
  the path may well be converged. Read the stage-end `ts_force_norm`
  first. See {ref}`if-a-stage-does-not-converge`.
- **`peaks` is above 1.** The threshold then bounds a mix of forces at all
  peaks and dips. See "More than one barrier" in {ref}`choosing-threshold`.
- **A TS loss or TS region loss is set.** Convergence ignores it, but a
  large weight keeps the gradient norm up. See
  {ref}`transition-state-losses`.
- **Other terms, weights or an envelope in the path integral.** The
  recipe's threshold no longer applies. See {ref}`when-eq-2-does-not-apply`.
- **`patience` above 1.** Several low readings in a row are rare at
  `rtol: 1.0`. See {ref}`how-to-pick-patience`.

## The stage stops at once, or never checks

- **`ValueError` about schedules that "have no step after which they stop
  changing".** A schedule never ends, or popcornn cannot tell when it ends;
  set `start_threshold_after`. See {ref}`convergence-waits-for-the-schedules`.
- **A warning that the check starts at or after `num_optimizer_iterations`.**
  The schedules end too late for an early stop. Same section.

## The force at the TS is larger than the target

- **The path network is not the default.** $\sigma_{\min}$ changes, and with
  it the threshold. See {ref}`sigma-min-other-settings`.
- **Fixed atoms.** The `force` column includes them; the threshold does
  not. See {ref}`force-norm`.
- **Rounding $\sigma_{\min}$ to 1.** The recipe's bound is looser than its
  target at a TS away from the midpoint. See {ref}`choosing-threshold`.

## Out of memory

- **`torch.OutOfMemoryError` with "the batch size cannot be reduced", or
  `BackwardOutOfMemoryError`.** One point (or one panel) does not fit. See
  {ref}`which-out-of-memory-errors-stop-a-run`.
- **"Caught OOM in a call of ... points" warnings.** padaquad caught them
  and retried with smaller calls; the run goes on. Same section.
- **The process ends with "Killed" and no traceback, on a CPU.** The
  operating system ended it; pin `max_batch`. See {ref}`max-batch`.
- **Large systems (hundreds of atoms).** See {ref}`memory-options`.

## NaN or infinite values

- With {confval}`integrator_params.runtime_checks` off, a NaN or infinite
  value from the path or potential is accepted and reaches the gradient.
  Turn it on to find where it comes from; see {ref}`memory-options`.
- An MLIP stage that starts from a path on which atoms pass through each
  other returns meaningless energies; add a `repel` stage first. See
  {ref}`why-a-separate-repel-pre-step`.

## Slow runs

- **On a shared machine** PyTorch starts one CPU thread per core; set
  `OMP_NUM_THREADS`. See {ref}`first-run-cpu`.
- **An MLIP on a CPU** takes minutes per iteration even for 13 atoms. See
  {ref}`example-gg3`.
- **A smaller `rtol`** costs more points per iteration without making the
  stopping iteration less variable. See {ref}`if-a-stage-does-not-converge`.
- **The iteration count varies with the seed** from tens to hundreds of
  iterations. That is the noise of the stopping rule, not a regression. See
  {ref}`integrator-tolerances`.

## Messages that look like errors but are not

- padaquad's `trade_speed_for_memory=True with result_device on the
  solver's device (cpu)`, and its `The integral did not converge ...`
  for the gradient integral (your own `atol` and `rtol`) or for the
  `track_loss` integral (`atol=0.0001, rtol=0`). See
  {ref}`normal-run-warnings`, which also says when the second one does
  point to a problem.
- torch's `UserWarning: The epoch parameter in scheduler.step() ...` from
  `sequentiallr`. See {ref}`scheduler-examples`.

## Unexpected errors

- **`OSError: [Errno 524] Unknown error 524` while loading UMA** (`name:
  uma`), raised from `fcntl.flock` inside `huggingface_hub`. The folder
  where fairchem caches the weights is on a filesystem that refuses file
  locks, such as the home directory on a Perlmutter compute node. Point
  `FAIRCHEM_CACHE_DIR` at a folder on another filesystem. See
  {ref}`the weights cache of UMA <uma-weights-cache>`.
- **`TypeError: integrator_params: unknown key 'rtoll' (did you mean
  'rtol'?)`.** A misspelled key in any section of the configuration. The
  message starts with where the key sits (`initialization_params`,
  `path_params`, `potential_params`, `integrator_params`,
  `optimizer_params.ts_time_loss`, `integrator_params.loss_kwargs.pvre`, ...)
  and ends with the valid keys. It is raised by `Popcornn(...)` for
  `initialization_params` and `path_params`, and when a stage is built for
  the stage's keys. A required key that is missing, such as the `window` of
  a `ts_region_loss`, raises `TypeError` in the same form. See
  {ref}`configuration-reference`.
- **`ValueError: The 'linear' path (Linear) has no trainable
  parameters`.** The `linear` path cannot be optimized or fitted to
  intermediate images. See {ref}`linear`.
- **`ValueError: The integrator has no path losses`.** Set
  {confval}`integrator_params.loss_names`.
- **`ValueError` about periodic boundary conditions "some True and some
  False".** UMA with slab `pbc` such as `[True, True, False]`, on a
  fairchem-core older than 2.21.0. Upgrade it, or set `pbc` True on all
  three axes. See {ref}`potentials-and-the-cell`.
- **`ImportError` or `ModuleNotFoundError` for a potential.** Its package is
  not installed. See {ref}`machine-learned-interatomic-potentials`.
- **`mace` fails on its first evaluation** with `ImportError:
  'radius_graph' requires 'pyg-lib>=0.6.0'`. `pyg-lib` is missing
  (`torch-cluster` with `torch_geometric` 2.7 or earlier). Same section.
- **`Unknown loss 'name'` or another error about your own
  loss.** See the error table in {ref}`custom-losses`.
- **`ValueError` when images are read.** The images differ in atoms, cell,
  `pbc`, constraints, tags, charge or spin (including a charge or spin set
  on some images only), or use an unsupported constraint or file ending.
  See {doc}`structures`.

If none of these fits, open a
[GitHub issue](https://github.com/khegazy/popcornn/issues) with the full
traceback, the config and the popcornn and padaquad versions.
