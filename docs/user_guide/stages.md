# Stages

How a run is organized: a list of stages, each with its own potential,
loss, optimizer and stopping rule, run one after the other on the same
path. Read it to understand what one stage does at each iteration, what
carries over between stages, and why reactions that break bonds start with
a `repel` stage.

(what-a-stage-does)=
## What a run does

`Popcornn(...)` reads the images (see {doc}`structures`) and builds the
path. With intermediate images, it first fits the path through them (see
{ref}`intermediate-images`). Then each {term}`stage` passed to
{meth}`~popcornn.Popcornn.optimize_path`:

1. **Starts** from the path the previous stage left (or the initial path),
   with its own potential, integrator and optimizer.
2. **Iterates.** Each {term}`iteration` computes the {term}`gradient` of
   the {term}`path integral` of the stage's {term}`loss terms <loss term>`
   with respect to the path's parameters, by
   {term}`adaptive quadrature`, and takes one optimizer step. The integral
   itself is computed only with {confval}`initialization_params.track_loss`
   on, for the `loss` column. With
   {confval}`optimization_params.track_ts` on (the default), it also
   searches the path for the TS (see {ref}`how-the-ts-is-found`).
3. **Stops** when the {term}`gradient norm` has stayed below
   {confval}`optimizer_params.threshold` for
   {confval}`optimizer_params.patience` consecutive iterations, or after
   {confval}`optimization_params.num_optimizer_iterations` iterations (see
   {ref}`convergence`).
4. **Reports.** With `track_ts` on, it integrates the final path once more
   and searches it for the TS, so that the stage-end line of the progress
   table shows the barrier and the force at the TS. A stage with
   `track_ts: false` skips this and clears any TS found by an earlier
   stage.

`optimize_path` returns one flag per stage, True if the stage met its
convergence threshold (see {ref}`checking-which-stages-converged`).

(multi-stage-optimization)=
## Multi-stage optimization

{meth}`~popcornn.Popcornn.optimize_path` accepts any number of stage dicts;
the keys of one stage are the entries under {ref}`optimization_params`.
Each stage starts from the path the previous one ended with, and builds its
own potential, integrator and optimizer. The common pattern is a stage that
removes atom clashes, followed by a stage on a machine-learned interatomic
potential ({term}`MLIP`) that finds the TS. This is
`examples/configs/gg3.yaml` written in Python, with `mep` a `Popcornn`
object built from the images:

```python
mep.optimize_path(
    {
        # stage 1: cheap repulsive geodesic interpolation
        "potential_params": {"name": "repel"},
        "integrator_params": {"path_integrand_names": "geodesic", "rtol": 1.0},
        "optimizer_params": {
            "optimizer": {"name": "adam", "lr": 0.01},
            "threshold": 0.1,
        },
        "num_optimizer_iterations": 1000,
        "track_ts": False,  # no TS search while interpolating
    },
    {
        # stage 2: MLIP-driven TS search
        "potential_params": {
            "name": "uma",
            "model_name": "uma-s-1p1",
            "task_name": "omol",
        },
        "integrator_params": {"path_integrand_names": "pvre", "rtol": 1.0},
        "optimizer_params": {
            "optimizer": {"name": "adam", "lr": 0.01},
            "threshold": 0.1,
        },
        "num_optimizer_iterations": 1000,
    },
)
```

{func}`~popcornn.default_stages` returns these two stage dicts, with the potential of the second stage of your choice, for example `default_stages({"calculator": calc})`; on a CPU it adds the settings of {ref}`first-run-cpu`. {func}`~popcornn.find_ts` runs them on the calculator attached to your structures.

You can chain more stages, for example to switch integrands, lower the
learning rate, or change potentials. **What carries over:** the path's
network parameters, from stage to stage. **What starts again** in each
stage: everything else, including the schedules (see {ref}`schedulers`)
and the batch size the integrator found (see {ref}`max-batch`).

A stage's `track_ts` overrides {confval}`initialization_params.track_ts`.
`track_ts: false` belongs only in an interpolation stage that is followed
by another stage: the last stage must search for the TS, or there is none
to report (see {ref}`when-there-is-no-ts`).

For the stage that finds the TS, use `pvre` with the threshold of
{ref}`convergence`; {ref}`loss-functions` explains why the smooth variants
are not recommended there.

(why-a-separate-repel-pre-step)=
## Why a separate `repel` stage

MLIPs are trained on physically reasonable geometries. When the straight
line between reactant and product brings two atoms to, say, 0.3 Å of each
other, an MLIP returns meaningless energies there, and an optimization on
it can fail. The soft-repulsive `repel` potential, run with
`path_integrand_names: geodesic`, performs
{term}`geodesic interpolation`: it bends the path so that atoms do not pass
through each other, without looking for a transition state. Run it as a
first stage, with `track_ts: false`, then switch to the MLIP in a second
stage. Add it for reactions that form or break covalent bonds; the shipped
`examples/configs/gg3.yaml` follows this pattern.

The interpolation stage of `gg3.yaml` uses the same tolerances and
threshold as its UMA stage. That `threshold: 0.1` is an empirical value,
not derived from a target force: the `repel` energy has no units, and the
derivation of {ref}`convergence` holds only for `pvre`. The stage only
needs to remove atom clashes.
