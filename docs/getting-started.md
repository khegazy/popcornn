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
The shipped configs set `device: cuda`; on a machine without an NVIDIA
GPU, change it to `device: cpu` first.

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

While it runs, popcornn prints a progress table with one row per
[iteration](glossary.md#iteration); see
[Logging per-iteration state](advanced.md#logging-per-iteration-state).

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
  `unwrap_positions: false`.
- For UMA's molecular task, set the charge and the spin multiplicity on
  every structure (`charge=0 spin=1` on each frame's comment line of an
  extended XYZ file).

Intermediate structures are guesses: the path is first fitted through
them, then optimized freely.

A config for one reaction on UMA, following the recommended recipe of
[Convergence](convergence.md), with a target force of 0.05 eV/Å at the TS:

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
      rtol: 1.0                 # atol keeps its default, 0.0
    optimizer_params:
      optimizer:
        name: adam
        lr: 0.01
      threshold: 0.1            # 2 × target force 0.05 eV/Å; see Convergence
    num_optimizer_iterations: 1000
```

Every other setting keeps its default: among them, the `mlp` path's
`width: 128`, `depth: 2` and `activation: gelu`, the integrator's
`method: gk7` and `norm: '2'`, and `patience: 1`. The `device` defaults
to the GPU when one is available. To aim for another target force, see
[Convergence](convergence.md), which derives `threshold`, `rtol` and
`atol` from it. Every key is listed in the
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
   [path integral](glossary.md#path-integral) of the stage's
   [loss terms](glossary.md#loss-term) and its [gradient](glossary.md#gradient)
   with respect to the path's parameters, by
   [adaptive quadrature](glossary.md#adaptive-quadrature), and takes one
   optimizer step. With `track_ts` on (the default), it also searches the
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
