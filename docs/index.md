# popcornn

**Pop**cornn (*Path Optimization with a Continuous Representation Neural
Network*) finds the transition state of a chemical reaction from its reactant
and product. It represents the reaction path as one smooth curve computed by a
small neural network, and trains the network until the path crosses the lowest
energy barrier it can find on your energy model: an analytic test surface, a
pair potential, or a machine-learned interatomic potential (MLIP) such as UMA,
MACE or Orb. The method is described in Hegazy et al., 2026,
[arXiv:2611.22272](https://arxiv.org/abs/2611.22272).

```python
from popcornn import Popcornn

adam = {"optimizer": {"name": "adam", "lr": 0.01}, "threshold": 0.1}
# The reactant is the first structure in the file, the product the last. For UMA
# omol, each structure's atoms.info must hold its charge and spin multiplicity.
run = Popcornn(images="reaction.xyz", path_params={"name": "mlp"})
run.optimize_path(
    # Stage 1: bend the starting path so that no atoms overlap (cheap).
    {
        "potential_params": {"name": "repel"},
        "track_ts": False,
        "integrator_params": {"loss_names": "geodesic"},
        "optimizer_params": adam,
    },
    # Stage 2: move the path across the lowest barrier on the MLIP. In Python,
    # {"calculator": calc} also works: your own ASE calculator, attached to the TS.
    {
        "potential_params": {
            "name": "uma",
            "model_name": "uma-s-1p1",
            "task_name": "omol",
        },
        "integrator_params": {"loss_names": "pvre"},
        "optimizer_params": adam,
    },
)
ts = run.ts_to_atoms(run.path.ts)  # the transition state, as an ase.Atoms
```

From `ase.Atoms` with your own ASE calculator of UMA, MACE or NewtonNet attached, one call runs the same two stages on it, and the TS comes back with the calculator attached:

```python
from popcornn import find_ts

# reactant, product: ase.Atoms relaxed on your calculator calc, and aligned.
reactant.calc = calc
product.calc = calc
ts, path = find_ts(reactant, product)  # ts.calc is calc
```

::::{grid} 1 2 2 3
:gutter: 3

:::{grid-item-card} Getting started
:link: getting_started/index
:link-type: doc

Install popcornn, run a first example, then run your own reaction.
:::

:::{grid-item-card} User guide
:link: user_guide/index
:link-type: doc

How popcornn works, and each topic in depth: structures, potentials, losses,
stages, convergence, memory, output and extending popcornn.
:::

:::{grid-item-card} Configuration reference
:link: configuration
:link-type: doc

Every key of a run's configuration, with its type, default and effect.
:::

:::{grid-item-card} API reference
:link: reference/index
:link-type: doc

Every public class and function, generated from the docstrings.
:::

:::{grid-item-card} Examples
:link: examples/index
:link-type: doc

The shipped configurations, from two-dimensional surfaces to an organic
reaction on UMA.
:::

:::{grid-item-card} Quick reference
:link: getting_started/quick_reference
:link-type: doc

One page with the minimal run, the keys you change most, the outputs and the
errors. Also the starting point for AI agents.
:::
::::

## Know these before your first run

- **Set the charge and spin multiplicity** in each structure's `atoms.info`
  when the energy model needs them, as UMA's `omol` task does; a missing
  value gets fairchem's default, charge 0 and spin 1 for `omol`
  ({ref}`tags-charge-and-spin`).
- **Relax the reactant and product first**, on the same energy model and
  settings popcornn will use. popcornn does not relax them, and a run can
  converge without finding a transition state if they are not minima
  ({ref}`endpoints-must-be-minima`).
- **The converged path is not a minimum-energy path.** The recommended loss
  targets the transition state, and the path's shape away from it is not
  determined. Refine the reported transition state with a saddle-point
  optimizer, and run an intrinsic reaction coordinate calculation from it if
  you need the minimum-energy path ({ref}`what-the-barrier-is`).
- **Each iteration differentiates the forces along the path** ({doc}`user_guide/how_it_works`). popcornn does this exactly, and fast, for PyTorch models: the analytic potentials, UMA, MACE and NewtonNet, given by name or as your own ASE calculator. Other ASE calculators are not supported: popcornn would have to take those derivatives by finite differences of the forces, whose error depends on the step and the precision, at about three calculator calls per point ({ref}`your-own-ase-calculator`).

## Find it fast

| I want to… | Go to |
| --- | --- |
| Look up what a configuration key does, or its default | {doc}`configuration` |
| Choose `threshold`, or understand why a stage did not stop | {doc}`user_guide/convergence` |
| Fix a GPU out-of-memory error | {doc}`user_guide/memory` |
| Pick or combine loss terms (`pvre`, `geodesic`, ...) | {doc}`user_guide/losses` |
| Use a TS loss, a scheduler or an integration envelope | {doc}`user_guide/ts_search`, {doc}`user_guide/schedules` |
| Set up an MLIP (UMA, MACE, Orb, ...) | {doc}`user_guide/potentials` |
| Read the progress table or the metrics file | {doc}`user_guide/output` |
| Diagnose a run that misbehaves | {doc}`user_guide/troubleshooting` |
| Write my own path loss, potential, path or scheduler | {doc}`user_guide/extending` |
| Find where a class or step is in the code | {doc}`reference/source_map` |
| See the math behind the convergence recipe | {doc}`theory/derivation` |

**For AI agents:** the site's root has
[`llms.txt`](https://khegazy.github.io/popcornn/llms.txt), an index of these
pages, and two plain-text copies of them:
[`llms-core.txt`](https://khegazy.github.io/popcornn/llms-core.txt) (what a
run needs) and [`llms-full.txt`](https://khegazy.github.io/popcornn/llms-full.txt)
(every page, API reference included).
Start with the {doc}`getting_started/quick_reference`.

```{toctree}
:hidden:
:maxdepth: 2

getting_started/index
user_guide/index
configuration
reference/index
examples/index
theory/derivation
glossary
release_notes
about
development/index
```
