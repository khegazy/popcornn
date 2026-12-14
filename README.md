# popcornn

**Pop**cornn (*Path Optimization with a Continuous Representation Neural
Network*) finds the transition state of a chemical reaction from its reactant
and product. It represents the reaction path as one smooth curve computed by a
small neural network, and trains the network until the path crosses the lowest
energy barrier it can find on your energy model: an analytic test surface, a
pair potential, or a machine-learned interatomic potential (MLIP) such as UMA,
MACE or Orb. The method is described in Hegazy et al., 2026, "Neural Network
Path Optimization for Finding Transition States on a Machine Learned
Potential", [arXiv:2611.22272](https://arxiv.org/abs/2611.22272).

**Documentation: <https://khegazy.github.io/popcornn/>** ·
**Paper: [arXiv:2611.22272](https://arxiv.org/abs/2611.22272)**

Three things to know before the first run:

- **Relax the reactant and product first**, on the same energy model and
  settings popcornn will use. popcornn does not relax them, and a run can
  converge without finding a transition state if they are not minima.
- **The converged path is not a minimum-energy path.** The recommended loss
  targets the transition state. Refine the reported transition state with a
  saddle-point optimizer, and run an intrinsic reaction coordinate
  calculation from it if you need the minimum-energy path.
- **Each iteration differentiates the forces along the path.** popcornn does this exactly, and fast, for PyTorch models: the analytic potentials, UMA, MACE and NewtonNet, given by name or as your own ASE calculator. Other ASE calculators are not supported: popcornn would have to take those derivatives by finite differences of the forces, whose error depends on the step and the precision, at about three calculator calls per point.

## Installation

```bash
pip install popcornn
```

or, for the latest version from GitHub:

```bash
git clone https://github.com/khegazy/popcornn.git
pip install -e ./popcornn
```

This installs everything the analytic potentials, the pair potentials and UMA
need (UMA's weights also need a Hugging Face login). Every other MLIP (MACE,
Orb, ...) needs its own package; see
[Potentials](https://khegazy.github.io/popcornn/user_guide/potentials.html).

## A first run

The two-dimensional Müller–Brown surface runs in under a minute on a CPU:

```python
from popcornn import Popcornn

run = Popcornn(
    images=[[-0.558, 1.442], [0.623, 0.028]],  # reactant, product
    path_params={"name": "mlp"},
    device="cpu",
)
converged = run.optimize_path(
    {
        "potential_params": {"name": "muller_brown"},
        "integrator_params": {
            "loss_names": "pvre",
            "max_batch": 1000,  # on a CPU, cap the points per call
            "trade_speed_for_memory": False,  # saves nothing on a CPU
        },
        "optimizer_params": {
            "optimizer": {"name": "adam", "lr": 0.01},
            "threshold": 0.1,
        },
    }
)
ts = run.path.ts  # the transition state: ts.found, ts.positions, ts.energy, ...
# for ase.Atoms images, run.ts_to_atoms(ts) returns it as an ase.Atoms
path = run.get_discrete_path()  # 101 points along the path
```

padaquad, the package that computes the path integrals, may log that an
integral "did not converge"; in this run that is expected
([why](https://khegazy.github.io/popcornn/user_guide/output.html#normal-run-warnings)).
The same run can be written as a YAML file and run with the script in the
`examples/` folder of the repository, which also holds configurations up to a
13-atom organic reaction on UMA:

```bash
cd examples
python run.py --config configs/muller_brown.yaml
```

The [examples page](https://khegazy.github.io/popcornn/examples/index.html)
lists every configuration, what it needs and how long it takes to run.
[Getting started](https://khegazy.github.io/popcornn/getting_started/index.html)
goes from here to a run on your own reaction.

## From your ASE calculator

If you already use an ASE calculator for UMA, MACE or NewtonNet, give popcornn the reactant and the product as `ase.Atoms` with that calculator attached. One call runs popcornn's two-stage recipe on the calculator and returns the TS with the same calculator attached:

```python
from ase.build import minimize_rotation_and_translation
from ase.io import read
from ase.optimize import BFGS
from fairchem.core import FAIRChemCalculator, pretrained_mlip
from popcornn import find_ts

# Your ASE calculator: UMA here. MACE's MACECalculator and NewtonNet's
# MLAseCalculator work the same way.
predictor = pretrained_mlip.get_predict_unit(
    "uma-s-1p1", device="cuda", inference_settings="batch"
)
calc = FAIRChemCalculator(predictor, task_name="omol")

reactant, product = read("reactant.xyz"), read("product.xyz")
for atoms in (reactant, product):
    atoms.info.update(charge=0, spin=1)  # UMA's omol task reads charge and spin
    atoms.calc = calc  # attach the calculator
    BFGS(atoms).run(fmax=0.01)  # relax on it: popcornn keeps the endpoints as given
minimize_rotation_and_translation(reactant, product)  # align the product

ts, path = find_ts(reactant, product)  # reads the calculator from reactant.calc
```

`ts` is the transition state as an `ase.Atoms`, with `calc` attached and its energy and forces computed there. `path` holds 101 structures from the reactant to the product, each with its own energy and forces, so `ase.io.write("path.xyz", path)` saves the energy profile. Without a GPU, use `device="cpu"`; `inference_settings="batch"` needs fairchem-core 2.26 or later. [Your own reaction](https://khegazy.github.io/popcornn/getting_started/your_reaction.html) explains each step, and how to refine the TS into a saddle point.

## Documentation

- [Getting started](https://khegazy.github.io/popcornn/getting_started/index.html):
  installation, a first run, and your own reaction.
- [User guide](https://khegazy.github.io/popcornn/user_guide/index.html):
  how popcornn works, and each topic in depth.
- [Configuration reference](https://khegazy.github.io/popcornn/configuration.html):
  every configuration key, with its type, default and effect.
- [API reference](https://khegazy.github.io/popcornn/reference/index.html):
  every public class and function.
- [Examples](https://khegazy.github.io/popcornn/examples/index.html):
  the shipped configurations, with their run times.
- [Quick reference](https://khegazy.github.io/popcornn/getting_started/quick_reference.html):
  one page for returning users and AI agents. Agents can also read
  [`llms.txt`](https://khegazy.github.io/popcornn/llms.txt) (an index of the
  pages), [`llms-core.txt`](https://khegazy.github.io/popcornn/llms-core.txt)
  (what a run needs, as plain text) and
  [`llms-full.txt`](https://khegazy.github.io/popcornn/llms-full.txt) (every
  page, API reference included).

## Citing

If you use popcornn in your research, please cite Hegazy et al., 2026,
[arXiv:2611.22272](https://arxiv.org/abs/2611.22272), and this repository.

## Support and contributing

popcornn is under active development. Open a
[GitHub issue](https://github.com/khegazy/popcornn/issues) for bugs or
questions; pull requests are welcome. The
[development page](https://khegazy.github.io/popcornn/development/index.html)
describes the setup, the checks every change must pass, and how the website
is built. [Where the code is](https://khegazy.github.io/popcornn/reference/source_map.html)
says what each folder of `popcornn/` holds and where to find each step of a run.
