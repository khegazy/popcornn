# Your own reaction

From a reactant and a product of your own to a refined transition state
(TS), on a machine-learned interatomic potential ({term}`MLIP`). The
example uses UMA; the steps are the same for any MLIP.

1. **Relax** the reactant and the product on the MLIP.
2. **Prepare** one file with the reactant first and the product last.
3. **Run** popcornn with two stages: one that removes atom clashes, one
   that finds the TS.
4. **Read** the result.
5. **Refine** the TS with a saddle-point optimizer and check it with an
   intrinsic reaction coordinate (IRC) calculation.

(relax-the-endpoints)=
## 1. Relax the endpoints

**Relax the reactant and the product on the potential and settings of the
stage that will find the TS**: the same MLIP model, the same `task_name`,
and the same charge and spin. Popcornn does not do this for you. It keeps
the reactant and product fixed exactly as given, and it measures the
barrier from them (Hegazy et al., 2026,
[arXiv:2611.22272](https://arxiv.org/abs/2611.22272), Methods, section
"Input Endpoints into Popcornn": popcornn "takes optimized endpoints as
inputs" and "does not optimize the endpoints"). Structures relaxed with
DFT, with another MLIP, or with another task, charge or spin are in
general not minima of the stage's potential. With such endpoints, a run can
converge and still find no TS; {ref}`endpoints-must-be-minima` explains why
and gives an example.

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

`fmax` is the largest force on any one atom at which BFGS stops. The paper
relaxed its endpoints with BFGS on the MLIP without stating a threshold;
0.01 eV/Å is the one it used to refine its TSs (Methods, section "TS
Optimization"). For a model loaded with `name: mace`, MACE's ASE calculator
is
`MACECalculator(model_paths="<the same model_path>", device="cuda", default_dtype="float32")`,
imported with `from mace.calculators import MACECalculator` (from the
[MACE README](https://github.com/ACEsuit/mace); not tested here). For a
potential without an ASE calculator, check the forces at the endpoints with
the snippet of {ref}`when-there-is-no-ts`.

## 2. Prepare the images

If you have intermediate structures, for example from an earlier NEB run,
add them between the reactant and the product; they are guesses, which the
path is first fitted through and then optimized freely
({ref}`intermediate-images`). {doc}`../user_guide/structures` covers the
details; in short:

- The structures must have the **same atoms in the same order**.
- They must be **aligned**: popcornn does not remove rotation or
  translation between them.
- For **periodic** systems, popcornn unwraps each structure against the
  previous one, assuming that no atom moves more than half a cell between
  them; if one does, unwrap them yourself and set
  `unwrap_positions: false`. Of the MLIPs, only `uma` builds periodic
  neighbors, and it needs `pbc` True along all three cell vectors (or all
  False); for a molecule, set `pbc` False. See
  {ref}`potentials-and-the-cell`.
- For UMA's molecular task (`omol`), set the **charge and the spin
  multiplicity** on every structure (`charge=0 spin=1` on each frame's
  comment line of an extended XYZ file, or `atoms.info` in Python). A
  missing spin silently becomes 0; see {ref}`tags-charge-and-spin`.

## 3. Run two stages

For reactions that form or break covalent bonds, a first {term}`stage`
removes atom clashes by {term}`geodesic interpolation` with the `repel`
potential, before the MLIP stage finds the TS (see
{ref}`why-a-separate-repel-pre-step`). These are the two stages of
`examples/configs/gg3.yaml`:

```yaml
initialization_params:
  images: my_reaction.xyz       # reactant first, product last
  path_params:
    name: mlp                   # required: the neural-network path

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
  - potential_params:
      name: uma
      model_name: uma-s-1p1
      task_name: omol
    integrator_params:
      path_integrand_names: pvre
      rtol: 1.0                 # relative error tolerance of the integral
    optimizer_params:
      optimizer:
        name: adam
        lr: 0.01
      threshold: 0.1            # 2 × the target force norm (0.05 eV/Å); a gradient norm, not a force
    num_optimizer_iterations: 1000
```

Run it with `python run.py --config my_config.yaml` from a folder that
holds `run.py` and `my_reaction.xyz`.

**The settings.** The UMA stage follows the recipe of {ref}`convergence`
for a target of 0.05 eV/Å on the Euclidean norm of the force over all
coordinates at the TS, which is not fmax (see {ref}`force-norm`).

- {confval}`integrator_params.rtol` and {confval}`integrator_params.atol`,
  the integrator's error tolerances, keep the recipe's values `1.0` and
  `0.0` (the defaults); `rtol` is written out because the recipe depends
  on it (see {ref}`integrator-tolerances`).
- {confval}`optimizer_params.threshold` bounds the {term}`gradient norm`,
  not a force; the recipe sets it to twice the target force norm, and
  {ref}`choosing-threshold` derives it for another target.
- The interpolation stage's `threshold: 0.1` is an empirical value, not
  derived from a target force: the `repel` energy has no units, and the
  derivation holds only for `pvre`.
- Every other setting keeps its default, which the
  {ref}`configuration-reference` lists. The recipe assumes the default
  `mlp` network ({ref}`mlp-default`); changing it changes the threshold.
  The {confval}`initialization_params.device` defaults to the GPU when one
  is available.

**On a CPU**, add {confval}`integrator_params.max_batch` to every stage, as
{ref}`first-run-cpu` explains: 1000 for the `repel` stage, and for the UMA
stage about 20 (enough for 13 atoms on UMA), lowering it if the
process runs out of memory or is killed; each point needs second
derivatives of the energy, so the memory of one call grows faster than the
number of points in it (see {ref}`max-batch`). Also add
`trade_speed_for_memory: false` to the `integrator_params` of both stages
(see {ref}`first-run-cpu`). Expect it to be slow: for
the 13-atom `gg3` reaction, one iteration of the UMA stage took about 5 s
on an A100 GPU and 105 to 366 s on 8 CPU threads (see
{ref}`example-gg3`).

:::{admonition} Using MACE instead of UMA
- **The stage.** Replace the UMA stage's `potential_params` with
  `{name: mace, model_path: path/to/model.model}`, a MACE model saved
  whole with `torch.save`, such as the MACE-OFF `.model` files; the other
  keys of the stage stay as they are. See {ref}`mace`. In Python, `{"calculator": calc}` with your `MACECalculator` (for example `mace_off()`) works too, and also handles periodic boxes; see {ref}`your-own-ase-calculator`.
- **The install.** `pip install mace-torch`, plus the `torch-cluster`
  wheel that matches your PyTorch and CUDA versions; without
  `torch-cluster` the stage fails at its first evaluation. See
  {ref}`machine-learned-interatomic-potentials`.
- **Periodic boxes.** The `mace` wrapper builds no periodic neighbors, so
  use it only with `pbc` False on every image (molecules and clusters);
  for a slab or a bulk system, use `uma`. See {ref}`potentials-and-the-cell`.
- **Charge, spin and units.** The wrapper passes no charge or spin to the
  model, so choose a model trained for your system's charge and spin
  state. Energies and forces are in the units of the model's training
  data, which sets the units of the force target behind `threshold`.
:::

### The same run in Python

In Python, the UMA stage can take the calculator you relaxed the endpoints with, `calc` below, instead of a `name`: popcornn then runs that calculator's own model, and returns the TS with the calculator attached (see {ref}`your-own-ase-calculator`). Any ASE calculator works this way; those of UMA, MACE and NewtonNet run as fast as the potential by `name`.

```python
from ase.io import read, write
from fairchem.core import FAIRChemCalculator, pretrained_mlip
from popcornn import Popcornn

# The calculator of step 1.
calc = FAIRChemCalculator(
    pretrained_mlip.get_predict_unit("uma-s-1p1", device="cuda"), task_name="omol"
)

images = read("my_reaction.xyz", index=":")
for atoms in images:
    atoms.info.update(charge=0, spin=1)  # total charge and spin multiplicity, for UMA

mep = Popcornn(
    images=images,
    path_params={"name": "mlp"},
    track_loss=True,  # also show the loss in the progress table
)

converged = mep.optimize_path(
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
        "potential_params": {"calculator": calc},  # or {"name": "uma", ...} as in the YAML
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

## 4. Read the result

- **`converged`** holds one flag per stage, True if the stage met its
  `threshold`. True says only that the gradient norm fell below
  `threshold`; it does not say that a TS was found. A stage that runs out
  of iterations has not necessarily failed; see
  {ref}`if-a-stage-does-not-converge`.
- **The stage-end line** of the UMA stage gives `barrier` (eV) and
  `ts_force_norm` (eV/Å) of the final path. Compare `ts_force_norm` with
  your target; `barrier=—` means no TS (see {ref}`when-there-is-no-ts`).
- **`popcornn_path.xyz`** holds the path as 101 structures, positions only;
  **`popcornn_ts.xyz`** holds the TS with its energy and forces. `get_ts()`
  raises `ValueError` when the path has no TS, or when the last stage ran
  with `track_ts` off; `run.py` catches this and warns instead. Open the
  files in any molecular viewer (ASE's GUI, VMD, Avogadro, OVITO).
  {ref}`output-structures` describes what they contain, and how to get the
  energy profile along the path.
- **The barrier** is a potential-energy difference to an unrefined TS
  (see {ref}`what-the-barrier-is`).

(refine-the-ts)=
## 5. Refine and check the TS

The popcornn TS is a **good guess**, not a converged saddle point. To get
one:

1. Start from the popcornn TS.
2. Run a saddle-point optimizer (for example
   [Sella](https://github.com/zadorlab/sella)) to converge to the saddle
   point of the potential.
3. Run IRC calculations forward and backward from the saddle point, relax
   their two ends, and check that they are your reactant and product.

The paper does steps 2 and 3 with Sella on the same MLIP as the path, with
a convergence threshold of 0.01 eV/Å for both (Hegazy et al., 2026,
[arXiv:2611.22272](https://arxiv.org/abs/2611.22272), Methods, section "TS
Optimization"; Sella is due to Hermes et al., 2022, *J. Chem. Theory
Comput.*, pp. 6974–6988,
[doi:10.1021/acs.jctc.2c00395](https://doi.org/10.1021/acs.jctc.2c00395)).
An outline through ASE, with UMA as the potential, follows. It uses the
`Sella` and `IRC` classes as Sella's
[wiki](https://github.com/zadorlab/sella/wiki) shows them; it is **not
tested** here, since Sella is not a popcornn dependency
(`pip install sella`).

```python
from ase.io import read
from fairchem.core import FAIRChemCalculator, pretrained_mlip
from sella import IRC, Sella

# After the Python run of step 3 with {"calculator": calc}, mep.get_ts() comes
# back with calc attached: ts = mep.get_ts() replaces the four lines below.
predictor = pretrained_mlip.get_predict_unit("uma-s-1p1", device="cuda")
ts = read("popcornn_ts.xyz")
ts.info.update(charge=0, spin=1)  # as in the popcornn run
ts.calc = FAIRChemCalculator(predictor, task_name="omol")

# Step 2: Sella's default order=1 searches for a first-order saddle point.
Sella(ts, trajectory="sella.traj").run(fmax=0.01, steps=1000)

# Step 3: an IRC in each direction from the saddle point.
irc = IRC(ts, trajectory="irc.traj", dx=0.1, eta=1e-4, gamma=0.4)
irc.run(fmax=0.01, steps=1000, direction="forward")
irc.run(fmax=0.01, steps=1000, direction="reverse")
```

`irc.traj` then holds the IRC in both directions. Relax the structures at
its two ends (for example with `BFGS`, as in {ref}`relax-the-endpoints`)
and compare their bonds with those of your reactant and product. The paper
also gives Sella the MLIP's full Hessian (the matrix of second derivatives
of the energy) at every step (Yuan et al., 2024, *Nat. Commun.* 15,
[doi:10.1038/s41467-024-52481-5](https://doi.org/10.1038/s41467-024-52481-5));
the outline above leaves Sella to estimate the curvature it needs, which is
Sella's default.

Refine on the same potential as the path first: the popcornn TS is a guess
for a saddle point of that potential, not of another one. If you need
energies at a higher level of theory, such as DFT, a common next step is to
start a TS optimization at that level from the refined MLIP saddle point
and confirm it with an IRC at that level; this is a general suggestion,
not part of the paper's workflow.

## Where to go next

- {doc}`../user_guide/how_it_works` for the background.
- {doc}`../user_guide/potentials` to install and configure another MLIP.
- {doc}`../user_guide/memory` if a run fails because the GPU runs out of
  memory.
- {doc}`quick_reference` for a one-page summary.
