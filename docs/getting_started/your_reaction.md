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
# device="cpu" without a GPU. inference_settings="batch" turns off GPU
# defaults that popcornn cannot differentiate or that lower the precision
# (fairchem-core 2.26 or later; leave it out before 2.26).
predictor = pretrained_mlip.get_predict_unit(
    "uma-s-1p1", device="cuda", inference_settings="batch"
)
reactant, product = read("reactant.xyz"), read("product.xyz")
for atoms in (reactant, product):
    atoms.info.update(charge=0, spin=1)
    atoms.calc = FAIRChemCalculator(predictor, task_name="omol")
    BFGS(atoms).run(fmax=0.01)  # eV/Å
    atoms.calc = None  # write positions only

minimize_rotation_and_translation(reactant, product)  # rotates and moves the product
write("my_reaction.xyz", [reactant, product])  # reactant first, product last
```

To run popcornn from Python, you can skip the file: leave out `atoms.calc = None`, so that the relaxed `reactant` and `product` keep their calculator, and pass them to `find_ts` ({ref}`the-same-run-in-python`).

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
  `unwrap_positions: false`. Of the MLIPs by `name`, `uma` and `orb` build
  periodic neighbors (for `uma`, mixed `pbc`, such as a slab's
  `[True, True, False]`, needs fairchem-core 2.21.0 or later);
  `mace`, `newtonnet`, `ani` and `leftnet` raise
  `ValueError` for periodic images (in Python, your own `MACECalculator`
  or NewtonNet `MLAseCalculator` handles them). For a molecule, set `pbc`
  False. See {ref}`potentials-and-the-cell`.
- For UMA's molecular task (`omol`), set the **charge and the spin
  multiplicity** on every structure (`charge=0 spin=1` on each frame's
  comment line of an extended XYZ file, or `atoms.info` in Python). A
  missing one gets fairchem's default, charge 0 and spin 1, with a
  warning; see {ref}`tags-charge-and-spin`.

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
      loss_names: geodesic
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
      loss_names: pvre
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
- **The install.** `pip install mace-torch`, plus the `pyg-lib` wheel
  that matches your PyTorch and CUDA versions (`torch-cluster` with
  `torch_geometric` 2.7 or earlier); without it the stage fails at its
  first evaluation. See {ref}`machine-learned-interatomic-potentials`.
- **Periodic boxes.** `name: mace` builds no periodic neighbors, so it
  raises `ValueError` unless `pbc` is False on every image (molecules and
  clusters); for a slab or a bulk system, use your `MACECalculator` in
  Python, or `uma`. See {ref}`potentials-and-the-cell`.
- **Charge, spin and units.** The wrapper passes no charge or spin to the
  model, so choose a model trained for your system's charge and spin
  state. Energies and forces are in the units of the model's training
  data, which sets the units of the force target behind `threshold`.
:::

(the-same-run-in-python)=
### The same run in Python

From the relaxed `reactant` and `product` of step 1, with their calculator still attached, {func}`~popcornn.find_ts` runs these two stages on that calculator and returns the TS with the calculator attached, together with the path:

```python
from ase.io import write
from popcornn import find_ts

# reactant and product of step 1: relaxed, aligned, with charge and spin in
# atoms.info and the FAIRChemCalculator still attached.
ts, path = find_ts(reactant, product)
write("popcornn_path.xyz", path)  # 101 structures, with their energies and forces
write("popcornn_ts.xyz", ts)  # ts.calc is the calculator of step 1
```

What `find_ts` does for you:

- **The calculator** is read from `reactant.calc`, or from `product.calc` if the reactant has none; `calculator=calc` gives it explicitly. A `SinglePointCalculator`, which `ase.io.read` attaches to structures read with their energies, holds stored results only and is never used. It must be the calculator of UMA, MACE or NewtonNet, whose PyTorch model popcornn runs and differentiates itself, as fast as the potential by `name`; any other raises `TypeError` before anything runs ({ref}`your-own-ase-calculator`).
- **The endpoints** are evaluated once before the run, after the settings are checked, so that a calculator that fails, fails at once; a warning is logged when the largest force on an atom of either is above 0.05 eV/Å, a sign that it was not relaxed on this calculator. popcornn works on copies, so the positions, `info` and calculators of `reactant` and `product` are not changed. The calculator itself is used, though, and an ASE calculator keeps the results of its last call only: afterwards they are the TS's, and `ase.io.write` of an endpoint would write them (`reactant.get_potential_energy()` computes the reactant's again). Of intermediate images, only the positions are used.
- **The stages** are those of the YAML above, from {func}`~popcornn.default_stages`, with the CPU settings above added when the run is on a CPU. Its other keywords are those of `Popcornn`, such as `device`, `dtype`, `seed` and `log_file`, plus `intermediates`, `num_optimizer_iterations` and `max_batch`.
- **The result.** The TS is a copy of the reactant (its `info`, arrays and constraints) at the TS, with the calculator attached and its energy and forces computed there, and no velocities. Each structure of the path carries its own energy and forces, computed by the calculator. If the TS stage ends without reaching its threshold, a warning is logged and the TS is returned anyway; `ts.get_forces()` tells how far it is from a saddle point. If the final path has no TS, a warning is logged and the TS is None, with the path returned for a look at its energy profile. The warnings go where popcornn's progress log goes, `log_file` included.

To change a setting of the recipe, run its stages through `Popcornn` yourself; this also gives you the convergence flags:

```python
from popcornn import Popcornn, default_stages

reaction_path = Popcornn(
    images=[reactant, product],
    path_params={"name": "mlp"},
    track_loss=True,  # also show the loss in the progress table
)
# Or {"name": "uma", ...} as in the YAML.
stages = default_stages({"calculator": reactant.calc})
stages[1]["num_optimizer_iterations"] = 2000
converged = reaction_path.optimize_path(*stages)
write("popcornn_path.xyz", reaction_path.get_discrete_path())
write(
    "popcornn_ts.xyz", reaction_path.ts_to_atoms(reaction_path.path.ts)
)  # with the calculator attached, as from find_ts
```

## 4. Read the result

- **`converged`** (from `optimize_path`; `find_ts` logs a warning instead) holds one flag per stage, True if the stage met its
  `threshold`. True says only that the gradient norm fell below
  `threshold`; it does not say that a TS was found. A stage that runs out
  of iterations has not necessarily failed; see
  {ref}`if-a-stage-does-not-converge`.
- **The stage-end line** of the UMA stage gives `barrier` (eV) and
  `ts_force_norm` (eV/Å) of the final path. Compare `ts_force_norm` with
  your target; `barrier=—` means no TS (see {ref}`when-there-is-no-ts`).
- **`popcornn_path.xyz`** holds the path as 101 structures: with their energies and forces when written from `find_ts`, positions only from `run.py` or `get_discrete_path()`;
  **`popcornn_ts.xyz`** holds the TS with its energy and forces. `ts_to_atoms(path.ts)`
  raises `ValueError` when the path has no TS (`path.ts.found` is False), or when the last stage ran
  with `track_ts` off; `run.py` checks `path.ts.found` and warns instead. Open the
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

# After ts, path = find_ts(reactant, product) (step 3, in Python), ts already
# has the calculator attached and replaces the four lines below.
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
