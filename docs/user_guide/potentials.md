# Potentials

A *potential* is the energy model: given a batch of
{term}`configurations <configuration>` it returns their energies and,
usually, the forces on the atoms. This page lists what popcornn ships
(analytic test surfaces, simple pair potentials, and wrappers around
external machine-learned interatomic potentials, {term}`MLIPs <MLIP>`),
what each needs installed, and the pitfalls of each wrapper. Read it when
you pick or install a potential.

Each {term}`stage` picks its own potential with
{confval}`optimization_params.potential_params`: a
{confval}`potential_params.name` (case-insensitive) plus that potential's
own keys, which are the arguments of its class (linked in each section
below).

```yaml
optimization_params:
  - potential_params:
      name: uma
      model_name: uma-s-1p1
      task_name: omol
    ...
```

In Python, {func}`~popcornn.potentials.get_potential` builds a potential by
the same name. An unknown name raises `ValueError`.

In Python, a stage can instead take the ASE calculator you already use, with {confval}`potential_params.calculator` in place of `name`, and {func}`~popcornn.find_ts` reads it from your structures; see {ref}`your-own-ase-calculator`. This is the simplest way to run popcornn on an MLIP.

(your-own-ase-calculator)=
## Your own ASE calculator

Use the calculator object itself. The same object then relaxes the endpoints, finds the path and refines the TS ({ref}`refine-the-ts`), so all three steps use the same model, task, precision and device, and popcornn loads nothing a second time. {func}`~popcornn.find_ts` reads it from the structures and runs the two stages of {func}`~popcornn.default_stages` on it ({ref}`the-same-run-in-python` lists what else it does):

```python
from fairchem.core import FAIRChemCalculator, pretrained_mlip
from popcornn import find_ts

# inference_settings="batch" (fairchem-core 2.26 or later; leave it out before
# 2.26): on a GPU, the default settings may run kernels popcornn cannot
# differentiate, or lower the precision with TF32.
predictor = pretrained_mlip.get_predict_unit(
    "uma-s-1p1", device="cuda", inference_settings="batch"
)
calc = FAIRChemCalculator(predictor, task_name="omol")

# reactant, product: ase.Atoms relaxed on calc, and aligned.
reactant.calc = calc
product.calc = calc
# ts.calc is calc, with its energy and forces at the TS.
ts, path = find_ts(reactant, product)
```

With `Popcornn`, give it as the stage's potential:

```python
mep.optimize_path(
    {"potential_params": {"name": "repel"}, ...},  # geodesic interpolation
    {"potential_params": {"calculator": calc}, ...},  # the TS-finding stage
)
ts = mep.get_ts()  # ts.calc is calc
```

A calculator is a Python object, so it cannot be given in a YAML file; there, use the potential's `name` and keys as before. The two ways can be mixed: a stage by name, such as `repel`, followed by a stage on a calculator.

**Which calculators.** popcornn's losses need the derivative of the forces with respect to the positions, which an ASE calculator does not return. So popcornn takes only the calculators of PyTorch models it can run and differentiate itself: fairchem's `FAIRChemCalculator` (UMA), MACE's `MACECalculator` (including `mace_mp()` and `mace_off()`, but not `mace_mp(dispersion=True)`, which returns a `SumCalculator`) and NewtonNet's `MLAseCalculator`. It calls the calculator's own model on whole batches of configurations and differentiates it exactly by {term}`autograd`, as fast as the potential by `name`. Each configuration is converted as the calculator converts it, so the results are the calculator's: for MACE this includes periodic copies and no neighbor cap, unlike `name: mace`. Any other calculator raises `TypeError` before any stage runs; for another potential, use it by `name`, or write your own ({ref}`adding-your-own-potential`). popcornn does not take these derivatives by finite differences of a calculator's forces. Their error depends on the step and on the precision of the forces: on a 13-atom molecule with UMA, MACE-OFF23 and NewtonNet in single precision, a central difference at a step of 1e-3 Å was 100 to 1000 times less accurate than autograd (relative errors of 1e-4 to 7e-3, the larger ones with the molecule 20 Å from the origin, where single-precision positions are coarser), and about 1e-4 to 5e-4 at 1e-2 Å, where a smaller step is better in double precision; no one step suits every precision, system size and stiffness. They would also cost about three calculator calls per point of the path integral, one after the other.

When a stage is built, popcornn calls the calculator on the reactant through ASE, and checks that its own run of the model gives the same energy and forces, and roughly (to 10%) the same derivative of the forces along one direction as a finite difference of the calculator's forces, which serves only this check. If they differ, or if the calculator's package has changed in a way popcornn does not know, the stage raises an error rather than run on a model popcornn may not reproduce. A subclass of these calculators that overrides how the energy or forces are computed (for example to add a restraint) raises `TypeError`, since running its model natively would bypass the override.

With fairchem-core 2.26 on a GPU, the default settings of `pretrained_mlip.get_predict_unit` run UMA 1.2.1 (`uma-s-1p2p1`) with fairchem's nitro kernels, whose forces popcornn cannot differentiate (such a calculator raises an error that says so), and other UMA models with TF32 matrix products, which lower their precision. Build the predictor with `inference_settings="batch"`, which turns both off (this was checked against the fairchem source and on a CPU, not on a GPU). Earlier versions, such as 2.20, have no `"batch"` preset and no nitro kernels, and their default settings work.

With a calculator, `potential_params` takes no other key. popcornn hands the calculator copies of your first image with only the positions changed: its `atoms.info` (such as `charge` and `spin`) and per-atom arrays (such as initial magnetic moments) as you set them, with no defaults filled in by popcornn, so that the calculator sees what it sees on your own structures. Constraints are left out, so the forces are the raw ones.

**What popcornn does not do to your calculator.** It does not copy it, retrain it, or change its settings: the model's weights never join the path's parameters, and the calculator's model runs in its own precision and on its own device, with the positions converted to them and the results converted back. The calculator's `results` afterwards are those of the last structure it evaluated.

**The TS comes back with the calculator.** {meth}`~popcornn.Popcornn.get_ts` attaches the calculator of the last stage to the TS and computes the energy and forces there, so `ts.get_potential_energy()`, `ts.get_forces()`, `ase.io.write` and a saddle-point optimizer all use it directly. An ASE calculator holds the results of its last call only: ASE recomputes them when you ask the TS again after using the calculator on another structure, but `ase.io.write` reads them as they are, so write the TS before you use the calculator elsewhere, or call `ts.get_potential_energy()` again first. A last stage given by `name` returns the TS with its energy and forces frozen in a `SinglePointCalculator`, as before.

(built-in-analytic-potentials)=
## Built-in analytic and pair potentials

These need no extra package. The first five are analytic surfaces: they
take bare coordinates as {ref}`images <accepted-inputs>` and are unitless,
and they are useful for checking a setup in seconds on a CPU. The last four
are pair potentials for atoms: they need `ase.Atoms` images and use Å and
eV, except `repel`, whose energy is unitless.

| `name` | What it is |
| --- | --- |
| `muller_brown` | The two-dimensional Müller–Brown surface ({class}`~popcornn.potentials.muller_brown.MullerBrown`): three minima connected by two saddle points, with a curved minimum-energy path. The classic benchmark for reaction-path methods (Müller and Brown, 1979, [doi:10.1007/BF00547608](https://doi.org/10.1007/BF00547608)). |
| `wolfe_schlegel` | A two-dimensional quartic surface of the Wolfe–Quapp type ({class}`~popcornn.potentials.wolfe_schlegel.WolfeSchlegel`), $E = 10\,(x^4 + y^4 - 2x^2 - 4y^2 + xy + 0.2x + 0.1y)$, with three minima and three saddle points, so a path can cross different saddles. The term $0.2x$ differs from the published surface, whose coefficient the developers give as 0.3 (Quapp, 2005, [doi:10.1063/1.1885467](https://doi.org/10.1063/1.1885467); not rechecked against the paper); with 0.3 the stationary points move by about 0.03. |
| `schwefel` | The Schwefel function ({class}`~popcornn.potentials.schwefel.Schwefel`), a rugged surface with many local minima, in any number of dimensions. It also returns its energy split into one term per coordinate. Its usual form adds the constant $418.9829\,D$ once (Schwefel 26 in A. Gavana's [global optimization benchmarks](http://infinity77.net/global_optimization/test_functions_nd_S.html)); popcornn adds it in every one of the $D$ terms, which shifts every energy by the same constant and changes no force or barrier. |
| `sphere` | A quadratic bowl ({class}`~popcornn.potentials.sphere.Sphere`), $E = \sum_i x_i^2$, in any number of dimensions. It has no saddle point; it checks the machinery, not a reaction. |
| `constant` | A flat surface ({class}`~popcornn.potentials.constant.Constant`): the energy `scale` (default 1.0) and zero force everywhere, in any number of dimensions. Every path has the same energy on it; it checks the machinery, not a reaction. |
| `lennard_jones` | The 12-6 Lennard-Jones pair potential ({class}`~popcornn.potentials.lennard_jones.LennardJones`), with the same $\varepsilon$ and $\sigma$ for every pair. In a periodic cell each pair is counted once, which is exact only with a small enough `cutoff` (see {ref}`potentials-and-the-cell`). Used for tests on Lennard-Jones clusters (`examples/configs/lj13.yaml`). |
| `morse` | A test surface for checking the machinery, not a model of any chemistry ({class}`~popcornn.potentials.morse.MorsePotential`): a Morse potential between every pair of atoms, bonded or not, with a well depth of 1 eV at the sum of their covalent radii, so all atoms attract each other toward bonding distance. Uses plain distances between the positions wrapped into the cell, so with periodic images the energy jumps when an atom crosses a cell face. |
| `harmonic` | A test surface, like `morse` ({class}`~popcornn.potentials.harmonic.HarmonicPotential`): a harmonic spring between every pair of atoms, bonded or not, with its minimum at the sum of their covalent radii, smoothly switched off beyond `r_max`. Uses plain distances, as `morse` does. |
| `repel` | A soft repulsion between every pair of atoms ({class}`~popcornn.potentials.repel.RepelPotential`), the coordinates of geodesic interpolation (Zhu et al., 2019, [doi:10.1063/1.5090303](https://doi.org/10.1063/1.5090303)); periodic cells are handled as for `lennard_jones`. Use it with the `geodesic` integrand in a first stage, to remove atom clashes; see {ref}`why-a-separate-repel-pre-step`. |

The analytic surfaces take no keys besides `name`, except `scale` for
`constant`. For the pair potentials, distances are in Å and energies in eV
(unitless for `repel`), and $r_0$ is the sum of the two atoms' covalent
radii from `ase.data.covalent_radii`; each class's page gives its formula
and keys. The pair potentials and `schwefel` also return their energy and
force split into terms (one per atom pair, or per coordinate), which the
`geodesic` integrand needs.

**`repel` and the paper.** `repel`'s `alpha` and `beta` default to the
values of Hegazy et al., 2026,
[arXiv:2611.22272](https://arxiv.org/abs/2611.22272), Eq. 6, which the
paper attributes to Zhu et al., 2019. The paper also counts only pairs
within 3 Å (Sec. 4.1.3, the sentence after Eq. 6), whereas popcornn's
default `cutoff` (none) counts every pair. Set `cutoff: 3.0` to count the
same pairs as the paper; popcornn then also shifts each pair's term so that
it is zero at the cutoff, which Eq. 6 does not state.

(machine-learned-interatomic-potentials)=
## Machine-learned interatomic potentials

Each MLIP wrapper calls an external package. Popcornn installs only
`fairchem-core` (for UMA); install the package of any other MLIP into the
same environment yourself. A wrapper's module is imported only when its
potential is requested, so a missing package raises `ImportError` only for
the potential that needs it. All of them need `ase.Atoms` images.

| `name` | Model | Install | Systems |
| --- | --- | --- | --- |
| `uma` | [UMA](https://arxiv.org/abs/2506.23971) (Meta), through fairchem | Installed with popcornn (`fairchem-core` ≥ 2.4.0). The weights download from Hugging Face, which needs an account with access to the UMA models and a login token; see [Rowan's setup guide](https://rowansci.com/blog/how-to-run-open-molecules-2025). | Molecules and periodic systems; mixed `pbc`, as for a slab, needs `fairchem-core` ≥ 2.21.0. |
| `mace` | [MACE](https://github.com/ACEsuit/mace) | `pip install mace-torch`, plus `torch-cluster` (see the note below). | Molecules only. |
| `orb` | [Orb](https://github.com/orbital-materials/orb-models) | `pip install orb-models`, plus `torch-cluster`. | Molecules only. |
| `newtonnet` | [NewtonNet](https://github.com/THGLab/NewtonNet) | Install per the upstream README. | Molecules only. |
| `leftnet` (or `left`) | [LEFTNet](https://github.com/yuanqidu/LEFTNet) | The LEFTNet code must be importable, so that the saved model can be loaded. | Molecules of H, C, N and O only. |
| `ani` | [TorchANI](https://github.com/aiqm/torchani) | `pip install torchani`. | Molecules only. |
| `escaip` | [EScAIP](https://arxiv.org/abs/2410.24169) | **Does not work** with the fairchem-core that popcornn installs; see {ref}`escaip`. | — |

"Molecules only" means that the wrapper builds the list of neighboring
atoms without periodic copies, so atoms near a cell face do not see the
atoms across it. Only `uma` builds periodic neighbors. The `mace` and `orb`
wrappers pass the cell to the model, but build their neighbor lists without
periodic copies; `newtonnet` passes a zero cell, and `ani` and `leftnet`
pass none. Use these wrappers with `pbc` False on every image: with
periodic images, every configuration is wrapped into the cell before the
potential is called, so a molecule that straddles a cell face is cut in
two, and its energy jumps when an atom crosses the face. For a periodic
system, use `uma`. See {ref}`potentials-and-the-cell`.

The `mace` and `orb` wrappers build their neighbor lists with
`torch_geometric`'s `radius_graph`, which needs the `torch-cluster`
package. It is not installed with popcornn, and without it these potentials
fail on their first evaluation. Install the `torch-cluster` wheel that
matches your PyTorch and CUDA versions, as described on the
[PyTorch Geometric installation page](https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html).

UMA returns energies in eV and forces in eV/Å; `ani` converts TorchANI's
Hartree to eV. The `mace`, `orb`, `newtonnet` and `leftnet` wrappers return
the energy and forces in the units of the model's training data, which you
need to know to choose a {ref}`convergence threshold <convergence>`.

A [CHGNet](https://github.com/CederGroupHub/chgnet) wrapper exists in the
source (`popcornn/potentials/chgnet.py`) but is unfinished and not
registered: `name: chgnet` raises `ValueError`.

:::{warning}
`mace`, `orb`, `leftnet` and `ani` load their model with
`torch.load(..., weights_only=False)`, which runs code stored in the file.
Load only model files you trust.
:::

(uma)=
### `uma`

Keys: `model_name`, a UMA checkpoint name such as `uma-s-1p1`, and
`task_name`, the chemical domain whose output the model uses: `omol`
(molecules), `omat` (inorganic materials), `oc20` (catalysis on surfaces),
`odac` (metal-organic frameworks) or `omc` (molecular crystals). Both are
required; see {class}`~popcornn.potentials.uma.UMAPotential`. In Python, your own `FAIRChemCalculator` as `{"calculator": calc}` replaces both, with its own task, precision, device and inference settings (see {ref}`your-own-ase-calculator`).

The wrapper also passes the total charge, the spin and the tags from the
images to the model. Only `omol` uses the charge and the spin; a charge or
spin the images do not set gets fairchem's default, for `omol` charge 0
and spin multiplicity 1 with a warning, so set both for an ion or an
open-shell molecule. The model does not use the tags (see
{ref}`tags-charge-and-spin`). The model runs in the run's
{confval}`initialization_params.dtype`.

For a slab or a bulk crystal, choose the task that matches the system
(`oc20` for adsorbates on surfaces, `omat` for inorganic materials); no
charge or spin is needed. Mixed `pbc` such as `[True, True, False]`, which
`ase.build.fcc111` sets, needs fairchem-core 2.21.0 or later; with an older
version, popcornn raises `ValueError` when it builds the potential, and
`pbc` must be True along all three cell vectors on every image (see
{ref}`potentials-and-the-cell`).

```yaml
    potential_params:
      name: uma
      model_name: uma-s-1p1
      task_name: oc20
```

(mace)=
### `mace`

Key: `model_path`, a MACE model saved whole with `torch.save` (not a state
dictionary); see {class}`~popcornn.potentials.mace.MacePotential`.

In Python, passing your `MACECalculator` (for example from `mace_off()` or `mace_mp()`) as `{"calculator": calc}` avoids the limits below: popcornn then builds each configuration's input as the calculator does, with periodic copies, no neighbor cap, and the calculator's precision, head and units (see {ref}`your-own-ase-calculator`). The rest of this section is about `name: mace`.

The `.model` files that MACE distributes are of this kind: MACE's own ASE
calculator loads them with `torch.load` in the same way. They include the
MACE-OFF foundation models for organic molecules and the MACE-MP models for
materials (which this wrapper can run only on molecules and clusters, since
it builds no periodic neighbors; use `uma` for slabs and bulk),
downloadable from the [mace-off](https://github.com/ACEsuit/mace-off) and
[mace-foundations](https://github.com/ACEsuit/mace-foundations) GitHub
releases; `mace.calculators.mace_off()` and `mace_mp()` also download them
into `~/.cache/mace`. (This was checked against the MACE source and README,
not by running MACE, which is not installed in popcornn's test
environment.)

The model is converted to the run's {confval}`initialization_params.dtype`;
if your model was trained or is usually run in `float64`, set
`dtype: float64`. The wrapper passes no total charge or spin to the model,
so use a model trained for the charge and spin state of your system;
MACE-OFF, for example, covers neutral organic molecules. Forces are the
negative gradient of the energy, computed by {term}`autograd`.

:::{warning} At most 32 neighbors per atom
The neighbor list joins atoms closer than the model's cutoff, `r_max`, but
the wrapper calls `torch_geometric`'s `radius_graph` without
`max_num_neighbors`, whose default is 32. An atom with more than 32 other
atoms within `r_max` therefore loses some of its neighbors, and the energy
and forces are then not the model's. Which neighbors are dropped is up to
`radius_graph`, whose documentation warns that its CPU version "is biased
towards certain quadrants". Small molecules are safe: no atom of the
13-atom `gg3.xyz`, or of C₆₀, has more than 32 others within 5 Å. Larger or
more compact molecules can exceed the cap (see
{ref}`checking-the-neighbor-caps`).
:::

(orb)=
### `orb`

Keys: `model_path`, an Orb model saved whole with `torch.save`, and
`use_autograd`; see {class}`~popcornn.potentials.orb.OrbPotential`. Leave
`use_autograd` false: with true, the wrapper returns no forces, and every
force-based loss fails with `ValueError`.

:::{warning} At most 20 neighbors per atom
The wrapper joins each atom to at most 20 other atoms within 10 Å
(`radius_graph` with `max_num_neighbors=20`). An atom with more than 20
others within 10 Å loses some of its neighbors, and the energy and forces
are then not the model's. Any molecule of more than 21 atoms whose atoms
all lie within 10 Å of one another exceeds the cap; in C₆₀, for example,
every atom has 59 others within 10 Å. Check your molecule as described in
{ref}`checking-the-neighbor-caps`.
:::

The wrapper calls the model's `predict` method and reads its `graph_pred`
(energies) and `node_pred` (forces) outputs. The current orb-models README
shows `predict` returning `energy` and `forces` instead, so recent Orb
models may fail in this wrapper; the developers have not tested it with
them.

With `use_autograd: false`, the forces are the model's direct prediction,
not the negative gradient of its energy, so they need not be exactly
consistent with the energy. The force-based losses, such as `pvre`, and the
TS search, which finds energy peaks from the slope
$\mathrm{d}E/\mathrm{d}t = -\mathbf{F} \cdot \mathbf{v}$ computed from these
forces, use them as if they were; the peak they locate can therefore differ
slightly from the maximum of the predicted energy along the path. The
force-based losses also differentiate these forces with respect to the
positions (see {ref}`adding-your-own-potential`); the developers have not
checked that Orb's predicted forces support this.

**Getting a model file.** Orb's pretrained models are built by functions of
`orb_models.forcefield.pretrained`, for example
`pretrained.orb_v3_conservative_inf_omat(...)`, which return the model and
an ASE adapter (per the orb-models README). Popcornn needs the model saved
whole with `torch.save(model, path)`; it loads that file with `torch.load`
and calls its `predict` method as described above. This route has not been
tested by the developers.

(checking-the-neighbor-caps)=
### Checking the neighbor caps

This prints, for each image, the largest number of other atoms within a
distance `r` of any one atom. Compare it with 32 for `mace`, with `r` set
to the model's `r_max` (the attribute `r_max` of the loaded model), and
with 20 for `orb`, with `r = 10.0`:

```python
from ase.io import read

r = 10.0
for atoms in read("my_reaction.xyz", index=":"):
    d = atoms.get_all_distances()
    print((d < r).sum(axis=1).max() - 1)  # most atoms within r of one atom
```

The structures along the path can be more compact than the images, so
leave a margin.

### `newtonnet`

Key: `model_path`, a NewtonNet checkpoint as accepted by NewtonNet's
`MLAseCalculator`, so no conversion is needed; see
{class}`~popcornn.potentials.newtonnet.NewtonNetPotential`.

### `leftnet`

Keys: `model_path`, a LEFTNet model saved whole with `torch.save`, with
`forward` and `forward_autograd` methods that return
`(energies, forces)`, and `use_autograd`, which picks `forward_autograd`
(true) or `forward` (false); see
{class}`~popcornn.potentials.leftnet.LeftNetPotential`. There is no
published file of this form: build the model with the LEFTNet code, load
your trained weights, and save the whole model with
`torch.save(model, path)`.

The wrapper encodes each atom's element as one of H, C, N or O; an atom of
any other element gets an all-zero encoding, so the energies are
meaningless for such molecules.

### `ani`

Key: `model_path`, a TorchANI model saved whole with `torch.save`, which
accepts `(atomic_numbers, positions)`; see
{class}`~popcornn.potentials.ani.AniPotential`.

TorchANI's pretrained models, such as `torchani.models.ANI2x()`, take
atomic numbers by default (`periodic_table_index=True` in their signature)
and return energies in Hartree (TorchANI's API reference). Saving one with
`torch.save(model, path)` should give a file this wrapper accepts; the
developers have not tested this. ANI-2x covers H, C, N, O, F, S and Cl
only.

(escaip)=
### `escaip`

The wrapper ({class}`~popcornn.potentials.escaip.EScAIPPotential`) takes
`config_yml`, `checkpoint_path` and `cpu`, and builds the model through
fairchem's `OCPCalculator`. It imports that class from
`fairchem.core.common.relaxation.ase_utils`, a module that the
fairchem-core 2.x releases popcornn installs do not have, so `name: escaip`
currently fails with `ModuleNotFoundError`.

## Your own potential

{ref}`adding-your-own-potential` shows how to write a potential class and
select it by name.
