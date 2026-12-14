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
{confval}`potential_params.name` plus that potential's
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

In Python, {func}`~popcornn.potential.get_potential` builds a potential by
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
reaction_path.optimize_path(
    {"potential_params": {"name": "repel"}, ...},  # geodesic interpolation
    {"potential_params": {"calculator": calc}, ...},  # the TS-finding stage
)
ts = reaction_path.ts_to_atoms(reaction_path.path.ts)  # ts.calc is calc
```

A calculator is a Python object, so it cannot be given in a YAML file; there, use the potential's `name` and keys as before. The two ways can be mixed: a stage by name, such as `repel`, followed by a stage on a calculator.

**Which calculators.** popcornn's losses need the derivative of the forces with respect to the positions, which an ASE calculator does not return. So popcornn takes only the calculators of PyTorch models it can run and differentiate itself: fairchem's `FAIRChemCalculator` (UMA), MACE's `MACECalculator` (including `mace_mp()` and `mace_off()`, but not `mace_mp(dispersion=True)`, which returns a `SumCalculator`) and NewtonNet's `MLAseCalculator`. It calls the calculator's own model on whole batches of configurations and differentiates it exactly by {term}`autograd`, as fast as the potential by `name`. Each configuration is converted as the calculator converts it, so the results are the calculator's: for MACE this includes periodic copies, unlike `name: mace`. Any other calculator raises `TypeError` before any stage runs; for another potential, use it by `name`, or write your own ({ref}`adding-your-own-potential`). popcornn does not take these derivatives by finite differences of a calculator's forces. Their error depends on the step and on the precision of the forces: on a 13-atom molecule with UMA, MACE-OFF23 and NewtonNet in single precision, a central difference at a step of 1e-3 Å was 100 to 1000 times less accurate than autograd (relative errors of 1e-4 to 7e-3, the larger ones with the molecule 20 Å from the origin, where single-precision positions are coarser), and about 1e-4 to 5e-4 at 1e-2 Å, where a smaller step is better in double precision; no one step suits every precision, system size and stiffness. They would also cost about three calculator calls per point of the path integral, one after the other.

When a stage is built, popcornn calls the calculator on the reactant through ASE, and checks that its own run of the model gives the same energy and forces, and roughly (to 10%) the same derivative of the forces along one direction as a finite difference of the calculator's forces, which serves only this check. If they differ, or if the calculator's package has changed in a way popcornn does not know, the stage raises an error rather than run on a model popcornn may not reproduce. A subclass of these calculators that overrides how the energy or forces are computed (for example to add a restraint) raises `TypeError`, since running its model natively would bypass the override.

With fairchem-core 2.26 on a GPU, the default settings of `pretrained_mlip.get_predict_unit` run UMA 1.2.1 (`uma-s-1p2p1`) with fairchem's nitro kernels, whose forces popcornn cannot differentiate (such a calculator raises an error that says so), and other UMA models with TF32 matrix products, which lower their precision. Build the predictor with `inference_settings="batch"`, which turns both off (this was checked against the fairchem source and on a CPU, not on a GPU). Earlier versions, such as 2.20, have no `"batch"` preset and no nitro kernels, and their default settings work.

With a calculator, `potential_params` takes no other key. popcornn hands the calculator copies of your first image with only the positions changed: its `atoms.info` (such as `charge` and `spin`) and per-atom arrays (such as initial magnetic moments) as you set them, with no defaults filled in by popcornn, so that the calculator sees what it sees on your own structures. Constraints are left out, so the forces are the raw ones.

**What popcornn does not do to your calculator.** It does not copy it, retrain it, or change its settings: the model's weights never join the path's parameters, and the calculator's model runs in its own precision and on its own device, with the positions converted to them and the results converted back. The calculator's `results` afterwards are those of the last structure it evaluated.

**The TS comes back with the calculator.** {meth}`~popcornn.Popcornn.ts_to_atoms` attaches the calculator of the last stage to the TS and computes the energy and forces there, so `ts.get_potential_energy()`, `ts.get_forces()`, `ase.io.write` and a saddle-point optimizer all use it directly. An ASE calculator holds the results of its last call only: ASE recomputes them when you ask the TS again after using the calculator on another structure, but `ase.io.write` reads them as they are, so write the TS before you use the calculator elsewhere, or call `ts.get_potential_energy()` again first. A last stage given by `name` returns the TS with its energy and forces frozen in a `SinglePointCalculator`, as before.

(built-in-analytic-potentials)=
## Built-in analytic and pair potentials

These need no extra package. The first five are analytic surfaces: they
take bare coordinates as {ref}`images <accepted-inputs>` and are unitless,
and they are useful for checking a setup in seconds on a CPU. The last four
are pair potentials for atoms: they need `ase.Atoms` images and use Å and
eV, except `repel`, whose energy is unitless.

| `name` | What it is |
| --- | --- |
| `muller_brown` | The two-dimensional Müller–Brown surface ({class}`~popcornn.potential.muller_brown.MullerBrown`): three minima connected by two saddle points, with a curved minimum-energy path. The classic benchmark for reaction-path methods (Müller and Brown, 1979, [doi:10.1007/BF00547608](https://doi.org/10.1007/BF00547608)). |
| `wolfe_schlegel` | The two-dimensional Wolfe–Quapp surface ({class}`~popcornn.potential.wolfe_schlegel.WolfeSchlegel`), $E = 10\,(x^4 + y^4 - 2x^2 - 4y^2 + xy + 0.3x + 0.1y)$, ten times Eq. 11 of Quapp, 2005, [doi:10.1063/1.1885467](https://doi.org/10.1063/1.1885467). It has three minima and three saddle points, so a path can cross different saddles. Earlier popcornn releases used $0.2x$ in place of $0.3x$, which moves the stationary points by up to 0.035. |
| `schwefel` | The Schwefel function ({class}`~popcornn.potential.schwefel.Schwefel`), a rugged surface with many local minima, in any number of dimensions. It also returns its energy split into one term per coordinate. It is the standard form, $E = 418.9829\,D - \sum_i x_i \sin\sqrt{|x_i|}$ (Schwefel 26 in A. Gavana's [global optimization benchmarks](http://infinity77.net/global_optimization/test_functions_nd_S.html)), whose global minimum, at $x_i \approx 420.9687$, has an energy near 0. |
| `sphere` | A quadratic bowl ({class}`~popcornn.potential.sphere.Sphere`), $E = \sum_i x_i^2$, in any number of dimensions. It has no saddle point; it checks the machinery, not a reaction. |
| `constant` | A flat surface ({class}`~popcornn.potential.constant.Constant`): the energy `scale` (default 1.0) and zero force everywhere, in any number of dimensions. Every path has the same energy on it; it checks the machinery, not a reaction. |
| `lennard_jones` | The 12-6 Lennard-Jones pair potential ({class}`~popcornn.potential.lennard_jones.LennardJones`), with the same $\varepsilon$ and $\sigma$ for every pair. In a periodic cell it sums over every periodic copy within `cutoff`, which it then needs (see {ref}`potentials-and-the-cell`). Used for tests on Lennard-Jones clusters (`examples/configs/lj13.yaml`). |
| `morse` | A test surface for checking the machinery, not a model of any chemistry ({class}`~popcornn.potential.morse.Morse`): a Morse potential between every pair of atoms, bonded or not, with a well depth of 1 eV at the sum of their covalent radii, so all atoms attract each other toward bonding distance. Uses plain distances between the positions wrapped into the cell, so with periodic images the energy jumps when an atom crosses a cell face. |
| `harmonic` | A test surface, like `morse` ({class}`~popcornn.potential.harmonic.Harmonic`): a harmonic spring between every pair of atoms, bonded or not, with its minimum at the sum of their covalent radii, smoothly switched off beyond `r_max`. Uses plain distances, as `morse` does. |
| `repel` | A soft repulsion between every pair of atoms ({class}`~popcornn.potential.repel.Repel`), the coordinates of geodesic interpolation (Zhu et al., 2019, [doi:10.1063/1.5090303](https://doi.org/10.1063/1.5090303)); periodic cells are handled as for `lennard_jones`, with a default `cutoff` there. Use it with the `geodesic` path loss in a first stage, to remove atom clashes; see {ref}`why-a-separate-repel-pre-step`. |

The analytic surfaces take no keys besides `name`, except `scale` for
`constant`. For the pair potentials, distances are in Å and energies in eV
(unitless for `repel`), and $r_0$ is the sum of the two atoms' covalent
radii from `ase.data.covalent_radii`; each class's page gives its formula
and keys. The pair potentials and `schwefel` also return their energy and
force split into terms (one per atom pair, or per coordinate), which the
`geodesic` path loss needs.

**`repel` and the paper.** `repel`'s `alpha` and `beta` default to the
values of Hegazy et al., 2026,
[arXiv:2611.22272](https://arxiv.org/abs/2611.22272), Eq. 6, which the
paper attributes to Zhu et al., 2019. The paper also counts only pairs
within 3 Å (Sec. 4.1.3, the sentence after Eq. 6), whereas popcornn's
default `cutoff` (none) counts every pair. Set `cutoff: 3.0` to count the
same pairs as the paper; popcornn then also shifts each pair's term so that
it is zero at the cutoff, which Eq. 6 does not state. For periodic images
the default is not "none", since a sum over every periodic copy has no
finite value: it is $(1 + \ln(100)/\alpha)$ times the largest sum of
covalent radii in the system (5.6 Å for H, C, N and O; see
{ref}`potentials-and-the-cell`).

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
| `mace` | [MACE](https://github.com/ACEsuit/mace) | `pip install mace-torch`, plus `pyg-lib` (see the note below). | Molecules only; periodic systems with your `MACECalculator` (Python). |
| `orb` | [Orb](https://github.com/orbital-materials/orb-models) | `pip install "orb-models>=0.6"` (tested with 0.6.2 and 0.7.0). The weights download from Orbital Materials at first use. | Molecules and periodic systems, with `pbc` all True or all False. |
| `newtonnet` | [NewtonNet](https://github.com/THGLab/NewtonNet) | Install per the upstream README. | Molecules only; periodic systems with your `MLAseCalculator` (Python). |
| `leftnet` | [LEFTNet](https://github.com/yuanqidu/LEFTNet) | The LEFTNet code must be importable, so that the saved model can be loaded. | Molecules of H, C, N and O only. |
| `ani` | [TorchANI](https://github.com/aiqm/torchani) | `pip install torchani`. | Molecules only. |

"Molecules only" means that the wrapper builds the list of neighboring
atoms without periodic copies, so atoms near a cell face would not see the
atoms across it: `mace` builds its neighbor list without periodic copies,
`newtonnet` passes a zero cell, and `ani` and `leftnet` pass no cell. These
wrappers therefore raise `ValueError` when the images are periodic along
any cell vector; set `pbc` False on every image for a molecule or cluster.
With periodic images, every configuration is wrapped into the cell before
the potential is called, so a molecule that straddles a cell face would be
cut in two, and its energy would jump when an atom crosses the face. For a
periodic system, use `uma` or `orb`, or in Python pass your `MACECalculator` or
NewtonNet `MLAseCalculator` as `{"calculator": calc}`, which build
periodic neighbors (see {ref}`your-own-ase-calculator`). See
{ref}`potentials-and-the-cell`.

The `mace` wrapper builds its neighbor list with
`torch_geometric`'s `radius_graph`, which needs a compiled package that is
not installed with popcornn: `pyg-lib` (0.6.0 or later) for
`torch_geometric` 2.8 or later, which no longer uses `torch-cluster`, and
`torch-cluster` for `torch_geometric` 2.7 or earlier. Without it, `mace`
fails on its first evaluation with `ImportError:
'radius_graph' requires 'pyg-lib>=0.6.0'` (or, before 2.8, an error about
`torch_cluster`). Install the wheel that matches your PyTorch and CUDA
versions, as described on the
[PyTorch Geometric installation page](https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html),
for example
`pip install pyg-lib -f https://data.pyg.org/whl/torch-${TORCH}+${CUDA}.html`
with `${TORCH}` your PyTorch version (such as `2.10.0`) and `${CUDA}` its
CUDA tag (such as `cu128`, or `cpu`).

UMA and Orb return energies in eV and forces in eV/Å; `ani` converts
TorchANI's Hartree to eV. The `mace`, `newtonnet` and `leftnet` wrappers return
the energy and forces in the units of the model's training data, which you
need to know to choose a {ref}`convergence threshold <convergence>`.

:::{warning}
`mace`, `leftnet` and `ani` load their model with
`torch.load(..., weights_only=False)`, which runs code stored in the file.
Load only model files you trust.
:::

(uma)=
### `uma`

Keys: `model_name`, a UMA checkpoint name such as `uma-s-1p1`, and
`task_name`, the chemical domain whose output the model uses: `omol`
(molecules), `omat` (inorganic materials), `oc20` (catalysis on surfaces),
`odac` (metal-organic frameworks) or `omc` (molecular crystals). Both are
required; see {class}`~popcornn.potential.uma.UMA`. In Python, your own `FAIRChemCalculator` as `{"calculator": calc}` replaces both, with its own task, precision, device and inference settings (see {ref}`your-own-ase-calculator`).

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

(uma-weights-cache)=
fairchem downloads the weights of a model at first use into
`~/.cache/fairchem`, and takes a file lock there while it does. On a compute
node of NERSC Perlmutter, whose home filesystem refuses file locks, the run
stops with `OSError: [Errno 524] Unknown error 524`, raised from `fcntl.flock`
inside `huggingface_hub` (observed with fairchem-core 2.26.0 and
`gg3.yaml`). Set the environment variable `FAIRCHEM_CACHE_DIR` (read by
fairchem-core 2.26 in `fairchem/core/_config.py`) to a folder on a filesystem
that allows file locks, such as `$PSCRATCH/fairchem_cache` on Perlmutter,
before the run:

```bash
export FAIRCHEM_CACHE_DIR=$PSCRATCH/fairchem_cache
python run.py --config configs/gg3.yaml
```

The weights are downloaded into that folder at the first run (17 s for
`uma-s-1p1` on a Perlmutter GPU node) and read from it afterwards.
Setting `HF_HUB_OFFLINE=1` skips the download and its lock only when the
cache already holds the revision of the weights that your version of
fairchem asks for; when it does not, the run stops with
`LocalEntryNotFoundError` instead.

(mace)=
### `mace`

Key: `model_path`, a MACE model saved whole with `torch.save` (not a state
dictionary); see {class}`~popcornn.potential.mace.MACE`.

In Python, passing your `MACECalculator` (for example from `mace_off()` or `mace_mp()`) as `{"calculator": calc}` avoids the limits below: popcornn then builds each configuration's input as the calculator does, with periodic copies and the calculator's precision, head and units (see {ref}`your-own-ase-calculator`). The rest of this section is about `name: mace`.

The `.model` files that MACE distributes are of this kind: MACE's own ASE
calculator loads them with `torch.load` in the same way. They include the
MACE-OFF foundation models for organic molecules and the MACE-MP models for
materials (which `name: mace` can run only on molecules and clusters, since
it builds no periodic neighbors and raises `ValueError` for periodic
images; for slabs and bulk, use `mace_mp()` as `{"calculator": calc}` in
Python, or `uma`),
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

The neighbor list joins every pair of atoms closer than the model's cutoff,
`r_max`, with no cap on the number of neighbors per atom, so the graph is
the one MACE's own calculator builds for a molecule. (Earlier versions of
the wrapper kept at most 32 neighbors per atom, `radius_graph`'s default;
on a 192-atom water cluster with MACE-OFF23 that changed the energy by
0.39 eV.)

(orb)=
### `orb`

Keys: `model_name`, the name of an Orb model in `orb-models`' table of
pretrained models (`orb_models.forcefield.pretrained.ORB_PRETRAINED_MODELS`),
such as `orb-v3-conservative-inf-omat` (materials),
`orb-v3-conservative-omol` (molecules) or `orb-v2`; `model_path`, your
own weights for that model's architecture, such as fine-tuned ones (a
checkpoint of the model's `state_dict`, local path or URL), by default the
published weights; and `use_autograd`; see
{class}`~popcornn.potential.orb.Orb`. `orb-models` 0.6 or later
is needed; the wrapper was tested with 0.6.2 and 0.7.0.

```yaml
    potential_params:
      name: orb
      model_name: orb-v3-conservative-omol
```

The model and its graph settings come from `orb-models`' own loader: the
cutoff radius (6 Å) and the neighbor limit (20 for the `-20-` models and
`orb-v2`, 120 for the others), which are the model's own. Each
configuration's graph is built by `orb-models`' featurization as its ASE
calculator, `ORBCalculator`, builds it: each atom is joined to its nearest
neighbors within the cutoff, up to the model's limit, with periodic copies
when the images are periodic. So the energies and forces are those of
`ORBCalculator`, for molecules and for periodic systems alike (they agree to
1e-13 eV in double precision on a molecule, an 81-atom water cluster in
which atoms have more than 20 neighbors, and a molecule crossing the face
of a periodic box). As in `orb-models`, `pbc` must be all True or all
False: mixed `pbc`, such as the `[True, True, False]` of `ase.build.fcc111`,
raises `ValueError`; for a slab with vacuum above it, set `atoms.pbc =
True`. The model runs in the run's
{confval}`initialization_params.dtype`. The models trained on OMol25
(`orb-v3-*-omol`, `orbmol-*`) take the total charge and the spin
multiplicity: set `atoms.info["charge"]` and `atoms.info["spin"]` on the
images, or the potential raises `ValueError`, as `ORBCalculator` does.

The forces of a conservative model (`orb-v3-conservative-*`, `orbmol-*`)
are the negative gradient of its energy, computed by {term}`autograd`, as
Orb computes them; `use_autograd` does not change them. A direct model
(`orb-v2`, `orb-v3-direct-*`) predicts the forces with a separate output
head. With `use_autograd: false` (the default) the wrapper returns these
direct forces, which are not the negative gradient of the predicted energy
and so need not be exactly consistent with it. The force-based losses,
such as `pvre`, and the TS search, which finds energy peaks from the slope
$\mathrm{d}E/\mathrm{d}t = -\mathbf{F} \cdot \mathbf{v}$ computed from these
forces, use them as if they were; the peak they locate can therefore
differ slightly from the maximum of the predicted energy along the path.
With `use_autograd: true`, a direct model's forces are the negative
gradient of its energy instead.

Earlier versions of this wrapper took a model saved whole with
`torch.save` as `model_path`, read outputs that `orb-models` 0.6 renamed,
returned no forces with `use_autograd: true`, and kept an arbitrary 20 of
the neighbors within 10 Å instead of the nearest ones. A model file saved
whole with an older `orb-models` cannot be loaded by the current one;
save its `state_dict` and pass the matching `model_name`.

(checking-the-neighbor-caps)=
### Checking the neighbor caps

`mace` has no neighbor cap. `orb` keeps each atom's nearest neighbors
within 6 Å up to the model's own limit (20 or 120), as Orb itself does.
To see whether the limit applies to your system, this prints, for each
image, the largest number of other atoms within a distance `r` of any one
atom; compare it with the model's limit, with `r = 6.0`:

```python
from ase.io import read

r = 6.0
for atoms in read("my_reaction.xyz", index=":"):
    d = atoms.get_all_distances()
    print((d < r).sum(axis=1).max() - 1)  # most atoms within r of one atom
```

The structures along the path can be more compact than the images, so
leave a margin.

### `newtonnet`

Key: `model_path`, a NewtonNet checkpoint as accepted by NewtonNet's
`MLAseCalculator`, so no conversion is needed; see
{class}`~popcornn.potential.newtonnet.NewtonNet`.

### `leftnet`

Keys: `model_path`, a LEFTNet model saved whole with `torch.save`, with
`forward` and `forward_autograd` methods that return
`(energies, forces)`, and `use_autograd`, which picks `forward_autograd`
(true) or `forward` (false); see
{class}`~popcornn.potential.leftnet.LeftNet`. There is no
published file of this form: build the model with the LEFTNet code, load
your trained weights, and save the whole model with
`torch.save(model, path)`.

The wrapper encodes each atom's element as LEFTNet's T1x training did, as
one of H, C, N and O (the elements of T1x), and raises `ValueError` for
images that contain any other element.

### `ani`

Key: `model_path`, a TorchANI model saved whole with `torch.save`, which
accepts `(atomic_numbers, positions)`; see
{class}`~popcornn.potential.ani.ANI`.

TorchANI's pretrained models, such as `torchani.models.ANI2x()`, take
atomic numbers by default (`periodic_table_index=True` in their signature)
and return energies in Hartree (TorchANI's API reference). Saving one with
`torch.save(model, path)` should give a file this wrapper accepts; the
developers have not tested this. ANI-2x covers H, C, N, O, F, S and Cl
only.

## Your own potential

{ref}`adding-your-own-potential` shows how to write a potential class and
select it by name.
