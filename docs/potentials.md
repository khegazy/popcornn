# Potentials

A *potential* in popcornn is the energy model: given a batch of
[configurations](glossary.md#configuration) it returns their energies and,
usually, the forces on the atoms. Popcornn ships analytic test surfaces,
simple pair potentials, and wrappers around external machine-learned
interatomic potentials ([MLIPs](glossary.md#mlip)).

Each [stage](glossary.md#stage) of a run picks its own potential with
`potential_params`: a `name` (case-insensitive) plus that potential's own
keys, listed [below](#per-potential-keys).

```yaml
optimization_params:
  - potential_params:
      name: uma
      model_name: uma-s-1p1
      task_name: omol
    ...
```

In Python, [`get_potential`][popcornn.potentials.get_potential] builds a
potential by the same name. An unknown name raises `ValueError`.

## Built-in analytic and pair potentials {#built-in-analytic-potentials}

These need no extra package. The first four are analytic surfaces (and
`constant` is meant to be one): they take bare coordinates as
[images](structures.md#accepted-inputs) and are unitless, and they are
useful for checking a setup in seconds on a CPU. The last four are pair
potentials for atoms: they need `ase.Atoms` images
and use Å and eV, except `repel`, whose energy is unitless.

| `name` | What it is |
| --- | --- |
| `muller_brown` | The two-dimensional Müller–Brown surface: three minima connected by two saddle points, with a curved minimum-energy path. The classic benchmark for reaction-path methods (Müller and Brown, 1979, [doi:10.1007/BF00547608](https://doi.org/10.1007/BF00547608)). |
| `wolfe_schlegel` | A two-dimensional quartic surface of the Wolfe–Quapp type, $E = 10\,(x^4 + y^4 - 2x^2 - 4y^2 + xy + 0.2x + 0.1y)$, with three minima and three saddle points, so a path can cross different saddles. The term $0.2x$ differs from the published surface, whose coefficient the developers give as 0.3 (Quapp, 2005, [doi:10.1063/1.1885467](https://doi.org/10.1063/1.1885467); not rechecked against the paper); with 0.3 the stationary points move by about 0.03. |
| `schwefel` | The Schwefel function, a rugged surface with many local minima, in any number of dimensions. It also returns its energy split into one term per coordinate. Its usual form adds the constant $418.9829\,D$ once (Schwefel 26 in A. Gavana's [global optimization benchmarks](http://infinity77.net/global_optimization/test_functions_nd_S.html)); popcornn adds it in every one of the $D$ terms, which shifts every energy by the same constant and changes no force or barrier. |
| `sphere` | A quadratic bowl, $E = \sum_i x_i^2$, in any number of dimensions. It has no saddle point; it checks the machinery, not a reaction. |
| `constant` | Meant to be a flat surface of energy `scale` (default 1.0) with zero force. **It does not work:** its `forward` raises `AttributeError` (see [the `constant` potential](#constant)). |
| `lennard_jones` | The 12-6 Lennard-Jones pair potential, with the same $\varepsilon$ and $\sigma$ for every pair. In a periodic cell each pair is counted once, which is exact only with a small enough `cutoff` (see [what the potentials do with the cell](structures.md#potentials-and-the-cell)). Used for tests on Lennard-Jones clusters (`examples/configs/lj13.yaml`). |
| `morse` | A test surface for checking the machinery, not a model of any chemistry: a Morse potential between every pair of atoms, bonded or not, with a well depth of 1 eV at the sum of their covalent radii, so all atoms attract each other toward bonding distance. Uses plain distances between the positions wrapped into the cell, so with periodic images the energy jumps when an atom crosses a cell face. |
| `harmonic` | A test surface, like `morse`: a harmonic spring between every pair of atoms, bonded or not, with its minimum at the sum of their covalent radii, smoothly switched off beyond `r_max`. Uses plain distances, as `morse` does. |
| `repel` | A soft repulsion between every pair of atoms, the coordinates of geodesic interpolation (Zhu et al., 2019, [doi:10.1063/1.5090303](https://doi.org/10.1063/1.5090303)); periodic cells are handled as for `lennard_jones`. Use it with the `geodesic` integrand in a first stage, to remove atom clashes; see [below](#why-a-separate-repel-pre-step). |

The pair potentials and `schwefel` also return their energy and force split
into terms (one per atom pair, or per coordinate), which the `geodesic`
integrand needs.

## Machine-learned interatomic potentials

Each MLIP wrapper calls an external package. Popcornn installs only
`fairchem-core` (for UMA); install the package of any other MLIP into the
same environment yourself. A wrapper's module is imported only when its
potential is requested, so a missing package raises `ImportError` only for
the potential that needs it. All of them need `ase.Atoms` images.

| `name` | Model | Install | Systems |
| --- | --- | --- | --- |
| `uma` | [UMA](https://arxiv.org/abs/2506.23971) (Meta), through fairchem | Installed with popcornn (`fairchem-core` ≥ 2.4.0). The weights download from Hugging Face, which needs an account with access to the UMA models and a login token; see [Rowan's setup guide](https://rowansci.com/blog/how-to-run-open-molecules-2025). | Molecules and periodic systems, with `pbc` all True or all False. |
| `mace` | [MACE](https://github.com/ACEsuit/mace) | `pip install mace-torch`, plus `torch-cluster` (see the note below). | Molecules only. |
| `orb` | [Orb](https://github.com/orbital-materials/orb-models) | `pip install orb-models`, plus `torch-cluster`. | Molecules only. |
| `newtonnet` | [NewtonNet](https://github.com/THGLab/NewtonNet) | Install per the upstream README. | Molecules only. |
| `leftnet` (or `left`) | [LEFTNet](https://github.com/yuanqidu/LEFTNet) | The LEFTNet code must be importable, so that the saved model can be loaded. | Molecules of H, C, N and O only. |
| `ani` | [TorchANI](https://github.com/aiqm/torchani) | `pip install torchani`. | Molecules only. |
| `escaip` | [EScAIP](https://arxiv.org/abs/2410.24169) | **Does not work** with the fairchem-core that popcornn installs; see [`escaip`](#escaip). | — |

"Molecules only" means that the wrapper builds the list of neighboring
atoms without periodic copies, so atoms near a cell face do not see the
atoms across it. Only `uma` builds periodic neighbors. The `mace` and
`orb` wrappers pass the cell to the model, but build their neighbor lists
without periodic copies; `newtonnet` passes a zero cell, and `ani` and
`leftnet` pass none. Use these wrappers with `pbc` False on every image:
with periodic images, every configuration is wrapped into the cell before
the potential is called, so a molecule that straddles a cell face is cut
in two, and its energy jumps when an atom crosses the face. For a periodic
system, use `uma`. See
[what the potentials do with the cell](structures.md#potentials-and-the-cell).

The `mace` and `orb` wrappers build their neighbor lists with
`torch_geometric`'s `radius_graph`, which needs the `torch-cluster`
package. It is not installed with popcornn, and without it these
potentials fail on their first evaluation. Install the `torch-cluster`
wheel that matches your PyTorch and CUDA versions, as described on the
[PyTorch Geometric installation page](https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html).

UMA returns energies in eV and forces in eV/Å; `ani` converts TorchANI's
Hartree to eV. The `mace`, `orb`, `newtonnet` and `leftnet` wrappers
return the energy and forces in the units of the model's training data,
which you need to know to choose a
[convergence threshold](convergence.md).

A [CHGNet](https://github.com/CederGroupHub/chgnet) wrapper exists in the
source (`popcornn/potentials/chgnet.py`) but is unfinished and not
registered: `name: chgnet` raises `ValueError`.

## Per-potential keys

`potential_params` always needs `name`. The other keys are passed to the
potential's constructor; the [code reference](reference/popcornn.md) lists
them with their docstrings.

### `uma`

| Key | Default | Description |
| --- | --- | --- |
| `model_name` | required | UMA checkpoint name, for example `uma-s-1p1`. |
| `task_name` | required | The chemical domain whose output the model uses: `omol` (molecules), `omat` (inorganic materials), `oc20` (catalysis on surfaces), `odac` (metal-organic frameworks) or `omc` (molecular crystals). |

The wrapper also passes the total charge, the spin and the tags from the
images to the model. Only `omol` uses the charge and the spin, and you
must set the spin multiplicity explicitly for it; the model does not use
the tags (see [tags, charge and spin](structures.md#tags-charge-and-spin)).
The model runs in the run's `dtype`.

For a slab or a bulk crystal, choose the task that matches the system
(`oc20` for adsorbates on surfaces, `omat` for inorganic materials) and
set `pbc` True along all three cell vectors on every image; no charge or
spin is needed. Mixed `pbc` such as `[True, True, False]`, which
`ase.build.fcc111` sets, fails at the first evaluation (see
[what the potentials do with the cell](structures.md#potentials-and-the-cell)).

```yaml
    potential_params:
      name: uma
      model_name: uma-s-1p1
      task_name: oc20
```

### `mace`

| Key | Default | Description |
| --- | --- | --- |
| `model_path` | required | A MACE model saved whole with `torch.save` (not a state dictionary). |

The `.model` files that MACE distributes are of this kind: MACE's own ASE
calculator loads them with `torch.load` in the same way. They include the
MACE-OFF foundation models for organic molecules and the MACE-MP models
for materials (which this wrapper can run only on molecules and clusters,
since it builds no periodic neighbors; use `uma` for slabs and bulk),
downloadable from the
[mace-off](https://github.com/ACEsuit/mace-off) and
[mace-foundations](https://github.com/ACEsuit/mace-foundations) GitHub
releases; `mace.calculators.mace_off()` and `mace_mp()` also download them
into `~/.cache/mace`. (This was checked against the MACE source and README,
not by running MACE, which is not installed in popcornn's test
environment.)

The model is converted to the run's `dtype`, `float32` by default; if your
model was trained or is usually run in `float64`, set `dtype: float64` in
`initialization_params`. The wrapper passes no total charge or spin to the
model, so use a model trained for the charge and spin state of your
system; MACE-OFF, for example, covers neutral organic molecules. Forces
are the negative gradient of the energy, computed by
[autograd](glossary.md#autograd).

!!! warning "At most 32 neighbors per atom"
    The neighbor list joins atoms closer than the model's cutoff, `r_max`,
    but the wrapper calls `torch_geometric`'s `radius_graph` without
    `max_num_neighbors`, whose default is 32. An atom with more than 32
    other atoms within `r_max` therefore loses some of its neighbors, and
    the energy and forces are then not the model's. Which neighbors are
    dropped is up to `radius_graph`, whose documentation warns that its CPU
    version "is biased towards certain quadrants". Small molecules are
    safe: no atom of the 13-atom `gg3.xyz`, or of C₆₀, has more than 32
    others within 5 Å. Larger or more compact molecules can exceed the cap
    (see [checking the neighbor caps](#checking-the-neighbor-caps)).

### `orb`

| Key | Default | Description |
| --- | --- | --- |
| `model_path` | required | An Orb model saved whole with `torch.save`. |
| `use_autograd` | `false` | Leave it `false`. With `true`, the wrapper returns no forces, and every force-based loss fails with `ValueError`. |

!!! warning "At most 20 neighbors per atom"
    The wrapper joins each atom to at most 20 other atoms within 10 Å
    (`radius_graph` with `max_num_neighbors=20`). An atom with more than 20
    others within 10 Å loses some of its neighbors, and the energy and
    forces are then not the model's. Any molecule of more than 21 atoms
    whose atoms all lie within 10 Å of one another exceeds the cap; in
    C₆₀, for example, every atom has 59 others within 10 Å. Check your
    molecule as described [below](#checking-the-neighbor-caps).

The wrapper calls the model's `predict` method and reads its
`graph_pred` (energies) and `node_pred` (forces) outputs. The current
orb-models README shows `predict` returning `energy` and `forces`
instead, so recent Orb models may fail in this wrapper; the developers
have not tested it with them.

#### Checking the neighbor caps {#checking-the-neighbor-caps}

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

With `use_autograd: false`, the forces are the model's direct prediction,
not the negative gradient of its energy, so they need not be exactly
consistent with the energy. The force-based losses, such as `pvre`, and
the TS search, which finds energy peaks from the slope
$dE/dt = -\mathbf{F} \cdot \mathbf{v}$ computed from these forces, use them as
if they were; the peak they locate can therefore differ slightly from the
maximum of the predicted energy along the path. The force-based losses
also differentiate these forces with respect to the positions (see
[Adding your own potential](#adding-your-own-potential)); the developers
have not checked that Orb's predicted forces support this.

**Getting a model file.** Orb's pretrained models are built by functions
of `orb_models.forcefield.pretrained`, for example
`pretrained.orb_v3_conservative_inf_omat(...)`, which return the model
and an ASE adapter (per the orb-models README). Popcornn needs the model
saved whole with `torch.save(model, path)`; it loads that file with
`torch.load` and calls its `predict` method as described above. This
route has not been tested by the developers.

### `newtonnet`

| Key | Default | Description |
| --- | --- | --- |
| `model_path` | required | A NewtonNet checkpoint, as accepted by NewtonNet's `MLAseCalculator`. |

### `leftnet`

| Key | Default | Description |
| --- | --- | --- |
| `model_path` | required | A LEFTNet model saved whole with `torch.save`. It must have `forward` and `forward_autograd` methods that return `(energies, forces)`. |
| `use_autograd` | `true` | Call the model's `forward_autograd` method (`true`) or its `forward` method (`false`). |

The wrapper encodes each atom's element as one of H, C, N or O; an atom
of any other element gets an all-zero encoding, so the energies are
meaningless for such molecules.

### `ani`

| Key | Default | Description |
| --- | --- | --- |
| `model_path` | required | A TorchANI model saved whole with `torch.save`, which accepts `(atomic_numbers, positions)`. |

TorchANI's pretrained models, such as `torchani.models.ANI2x()`, take
atomic numbers by default (`periodic_table_index=True` in their
signature) and return energies in Hartree (TorchANI's API reference).
Saving one with `torch.save(model, path)` should give a file this
wrapper accepts; the developers have not tested this. ANI-2x covers H, C,
N, O, F, S and Cl only.

For `leftnet` there is no published file of the required form: you must
build the model with the LEFTNet code, load your trained weights, and save
the whole model with `torch.save(model, path)`. `newtonnet` instead takes
a checkpoint that NewtonNet's own `MLAseCalculator` reads, so no
conversion is needed.

!!! warning "Loading saved models runs code"
    `mace`, `orb`, `leftnet` and `ani` load their model with
    `torch.load(..., weights_only=False)`, which runs code stored in the
    file. Load only model files you trust.

### `escaip`

The wrapper takes `config_yml`, `checkpoint_path` and `cpu`, and builds the
model through fairchem's `OCPCalculator`. It imports that class from
`fairchem.core.common.relaxation.ase_utils`, a module that the
fairchem-core 2.x releases popcornn installs do not have, so
`name: escaip` currently fails with `ModuleNotFoundError`.

### `constant`

`scale` (default 1.0) is meant to be the constant energy. The potential
currently cannot be used: its `forward` raises `AttributeError`.

### Analytic surfaces

`muller_brown`, `wolfe_schlegel`, `schwefel` and `sphere` take no keys
besides `name`.

### Pair potentials

All distances are in Å, and energies in eV except for `repel`, whose
energy is unitless. $r_0$ is the sum of the two atoms' covalent radii from
`ase.data.covalent_radii`.

| `name` | Key | Default | Description |
| --- | --- | --- | --- |
| `lennard_jones` | `epsilon` | 1.0 | Well depth $\varepsilon$, eV. |
| | `sigma` | 1.0 | Distance $\sigma$ at which the pair energy is zero, Å. |
| | `cutoff` | `null` | Pairs farther apart are ignored, and each pair energy is shifted to zero at the cutoff. `null` includes every pair. For a periodic cell, set it to at most half the cell's smallest face-to-face width (see [what the potentials do with the cell](structures.md#potentials-and-the-cell)). |
| `morse` | `alpha` | 2.0 | Range parameter $\alpha$ of $\big(1 - e^{-\alpha (r - r_0)}\big)^2 - 1$, in 1/Å. |
| `harmonic` | `r_max` | 1.5 | Distance at which the switching factor is one half, Å. |
| | `skin` | 0.1 | Width of the switch, Å. |
| `repel` | `alpha` | 1.7 | Decay rate of the exponential term (unitless). |
| | `beta` | 0.01 | Weight of the inverse-distance term. |
| | `cutoff` | `null` | As for `lennard_jones`. |

The formulas are in each class's docstring in the
[code reference](reference/popcornn.md). `repel`'s `alpha` and `beta`
default to the values of Hegazy et al., 2026,
[arXiv:2611.22272](https://arxiv.org/abs/2611.22272), Eq. 6, which the
paper attributes to Zhu et al., 2019. The paper also counts only pairs within 3 Å
(Sec. 4.1.3, the sentence after Eq. 6), whereas popcornn's default
`cutoff: null` counts every pair. Set `cutoff: 3.0` to count the same
pairs as the paper; popcornn then also shifts each pair's term so that it
is zero at the cutoff, which Eq. 6 does not state.

## Adding your own potential

A potential is a subclass of
[`BasePotential`][popcornn.potentials.base_potential.BasePotential] (a
PyTorch `nn.Module`) with a `forward` method. `forward` receives the
positions of `N` configurations, shape `[N, D]` (in Å, with
`D = 3 * n_atoms` for atoms), and returns a
[`PotentialOutput`][popcornn.potentials.base_potential.PotentialOutput]
with `energies` of shape `[N, 1]` and `forces` of shape `[N, D]`. The base
class stores the system's data from the images as attributes you can use:
`atomic_numbers`, `n_atoms`, `cell`, `pbc`, `tags`, `charge` and `spin`
(each None for bare-coordinate images), and `device` and `dtype`.

This example is a two-dimensional double well with minima at
$(\pm 1, 0)$ and a saddle point at the origin:

```python
from popcornn.potentials.base_potential import BasePotential, PotentialOutput


class DoubleWell(BasePotential):
    """E = height * (x**2 - 1)**2 + y**2, unitless."""

    def __init__(self, height=1.0, **kwargs):
        # kwargs holds images, device and dtype; BasePotential stores them.
        super().__init__(**kwargs)
        self.height = height

    def forward(self, positions):
        x, y = positions[:, 0], positions[:, 1]
        energies = (self.height * (x**2 - 1) ** 2 + y**2).unsqueeze(-1)  # [N, 1]
        forces = self.calculate_conservative_forces(energies, positions)  # [N, D]
        return PotentialOutput(energies=energies, forces=forces)
```

`calculate_conservative_forces` computes $F = -\partial E/\partial x$ by
[autograd](glossary.md#autograd), so a potential that only computes an
energy gets its forces from it. Two rules keep the loss differentiable:

- Compute the energy from the `positions` tensor you are given, with
  PyTorch operations; popcornn passes positions that require gradients.
- The force-based losses (such as `pvre`) are differentiated through the
  forces, so the forces must themselves be differentiable with respect to
  the positions. `calculate_conservative_forces` keeps that dependence by
  default (`create_graph=True`). If you wrap an MLIP that computes its own
  forces, make sure it does the same, as the `uma` and `newtonnet`
  wrappers do.

A potential whose energy is a sum of terms can also return
`energies_decomposed` (`[N, K]`) and `forces_decomposed` (`[N, K, D]`),
which the `geodesic` integrand needs;
`calculate_conservative_forces_decomposed` computes the latter.

To use the potential by name, put the class in a module of
`popcornn/potentials/` (here `double_well.py`) and add a branch to
`get_potential` in `popcornn/potentials/__init__.py`:

```python
    elif name == "double_well":
        from .double_well import DoubleWell

        return DoubleWell(**kwargs)
```

Then `potential_params: {name: double_well, height: 2.0}` selects it.
There is no registration function for potentials, so this edit of the
source is needed.

## Why a separate `repel` pre-step?

MLIPs are trained on physically reasonable geometries. When the straight
line between reactant and product brings two atoms to, say, 0.3 Å of each
other, an MLIP returns meaningless energies there, and an optimization on
it can fail. The soft-repulsive `repel` potential, run with
`path_integrand_names: geodesic`, performs
[geodesic interpolation](glossary.md#geodesic-interpolation): it bends the
path so that atoms do not pass through each other, without looking for a
transition state. Run it as a first stage, with `track_ts: false`, then
switch to the MLIP in a second stage. The shipped
`examples/configs/gg3.yaml` follows this pattern; see
[Multi-stage optimization](advanced.md#multi-stage-optimization).
