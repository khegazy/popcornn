# Input structures

This page describes how to give popcornn its [images](glossary.md#images)
(the reactant, the product and optional intermediate structures), what
popcornn does with them before it optimizes the path, and the structures it
returns. The function that reads the images is
[`process_images`][popcornn.tools.images.process_images]; the
[`Popcornn`][popcornn.popcornn.Popcornn] constructor calls it with its
`images` and `unwrap_positions` arguments.

## Accepted inputs

`images` can be any of the following. In every case the first image is the
reactant, the last is the product, and at least two are needed.

| Input | Example | What popcornn reads |
| --- | --- | --- |
| A list of `ase.Atoms` | `ase.io.read("rxn.xyz", index=":")` | Positions (Å), atomic numbers, cell, periodic boundary conditions, `FixAtoms` constraints, tags, and `atoms.info["charge"]` and `atoms.info["spin"]`. Nothing else is read: initial magnetic moments, masses, other `atoms.info` keys and attached calculator results are ignored. |
| An `.xyz` or `.traj` file name | `"rxn.xyz"` | Every frame, read with `ase.io.read(name, index=":")`, then as for a list of `ase.Atoms`. |
| A `.json` file name | `"points.json"` | A list of coordinate lists. |
| A `.npy` file name | `"points.npy"` | A NumPy array of shape `[n_images, D]`. |
| A `.pt` file name | `"points.pt"` | A PyTorch tensor of shape `[n_images, D]` saved with `torch.save`. |
| A nested list, NumPy array or tensor | `[[-0.558, 1.442], [0.623, 0.028]]` | Bare coordinates of shape `[n_images, D]`. |

Here `D` is the number of coordinates of one configuration (see
[tensor shapes](glossary.md#tensor-shapes)). Any other file ending raises
`ValueError`.

Use bare coordinates only with the analytic potentials (`muller_brown`,
`wolfe_schlegel`, `schwefel`, `sphere`), which take a point rather than
atoms. Every potential for atoms, from the pair potentials to the
machine-learned interatomic potentials ([MLIPs](glossary.md#mlip)), needs
`ase.Atoms` images, because it reads the atomic numbers from them.

## Reactant, product and intermediate images

Before you hand atoms to popcornn, check four things.

- **Relaxed on the same potential.** The reactant and the product must be
  minima of the potential, with the same settings (model, `task_name`,
  charge and spin), that the TS stage uses; see
  [below](#endpoints-must-be-minima).
- **Same atoms, same order.** All images must have the same number of
  atoms and the same atomic numbers in the same order: atom *i* in the
  reactant is atom *i* in the product. Popcornn checks the atomic numbers
  and raises `ValueError` if they differ, but it cannot detect two atoms
  of the same element that have been swapped.
- **Aligned.** Popcornn does not rotate or translate the images. Remove
  the overall rotation and translation between reactant and product
  yourself (for example with `ase.build.minimize_rotation_and_translation`,
  as in [Getting started](getting-started.md#3-run-on-your-own-reaction),
  which also shows how to combine a separate reactant and product file
  into one images file), or the path will contain that rigid-body motion.
- **Same settings.** The cell, the periodic boundary conditions, the
  constraints, the tags, the charge and the spin must be the same in all
  images; otherwise popcornn raises `ValueError`. The comparison is exact,
  with no tolerance: two cells that differ in the last digit are rejected,
  and constraints are compared by their printed form, so a `FixAtoms`
  with the same indices in a different order is rejected too. The safest
  way is to copy the reactant's cell and constraint onto every other
  image (`atoms.set_cell(reactant.cell)` and
  `atoms.set_constraint(reactant.constraints)`). A reaction in which the
  cell changes cannot be described.

### Endpoints must be minima {#endpoints-must-be-minima}

Popcornn does not relax the reactant and the product: the path starts and
ends exactly at the structures you give (see [Paths](paths.md)), and the
paper's workflow relaxes them on the MLIP before popcornn runs (Hegazy et
al., 2026, [arXiv:2611.22272](https://arxiv.org/abs/2611.22272), Methods,
section "Input Endpoints into Popcornn"). Relax them with an ASE optimizer
and the stage's potential, as in
[Getting started](getting-started.md#3-run-on-your-own-reaction).
Structures relaxed by DFT or another MLIP, or on UMA with another task,
charge or spin, are in general not minima of the stage's potential, and
two things go wrong:

1. **The barrier is measured from the wrong energy.** The reported
   barrier is $E_\text{TS} - E_\text{reactant}$ with the reactant's energy
   as given, not that of the nearby minimum.
2. **The run can converge with no TS.** The TS search reports a peak only
   if it is higher than both endpoints. When both endpoints are minima,
   any path must climb out of the reactant's minimum and descend into the
   product's, so its energy has a peak higher than both. When an endpoint is not a minimum,
   the energy can instead rise (or fall) steadily from the reactant to the
   product. For such a path the `pvre` loss is
   $|E_\text{product} - E_\text{reactant}|$ whatever its shape, which is
   lower than the $2E_\text{TS} - E_\text{reactant} - E_\text{product}$
   of a path over a peak, and its gradient is zero. The optimizer can
   therefore remove the peak, and the convergence check then stops the
   stage. (This explanation is popcornn's own reasoning from the `pvre`
   formula, not a statement of the paper.)

For example, the endpoints of the shipped `examples/configs/gg3.xyz` are
minima of UMA (`uma-s-1p1`, `omol`, charge 0, spin 1): the largest force on
any atom is below 0.01 eV/Å at both. Run with the `morse` pair potential in
place of UMA, on which the force norms at the reactant and product are 4.2
and 3.4 eV/Å, both stages of the two-stage recipe converge (each ends
with a "converged at iter" line), but the energy along the final path
only rises, from −17.90 to
−16.62 eV, the `barrier` column ends at "—", the `pvre` loss ends at 1.28
(the energy difference of the endpoints), and `run.py` warns that there
is no TS. [When there is no TS](getting-started.md#when-there-is-no-ts)
shows how to check the forces at the endpoints.

### Intermediate images

**Intermediate images** are optional structures between the reactant and
the product, for example from a previous NEB run or a guessed
intermediate. With more than two images, popcornn first fits the path
through all of them, by
[`initialize_path`][popcornn.optimization.initialize_path.initialize_path]:

1. **Placement.** Image *k* (counting from 0 at the reactant) is assigned the
   [path parameter](glossary.md#path-parameter) $t_k = k/(n_\text{images} - 1)$,
   so the images are spread evenly in `t` (a label along the path, not
   physical time), however far apart they are in space.
2. **Fit.** The Adam optimizer, with a learning rate of 0.001, changes the
   path's [trainable parameters](glossary.md#trainable-parameters) to
   lower the mean squared displacement between the path at each $t_k$ and
   image *k*. For periodic systems each displacement is first shifted by
   whole cell vectors into the range from −0.5 to 0.5 cell vectors along
   each periodic direction, so a path point that matches a periodic copy
   of image *k* counts as a match. (This is the shortest displacement
   whenever that is shorter than half the cell's smallest face-to-face
   width, but not always otherwise in a skewed cell; see
   [what the potentials do with the cell](#potentials-and-the-cell). For
   the fit it does not matter, since any periodic copy is an equally good
   match.)
3. **Stop.** The fit stops when that mean squared displacement is below
   $10^{-8}$ Å² (per coordinate), or after 10,000 steps, in which case a
   warning is logged and the path is used as it is.

The intermediate images only shape the starting path: the optimization
stages that follow are free to move the path away from them. The
reactant and product, in contrast, stay fixed throughout. (For periodic
systems the returned reactant and product are wrapped into the cell, so
they can differ from your input by whole cell vectors: `ase.build.fcc111`,
for example, puts some atoms just outside the cell, and popcornn returns
them shifted by one cell vector. Compare structures with
`ase.geometry.find_mic`, not by subtracting positions.) The fit needs a
path with trainable parameters, so the `linear` path cannot be given
intermediate images (it fails with `ValueError: optimizer got an empty
parameter list`). Without intermediate images, the path starts as the
path representation's own initial curve: for `mlp`, the straight line
plus a random bend set by the network's random starting weights (see [Paths](paths.md)).

## Periodic cells and unwrapping

When the images are `ase.Atoms` with periodic boundary conditions along
any cell vector, popcornn by default **unwraps** them, so that no atom
appears to jump across the cell between images:

1. The first image (the reactant) is left as it is.
2. For each later image, in order, every atom is moved by whole cell
   vectors to the periodic copy closest to the same atom in the
   previous image, which has already been unwrapped. This is the
   [minimum-image convention](glossary.md#minimum-image-convention),
   computed with `ase.geometry.find_mic`.

This assumes that no atom moves more than half a cell between consecutive
images. If one does, unwrap the images yourself and pass
`unwrap_positions=False` (`unwrap_positions: false` in
`initialization_params`).

The unwrapping changes the positions of the `ase.Atoms` objects you pass
**in place**. An atom of the product may end up outside the cell:

```python
from ase import Atoms
from popcornn import Popcornn

reactant = Atoms(
    "Ar3", positions=[[1, 1, 1], [4, 1, 1], [9.5, 5, 5]], cell=[10, 10, 10], pbc=True
)
product = reactant.copy()
product.positions[2] = [0.5, 5, 5]  # atom 2 crosses the cell boundary
images = [reactant, product]

mep = Popcornn(images=images, path_params={"name": "mlp"}, device="cpu")
print(product.positions[2])  # [10.5  5.   5. ]: changed in place
```

Pass copies (`[atoms.copy() for atoms in images]`) if you need the
originals unchanged. When `images` is a file name, the structures are read
from the file and the file is not changed.

The path itself is computed from the unwrapped positions, and every
configuration it returns is wrapped back into the cell. A movie of the
output path can therefore show an atom leaving one side of the cell and
entering at the other; that is the same motion seen through the periodic
boundary.

### What the potentials do with the cell {#potentials-and-the-cell}

When the images are periodic along any cell vector, every configuration
is wrapped into the cell before each call of the potential: along each
periodic cell vector, each atom is shifted by whole cell vectors so that
it lies inside the cell. What a potential then does with the cell decides
whether it is safe for your system:

| Potential | Neighbors across a cell face | Safe for |
| --- | --- | --- |
| `uma` | Built by fairchem, with periodic copies. | Molecules (`pbc` False on all three cell vectors) and periodic systems with `pbc` True on all three. Mixed `pbc`, such as `[True, True, False]`, fails (see below). |
| `lennard_jones`, `repel` | One periodic copy per atom pair (see below). | Exact for any cell if `cutoff` is set to at most half the smallest distance between opposite faces of the cell, along the periodic directions. |
| `morse`, `harmonic` | None: plain distances between the wrapped positions. | `pbc` False, or a periodic system in which no atom crosses a cell face anywhere along the path. |
| `mace`, `orb`, `newtonnet`, `ani`, `leftnet` | None: the neighbor list has no periodic copies. | `pbc` False. |

- **`uma` and mixed `pbc`.** `ase.build.fcc111` and other slab builders
  set `pbc = [True, True, False]`. fairchem's UMA model accepts only
  `pbc` that is all True or all False, so such images fail at the first
  evaluation with `AssertionError: We can only accept pbc that is all
  true or all false`. For a slab with vacuum above it, set
  `atoms.pbc = True` on every image; the vacuum then separates the slab
  from its periodic copy above.
- **`lennard_jones` and `repel`.** For each atom pair, the displacement is
  shifted by whole cell vectors into the range from −0.5 to 0.5 cell
  vectors along each periodic direction, and only that one copy of the
  pair is counted; an atom never interacts with its own periodic copies.
  This gives the same energy as a full periodic sum (for example ASE's
  `LennardJones` calculator) when `cutoff` is at most half the smallest
  face-to-face width of the cell, since then no pair has more than one
  copy within the cutoff and that copy is the one found. Otherwise the
  energy is wrong, and on a skewed cell even the nearest copy can be
  missed: on the 2 × 2 Pt(111) slab of `ase.build.fcc111` (a 60° cell,
  face-to-face width 4.80 Å), atoms 0 and 3 are 2.77 Å apart, but
  popcornn puts them at 4.80 Å. With the default `cutoff: null` the
  energy of a periodic system is therefore not a periodic sum.
- **`morse` and `harmonic`.** These use plain distances between the
  wrapped positions. When an atom crosses a cell face along the path, it
  reappears on the other side of the cell, far from its neighbors, and the
  energy jumps. For an H₂ molecule in a 10 Å box with `pbc=True`,
  translated across a cell face, the `morse` energy jumps from −0.954 to
  0 eV and back.
- **The other MLIP wrappers** build their neighbor lists from the wrapped
  positions without periodic copies, so an atom near a cell face does not
  see the atoms across it, and a molecule that straddles a face is cut in
  two. This holds even for MLIPs trained on periodic materials, such as
  MACE-MP and Orb: through these wrappers, use them only on molecules and
  clusters. For slabs and bulk, use `uma`.

Popcornn does not warn about any of these cases. In particular, DFT codes
often write `pbc=True` for a molecule in a box; for a molecule, set
`atoms.pbc = False` on every image.

## Fixed atoms

Atoms fixed with ASE's `FixAtoms` constraint are read from the images:

```python
from ase.constraints import FixAtoms

for atoms in images:
    atoms.set_constraint(FixAtoms(indices=[0, 1, 2]))
```

Any other ASE constraint (for example `FixBondLength` or `FixCartesian`)
raises `ValueError`. The constraint must be the same in every image. ASE's
extended XYZ format stores `FixAtoms` (as a `move_mask` column), so an
`.xyz` file written by ASE carries it.

The neural-network paths (`mlp` and the experimental `softmax`,
`soft_one_hot` and `planted_softmax`) add no learned correction to the
coordinates of fixed atoms, so a fixed atom moves on the straight line
between its reactant and product positions. If, as usual, it has the same
position in both, it does not move at all. Three consequences:

- The potential still sees the fixed atoms and computes forces on them.
  Those forces are included in the TS force that popcornn reports: the
  `force` column of the progress table and the stage-end `ts_force_norm`
  are the Euclidean norm of the force over all coordinates, fixed atoms
  included, and `ts_force_mag` is the largest force on any atom, fixed
  atoms included. A slab whose bottom layers are fixed away from their
  equilibrium positions can therefore show a large TS force that the path
  cannot reduce.
- The convergence `threshold`, in contrast, sees only the free atoms: it
  bounds the force on the free atoms (see
  [force norm and fmax](glossary.md#force-norm) for which number to
  compare with your target).
- The constraint is copied to every structure popcornn returns, so
  `get_ts().get_forces()` returns zero force on the fixed atoms, as ASE
  does for any structure with `FixAtoms`.

## Tags, charge and spin

These are read from the first image and must be the same in all images.

- **Tags** (`atoms.get_tags()`, integers, 0 by default in ASE) are copied
  to the output structures and passed to `uma`, but the UMA model code in
  fairchem-core 2.20.0 does not read them. Of the other potentials, only
  `escaip`, which does not currently work, passes them on. You do not need to relabel them, for example to the OC20
  convention.
- **Charge** (`atoms.info["charge"]`, the total charge, an integer, 0 if
  missing) and **spin** (`atoms.info["spin"]`, an integer, 0 if missing,
  without a warning)
  are passed only to `uma`, and they matter only for its molecular task
  (`task_name: omol`): fairchem's documentation of its ASE calculator
  (fairchem-core 2.20.0, `fairchem/core/calculate/ase_calculator.py`)
  states that charge and spin are used only for the `omol` head. For
  `omol`, fairchem expects the spin multiplicity $2S + 1$, so a
  closed-shell singlet has `spin = 1`. Set it explicitly: popcornn passes 0
  when it is missing, whereas fairchem's own ASE calculator would assume 1
  for `omol`. For the other tasks (`oc20`, `omat`, ...), leave both unset:
  popcornn's 0 and 0 are the values fairchem's calculator uses for them.

In an extended XYZ file, write them on each frame's comment line, as in
the shipped `examples/configs/gg3.xyz`:

```text
Properties=species:S:1:pos:R:3 charge=0 spin=1 pbc="F F F"
```

ASE then puts them in `atoms.info` when it reads the file. In Python,
set them on every image:

```python
for atoms in images:
    atoms.info["charge"] = 0
    atoms.info["spin"] = 1
```

## Units

For atoms, popcornn uses ASE's units: positions and cell in Å, energies in
eV, forces in eV/Å. The analytic potentials and the `repel` pair
potential are unitless. The `mace`, `orb`, `newtonnet` and `leftnet`
wrappers return the energy and forces in whatever units the loaded model
was trained in (see [Potentials](potentials.md)); this matters when you
choose a [convergence threshold](glossary.md#convergence-threshold).

## Output structures

After `optimize_path`, two methods return structures. Both return
`ase.Atoms` when the images were `ase.Atoms`, and plain numbers otherwise.

**`get_discrete_path(num_record_points=None)`** evaluates the path at
evenly spaced values of `t` from 0 to 1, both included; the default number
of points is the constructor's `num_record_points`, 101. The points are
evenly spaced in `t`, not in distance, so the structures are usually closer
together in some parts of the path than in others. Only positions are
computed: the returned `ase.Atoms` carry no energy or forces, and
`atoms.get_potential_energy()` raises `PropertyNotImplementedError`. For
bare-coordinate images it returns a list of `num_record_points` lists of
`D` numbers.

To get the energy profile along the path, evaluate the path itself with
`return_energies=True`. It uses the potential of the last stage that ran,
so run this after `optimize_path`:

```python
import torch

t = torch.linspace(0, 1, 101, device=mep.device, dtype=mep.dtype)
out = mep.path(t, return_energies=True)  # the last stage's potential
energies = out.energies.detach().cpu().numpy().ravel()  # one energy per t
```

These are the same 101 values of `t` as `get_discrete_path()`. All the
points go to the potential in one call; on an MLIP, use fewer points if
that call runs out of memory.

**`get_ts()`** returns the [transition state](glossary.md#transition-state)
found at the end of the last stage, evaluated on the last stage's
potential. The `ase.Atoms` holds the energy and forces (eV and eV/Å for
most atomistic potentials; see [Units](#units)) in a
`SinglePointCalculator`, so `atoms.get_potential_energy()` and
`atoms.get_forces()` work. Its ASE velocities are set to $dx/dt$, the
derivative of the positions along the path, which is not a physical
velocity; ASE stores velocities as momenta (mass times velocity), so the
`momenta` column of an XYZ file written from it has no physical meaning.
For bare-coordinate images, it returns a dict of lists with the keys
`ts_time`, `ts_positions`, `ts_energies`, `ts_velocities` and `ts_forces`.
`get_ts()` raises `ValueError` when there is no TS: the path has no energy
peak between the endpoints that is higher than both, the last stage ran
with `track_ts` off, or `optimize_path` has not run.

Every returned `ase.Atoms` carries the images' atomic numbers, cell,
periodic boundary conditions, `FixAtoms` constraint, tags, and charge and
spin in `atoms.info`. When your images had no charge or spin, the
returned structures carry the defaults, `charge=0` and `spin=0`, and an
XYZ file written from them says so; before reading such a file into
UMA's `omol` task, set the spin to the real multiplicity. Positions are
wrapped into the cell for periodic systems.

The script `examples/run.py` writes these to the current directory:

| File | Written when | Contents |
| --- | --- | --- |
| `popcornn_path.xyz` | images are `ase.Atoms` | The 101 structures of `get_discrete_path()`, positions only. |
| `popcornn_ts.xyz` | images are `ase.Atoms` and a TS was found | The structure of `get_ts()`, with its energy and forces. Without a TS, `run.py` warns and writes no file. |
| `popcornn_path.pdf` | images are two-dimensional coordinates | The path drawn on the contours of the potential, with the TS marked when one was found. |

To write them yourself:

```python
from ase.io import write

write("path.xyz", mep.get_discrete_path())
write("ts.xyz", mep.get_ts())
```
