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
| A list of `ase.Atoms` | `ase.io.read("rxn.xyz", index=":")` | Positions (Å), atomic numbers, cell, periodic boundary conditions, `FixAtoms` constraints, tags, and `atoms.info["charge"]` and `atoms.info["spin"]`. |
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

Before you hand atoms to popcornn, check three things.

- **Same atoms, same order.** All images must have the same number of
  atoms and the same atomic numbers in the same order: atom *i* in the
  reactant is atom *i* in the product. Popcornn checks the atomic numbers
  and raises `ValueError` if they differ, but it cannot detect two atoms
  of the same element that have been swapped.
- **Aligned.** Popcornn does not rotate or translate the images. Remove
  the overall rotation and translation between reactant and product
  yourself (for example with `ase.build.minimize_rotation_and_translation`),
  or the path will contain that rigid-body motion.
- **Same settings.** The cell, the periodic boundary conditions, the
  constraints, the tags, the charge and the spin must be the same in all
  images; otherwise popcornn raises `ValueError`. A reaction in which the
  cell changes cannot be described.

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
   image *k*. For periodic systems each displacement is taken to the
   nearest periodic copy.
3. **Stop.** The fit stops when that mean squared displacement is below
   $10^{-8}$ Å² (per coordinate), or after 10,000 steps, in which case a
   warning is logged and the path is used as it is.

The intermediate images only shape the starting path: the optimization
stages that follow are free to move the path away from them. The
reactant and product, in contrast, stay fixed throughout. The fit needs a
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

Not every potential uses the cell. `uma`, `lennard_jones` and `repel` use
the periodic boundary conditions; `morse` and `harmonic` measure plain
Cartesian distances and ignore the cell, and the other MLIP wrappers build their
neighbor lists without periodic copies, so they apply to molecules only.
See [Potentials](potentials.md).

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
position in both, it does not move at all. Two consequences:

- The potential still sees the fixed atoms and computes forces on them.
  Those forces are included in the TS force that popcornn reports: the
  `force` column of the progress table and the stage-end `ts_force_norm`
  are the Euclidean norm of the force over all coordinates, fixed atoms
  included. A slab whose bottom layers are fixed away from their
  equilibrium positions can therefore show a large TS force that the path
  cannot reduce.
- The constraint is copied to every structure popcornn returns.

## Tags, charge and spin

These are read from the first image and must be the same in all images.

- **Tags** (`atoms.get_tags()`, integers, 0 by default in ASE) are passed
  to `uma`, whose fairchem model accepts them. The other potentials ignore
  them.
- **Charge** (`atoms.info["charge"]`, the total charge, an integer, 0 if
  missing) and **spin** (`atoms.info["spin"]`, an integer, 0 if missing)
  are passed only to `uma`. For UMA's molecular task (`task_name: omol`),
  fairchem expects the spin multiplicity $2S + 1$, so a closed-shell
  singlet has `spin = 1`. Set it explicitly: popcornn passes 0 when it is
  missing, whereas fairchem's own ASE calculator would assume 1 for
  `omol`.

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
spin in `atoms.info`. Positions are wrapped into the cell for periodic
systems.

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
