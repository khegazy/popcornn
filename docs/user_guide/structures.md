# Input structures

How to give popcornn its {term}`images` (the reactant, the product and
optional intermediate structures), and what popcornn does with them before
it optimizes the path: fitting through intermediates, unwrapping periodic
cells, fixed atoms, charge and spin. Read it before you prepare the input
file of your own reaction. The function that reads the images is
{func}`~popcornn.tools.process_images`; the {class}`~popcornn.Popcornn`
constructor calls it with {confval}`initialization_params.images` and
{confval}`initialization_params.unwrap_positions`.

(accepted-inputs)=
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
{term}`tensor shapes`). Any other file ending raises `ValueError`.

Use bare coordinates only with the analytic potentials (`muller_brown`,
`wolfe_schlegel`, `schwefel`, `sphere`), which take a point rather than
atoms. Every potential for atoms, from the pair potentials to the
machine-learned interatomic potentials ({term}`MLIPs <MLIP>`), needs
`ase.Atoms` images, because it reads the atomic numbers from them.

## Reactant, product and intermediate images

Before you hand atoms to popcornn, check four things.

- **Relaxed on the same potential.** The reactant and the product must be
  minima of the potential, with the same settings (model, `task_name`,
  charge and spin), that the TS stage uses; see
  {ref}`endpoints-must-be-minima`.
- **Same atoms, same order.** All images must have the same number of
  atoms and the same atomic numbers in the same order: atom *i* in the
  reactant is atom *i* in the product. Popcornn checks the atomic numbers
  and raises `ValueError` if they differ, but it cannot detect two atoms of
  the same element that have been swapped.
- **Aligned.** Popcornn does not rotate or translate the images. Remove the
  overall rotation and translation between reactant and product yourself
  (for example with `ase.build.minimize_rotation_and_translation`, as in
  {ref}`relax-the-endpoints`, which also shows how to combine a separate
  reactant and product file into one images file), or the path will
  contain that rigid-body motion.
- **Same settings.** The cell, the periodic boundary conditions, the
  constraints, the tags, the charge and the spin must be the same in all
  images; otherwise popcornn raises `ValueError`. The comparison is exact,
  with no tolerance: two cells that differ in the last digit are rejected,
  and constraints are compared by their printed form, so a `FixAtoms` with
  the same indices in a different order is rejected too. The safest way is
  to copy the reactant's cell and constraint onto every other image
  (`atoms.set_cell(reactant.cell)` and
  `atoms.set_constraint(reactant.constraints)`). A reaction in which the
  cell changes cannot be described.

(endpoints-must-be-minima)=
### Endpoints must be minima

Popcornn does not relax the reactant and the product: the path starts and
ends exactly at the structures you give (see {ref}`paths`), and the paper's
workflow relaxes them on the MLIP before popcornn runs (Hegazy et al.,
2026, [arXiv:2611.22272](https://arxiv.org/abs/2611.22272), Methods,
section "Input Endpoints into Popcornn"). Relax them with an ASE optimizer
and the stage's potential, as in {ref}`relax-the-endpoints`. Structures
relaxed by DFT or another MLIP, or on UMA with another task, charge or
spin, are in general not minima of the stage's potential, and two things
go wrong:

1. **The barrier is measured from the wrong energy.** The reported barrier
   is $E_\text{TS} - E_\text{reactant}$ with the reactant's energy as
   given, not that of the nearby minimum.
2. **The run can converge with no TS.** The TS search reports a peak only
   if it is higher than both endpoints. When both endpoints are minima, any
   path must climb out of the reactant's minimum and descend into the
   product's, so its energy has a peak higher than both. When an endpoint is
   not a minimum, the energy can instead rise (or fall) steadily from the
   reactant to the product. For such a path the `pvre` loss is
   $|E_\text{product} - E_\text{reactant}|$ whatever its shape, which is
   lower than the $2E_\text{TS} - E_\text{reactant} - E_\text{product}$ of a
   path over a peak, and its gradient is zero. The optimizer can therefore
   remove the peak, and the convergence check then stops the stage. (This
   explanation is popcornn's own reasoning from the `pvre` formula, not a
   statement of the paper.)

For example, the endpoints of the shipped `examples/configs/gg3.xyz` are
minima of UMA (`uma-s-1p1`, `omol`, charge 0, spin 1): the largest force on
any atom is below 0.01 eV/Å at both. Run with the `morse` pair potential in
place of UMA, on which the force norms at the reactant and product are 4.2
and 3.4 eV/Å, both stages of the two-stage recipe converge (each ends with
a "converged at iter" line), but the energy along the final path only
rises, from −17.90 to −16.62 eV, the `barrier` column ends at "—", the
`pvre` loss ends at 1.28 (the energy difference of the endpoints), and
`run.py` warns that there is no TS. {ref}`when-there-is-no-ts` shows how to
check the forces at the endpoints.

(intermediate-images)=
### Intermediate images

**Intermediate images** are optional structures between the reactant and
the product, for example from a previous NEB run or a guessed
intermediate. With more than two images, popcornn first fits the path
through all of them, with {func}`~popcornn.optimization.initialize_path`:

1. **Placement.** Image *k* (counting from 0 at the reactant) is assigned
   the {term}`path parameter` $t_k = k/(n_\text{images} - 1)$, so the images
   are spread evenly in `t`, however far apart they are in space.
2. **Fit.** The Adam optimizer, with a learning rate of 0.001, changes the
   path's {term}`trainable parameters` to lower the mean squared
   displacement between the path at each $t_k$ and image *k*. For periodic
   systems each displacement is first shifted by whole cell vectors into
   the range from −0.5 to 0.5 cell vectors along each periodic direction,
   so a path point that matches a periodic copy of image *k* counts as a
   match. (This is the shortest displacement whenever that is shorter than
   half the cell's smallest face-to-face width, but not always otherwise in
   a skewed cell: on the 60° cell of the 2 × 2 Pt(111) slab of
   `ase.build.fcc111`, a displacement of 2.77 Å between two atoms comes out
   as 4.80 Å. For the fit it does not matter, since any periodic copy is an
   equally good match.)
3. **Stop.** The fit stops when that mean squared displacement is below
   $10^{-8}$ Å² (per coordinate), or after 10,000 steps, in which case a
   warning is logged and the path is used as it is.

The intermediate images only shape the starting path: the optimization
stages that follow are free to move the path away from them. The reactant
and product, in contrast, stay fixed throughout. (For periodic systems the
returned reactant and product are wrapped into the cell, so they can differ
from your input by whole cell vectors: `ase.build.fcc111`, for example,
puts some atoms just outside the cell, and popcornn returns them shifted by
one cell vector. Compare structures with `ase.geometry.find_mic`, not by
subtracting positions.) The fit needs a path with trainable parameters, so
the `linear` path cannot be given intermediate images (it raises a
`ValueError` saying that it has no trainable parameters). Without intermediate
images, the path starts as the path representation's own initial curve: for
`mlp`, the straight line plus a random bend set by the network's random
starting weights (see {ref}`mlp-default`).

(periodic-cells-and-unwrapping)=
## Periodic cells and unwrapping

When the images are `ase.Atoms` with periodic boundary conditions along
any cell vector, popcornn by default **unwraps** them, so that no atom
appears to jump across the cell between images:

1. The first image (the reactant) is left as it is.
2. For each later image, in order, every atom is moved by whole cell
   vectors to the periodic copy closest to the same atom in the previous
   image, which has already been unwrapped. This is the
   {term}`minimum-image convention`, computed with `ase.geometry.find_mic`.

This assumes that no atom moves more than half a cell between consecutive
images. If one does, unwrap the images yourself and turn
{confval}`initialization_params.unwrap_positions` off.

The unwrapping is done on copies, so the `ase.Atoms` objects you pass are
not changed. An atom of the unwrapped product may lie outside the cell:

```python
from ase import Atoms
from popcornn import Popcornn

reactant = Atoms(
    "Ar3", positions=[[1, 1, 1], [4, 1, 1], [9.5, 5, 5]], cell=[10, 10, 10], pbc=True
)
product = reactant.copy()
product.positions[2] = [0.5, 5, 5]  # atom 2 crosses the cell boundary
images = [reactant, product]

reaction_path = Popcornn(images=images, path_params={"name": "mlp"}, device="cpu")
print(
    reaction_path.images.positions[1, 6:]
)  # tensor([10.5000,  5.0000,  5.0000]): unwrapped
print(product.positions[2])  # [0.5 5.  5. ]: your product is unchanged
```

The path itself is computed from the unwrapped positions, and every
configuration it returns is wrapped back into the cell. A movie of the
output path can therefore show an atom leaving one side of the cell and
entering at the other; that is the same motion seen through the periodic
boundary.

(potentials-and-the-cell)=
### What the potentials do with the cell

When the images are periodic along any cell vector, every configuration is
wrapped into the cell before each call of the potential: along each
periodic cell vector, each atom is shifted by whole cell vectors so that it
lies inside the cell. What a potential then does with the cell decides
whether it is safe for your system:

| Potential | Neighbors across a cell face | Safe for |
| --- | --- | --- |
| `uma` | Built by fairchem, with periodic copies. | Molecules (`pbc` False on all three cell vectors) and periodic systems with `pbc` True on all three. Mixed `pbc`, such as `[True, True, False]`, needs fairchem-core 2.21.0 or later (see below). |
| `lennard_jones`, `repel` | Every periodic copy within `cutoff`, including an atom's copies of itself (see below). | Any cell and `pbc`. `lennard_jones` needs a `cutoff`; `repel` has a default one. |
| `morse`, `harmonic` | None: plain distances between the wrapped positions. | `pbc` False, or a periodic system in which no atom crosses a cell face anywhere along the path. |
| `mace`, `newtonnet` with your calculator (`{"calculator": calc}`, Python) | Built by the calculator's package, with periodic copies. | Molecules and periodic systems. |
| `mace`, `newtonnet` by `name`, `ani`, `leftnet` | None: the neighbor list has no periodic copies. | `pbc` False; periodic images raise `ValueError`. |
| `orb` | Built by `orb-models`, with periodic copies, as `ORBCalculator` builds them. | Molecules (`pbc` False on all three cell vectors) and periodic systems with `pbc` True on all three; mixed `pbc` raises `ValueError`. |

- **`uma` and mixed `pbc`.** `ase.build.fcc111` and other slab builders set
  `pbc = [True, True, False]`. fairchem-core 2.21.0 and later run UMA with
  such `pbc`. Older versions accept only `pbc` that is all True or all
  False, and popcornn then raises `ValueError` when it builds the
  potential. With them, set `atoms.pbc = True` on every image of a slab
  with vacuum above it; the vacuum then separates the slab from its
  periodic copy above.
- **`lennard_jones` and `repel`.** The energy is a sum over every pair of
  an atom and a periodic copy of another atom, or of itself, closer than
  `cutoff`, each pair counted once, for any cutoff and any cell shape; it
  equals ASE's `LennardJones` calculator with `smooth=False` at the same
  cutoff. A pair of an atom with its own copy adds energy but no force,
  since the copy moves with the atom. In a periodic cell a sum over all
  pairs has no finite value, so a cutoff is needed: `lennard_jones` raises
  `ValueError` without one, and `repel`, the first stage of the default
  recipe, uses a default of $(1 + \ln(100)/\alpha)$ times the largest sum
  of covalent radii $r_0$ in the system (3.7 $r_0$ with the default
  $\alpha$: 5.6 Å for H, C, N and O, 10.1 Å with Pt), where each pair's
  exponential term has fallen to 1% of its value at $r_0$. Without
  periodic boundary conditions the default (none) still counts every pair.
- **`morse` and `harmonic`.** These use plain distances between the wrapped
  positions. When an atom crosses a cell face along the path, it reappears
  on the other side of the cell, far from its neighbors, and the energy
  jumps. For an H₂ molecule in a 10 Å box with `pbc=True`, translated
  across a cell face, the `morse` energy jumps from −0.954 to 0 eV and
  back.
- **The other MLIP wrappers** build their neighbor lists from the wrapped
  positions without periodic copies, so an atom near a cell face does not
  see the atoms across it, and a molecule that straddles a face is cut in
  two. This holds even for MLIPs trained on periodic materials, such as
  MACE-MP and Orb: through these wrappers, use them only on molecules and
  clusters. For slabs and bulk, use `uma`.

Popcornn does not warn about any of these cases. In particular, DFT codes
often write `pbc=True` for a molecule in a box; for a molecule, set
`atoms.pbc = False` on every image.

(fixed-atoms)=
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

The neural-network paths (`mlp` and the experimental `soft_one_hot` and
`planted_softmax`) add no learned correction to the coordinates of fixed
atoms, so a fixed atom moves on the straight line between its reactant and
product positions. If, as usual, it has the same position in both, it does
not move at all. Three consequences:

- The potential still sees the fixed atoms and computes forces on them,
  which the path cannot reduce: a slab whose bottom layers are fixed away
  from their equilibrium positions has a large force on them however well
  the path is converged. The TS force that popcornn reports leaves them
  out, as ASE does: the `force` column of the progress table and the
  stage-end `ts_force_norm` are the Euclidean norm of the force over the
  coordinates of the free atoms, and `ts.force_mag` is the largest force on
  any free atom. Only `path.ts.force`, the raw force of the potential at
  the TS, includes them.
- The convergence `threshold` likewise sees only the free atoms: it bounds
  the force on the free atoms (see {ref}`force-norm` for which number to
  compare with your target).
- The constraint is copied to every structure popcornn returns, so
  `ts_to_atoms(path.ts).get_forces()` returns zero force on the fixed atoms, as ASE does
  for any structure with `FixAtoms`.

(tags-charge-and-spin)=
## Tags, charge and spin

These are read from the first image and must be the same in all images;
a charge or spin set on some images but not on others counts as different.

- **Tags** (`atoms.get_tags()`, integers, 0 by default in ASE) are copied
  to the output structures and passed to `uma`, but the UMA model code in
  fairchem-core 2.20.0 does not read them. No other potential uses them.
  You do not need to relabel them, for example to the OC20 convention.
- **Charge** (`atoms.info["charge"]`, the total charge, an integer) and
  **spin** (`atoms.info["spin"]`, an integer) are passed only to `uma`, and
  they matter only for its molecular task (`task_name: omol`): fairchem's
  documentation of its ASE calculator (fairchem-core 2.20.0,
  `fairchem/core/calculate/ase_calculator.py`) states that charge and spin
  are used only for the `omol` head. For `omol`, fairchem expects the spin
  multiplicity $2S + 1$, so a closed-shell singlet has `spin = 1`.
  popcornn fills in no default: a charge or spin that your images do not
  set gets fairchem's default, as with fairchem's own ASE calculator on
  your structures. For `omol` that is charge 0 and spin 1, each with a
  warning from fairchem; set both explicitly for an ion or an open-shell
  molecule. A value you set, 0 included, is passed unchanged. Spin 0 is
  not a multiplicity: on the reactant of `gg3.xyz`, UMA's energy with
  spin 0 differs from that with spin 1 by 3.25 eV with `uma-s-1p2` and
  0.03 eV with `uma-s-1p1`. For the other tasks (`oc20`, `omat`, ...),
  leave both unset; fairchem uses 0 and 0 for them. This holds for
  `name: uma` and for a stage that takes your own ASE calculator
  ({ref}`your-own-ase-calculator`), which is handed your first image's
  `atoms.info` as given. The structures popcornn returns carry the charge
  and the spin in `atoms.info` only when your images set them
  ({ref}`output-structures`).

In an extended XYZ file, write them on each frame's comment line, as in
the shipped `examples/configs/gg3.xyz`:

```text
Properties=species:S:1:pos:R:3 charge=0 spin=1 pbc="F F F"
```

ASE then puts them in `atoms.info` when it reads the file. A `.traj` file
keeps them only if they were set before it was written. In Python, set them
on every image:

```python
for atoms in images:
    atoms.info["charge"] = 0
    atoms.info["spin"] = 1
```

(units)=
## Units

For atoms, popcornn uses ASE's units: positions and cell in Å, energies in
eV, forces in eV/Å. The analytic potentials and the `repel` pair potential
are unitless. The `mace`, `newtonnet` and `leftnet` wrappers return
the energy and forces in whatever units the loaded model was trained in
(see {ref}`machine-learned-interatomic-potentials`); this matters when you
choose a {term}`convergence threshold`.
