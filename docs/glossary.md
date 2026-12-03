# Glossary

The words these pages and popcornn's docstrings use, one short definition
each, in alphabetical order. Link to a term with ``{term}`Barrier` `` in a
page or ``:term:`Barrier` `` in a docstring.

```{glossary}
Adaptive quadrature
  {term}`Quadrature` that chooses its evaluation points as it goes: it
  estimates its own error on each piece (*panel*) of the integration range
  and splits the panels where the error is too large, so more points land
  where the {term}`integrand` changes quickly. Popcornn uses the
  [padaquad](https://khegazy.github.io/padaquad/) package, by default with
  a 7-point Gauss–Kronrod rule (`method: gk7`: on each panel the integrand
  is evaluated at 7 fixed points, and comparing the 7-point estimate with
  the 3-point Gauss estimate from 3 of the same points gives the error).
  {confval}`integrator_params.rtol` and {confval}`integrator_params.atol`
  set the accepted error; see {ref}`integrator-tolerances`.

Autograd
  PyTorch's automatic differentiation: it computes exact derivatives of any
  quantity built from PyTorch operations. Popcornn uses it for the path's
  {term}`velocity`, for the forces of potentials that only compute an
  energy ($F = -\partial E / \partial x$), and for the {term}`gradient` of
  the {term}`loss`.

Barrier
  The energy of the {term}`transition state` minus the energy of the
  reactant, $E_\text{TS} - E_\text{reactant}$, in the potential's energy
  unit (eV for most atomistic potentials; see {ref}`units`). Popcornn
  reports it in the `barrier` column of the progress table. It is always
  positive, because popcornn reports only a TS that is higher than both
  the reactant and the product. It is a potential-energy difference to an
  unrefined TS, without zero-point, thermal or entropy corrections; see
  {ref}`what-the-barrier-is`.

Configuration
  The positions of all atoms at one point on the {term}`path`: a vector of
  `D` numbers (see {term}`tensor shapes`), in Å. For a two-dimensional
  analytic potential it is a point $(x, y)$. Not to be confused with the
  YAML *configuration file* that sets up a run, which these pages call a
  config (see {ref}`configuration-reference`).

Convergence threshold and patience
Convergence threshold
  The stopping rule of a {term}`stage`. After each {term}`iteration`,
  popcornn compares the {term}`gradient norm` of the {term}`path integral`
  with {confval}`optimizer_params.threshold`; the stage ends early once the
  norm has been below it for {confval}`optimizer_params.patience`
  consecutive iterations, counting from
  {confval}`optimizer_params.start_threshold_after`. Otherwise the stage
  runs {confval}`optimization_params.num_optimizer_iterations` iterations.
  `threshold` bounds a gradient with respect to the path network's
  parameters, not a force; for the `pvre` integrand it is set from the
  force you accept at the TS. See {ref}`convergence`.

Device and precision
Device
  The *device* is where the computation runs: `"cpu"` or `"cuda"` (an
  NVIDIA GPU). The *precision* (`dtype`) is the floating-point format:
  `"float32"`, about 7 significant digits, or `"float64"`, about 16 digits,
  slower and twice the memory. See {confval}`initialization_params.device`
  and {confval}`initialization_params.dtype`.

Fixed atoms
  Atoms held by ASE's `FixAtoms` constraint in the input images. The
  neural-network paths give their coordinates no learned correction, so
  they move on the straight line between their reactant and product
  positions, and stay put when those are the same. See {ref}`fixed-atoms`.

Force norm and fmax
Force norm
fmax
  Two ways to turn the force on all atoms into one number. The *force
  norm* $\lVert \mathbf{F} \rVert_2$ is the Euclidean norm over all `D`
  coordinates (all atoms together); *fmax* is the largest force on any one
  atom, which ASE's optimizers, NEB codes and Sella stop on. Popcornn's
  force target and its `force` column are force norms. See
  {ref}`force-norm` for which popcornn output is which.

Geodesic interpolation
  A way to build a first guess of a reaction path that avoids atoms passing
  through each other (Zhu et al., 2019,
  [doi:10.1063/1.5090303](https://doi.org/10.1063/1.5090303)). Popcornn does
  it with the `repel` potential and the `geodesic` integrand, usually as a
  first {term}`stage`; see {ref}`why-a-separate-repel-pre-step`.

Gradient
  The vector of derivatives of the {term}`loss` with respect to every
  {term}`trainable parameter <trainable parameters>` of the path. The
  {term}`optimizer` moves the parameters against it to lower the loss. Not
  to be confused with the energy gradient (minus the force) with respect to
  the atomic positions.

Gradient norm
  The length of the {term}`gradient`, shown in the `grad` column of the
  progress table: the Euclidean (L2) norm, or the largest entry, as set by
  {confval}`integrator_params.norm`. It is not a force (see
  {term}`force norm and fmax`). The {term}`convergence threshold` is a
  threshold on it. Popcornn computes it by {term}`adaptive quadrature`, so
  it carries the integration error; with the recommended `rtol: 1.0` that
  error can be as large as the gradient itself near convergence, and the
  column fluctuates instead of falling smoothly (see
  {ref}`integrator-tolerances`).

Huber and pseudo-Huber loss
  Functions that are quadratic for small values and grow only linearly for
  large ones, so that a few large values do not dominate a sum. Popcornn's
  `pvre_huber` and `pvre_pseudo_huber` integrands apply them to the
  {term}`pVRE` quantity $\mathbf{v} \cdot \mathbf{F}$; the pseudo-Huber
  form is smooth everywhere. See {ref}`loss-functions`.

Images
  The input structures: the reactant first, the product last, and optional
  intermediate structures between them. All images must have the same atoms
  in the same order. See {doc}`user_guide/structures`.

Integrand
  The quantity evaluated at each point of the {term}`path` whose integral
  over the {term}`path parameter` `t` is the {term}`loss`, for example
  `pvre`, $|\mathbf{v} \cdot \mathbf{F}|$. See {ref}`loss-functions` for the
  built-in integrands and {ref}`custom-integrands` to write your own.

Integration envelope
  An optional weight $w(t)$ on the {term}`path integral` that changes along
  the path, so that some parts of the path count more than others in the
  {term}`loss`. The built-in envelopes weight the ends of the path more
  than its middle, and their strength can be scheduled down to zero during
  a stage. See {ref}`integration-envelope`.

Iteration
  One step of the {term}`optimizer`: integrate the {term}`gradient` of the
  {term}`loss` along the path once, then update the path's
  {term}`trainable parameters` once. A {term}`stage` runs at most
  {confval}`optimization_params.num_optimizer_iterations` of them.

Learning rate
  The step size of the {term}`optimizer`: how far the
  {term}`trainable parameters` move in one {term}`iteration`. Set with `lr`
  in {confval}`optimizer_params.optimizer`. Too large a value makes the
  optimization unstable; too small a value makes it slow.

Loss
  The single number the {term}`optimizer` lowers. In popcornn it is the
  {term}`path integral` of the weighted sum of the
  {term}`loss terms <loss term>`, plus the optional {term}`TS loss` and {term}`TS region loss`.

Loss term
  One {term}`integrand` with its weight (its scale) in the {term}`loss`. A
  stage lists its terms with {confval}`integrator_params.path_integrand_names`
  and weights them with {confval}`integrator_params.path_integrand_scales`.

Minimum-energy path
MEP
  A steepest-descent path: from a first-order {term}`saddle point`, it
  follows the force downhill to a minimum on each side, so the force has no
  component perpendicular to it. The same reactant and product can be
  joined by several MEPs through different saddle points, so an MEP need
  not go over the lowest saddle. Popcornn's `pvre` path is not an MEP (see
  {term}`pVRE`); an intrinsic reaction coordinate (IRC) calculation from
  the refined TS gives one. See {doc}`user_guide/how_it_works`.

Minimum-image convention
  In a periodic cell, the rule that the displacement between two atoms is
  taken to the nearest periodic copy of the second atom. Popcornn uses it,
  through `ase.geometry.find_mic`, to {term}`unwrap <unwrapping>` periodic
  images. The `lennard_jones` and `repel` potentials and the fit through
  intermediate images use a simpler rule, which shifts the displacement
  into the range from −0.5 to 0.5 cell vectors along each periodic
  direction; that finds the nearest copy for pairs closer than half the
  cell's smallest face-to-face width, but not always for pairs farther
  apart in a skewed cell (see {ref}`potentials-and-the-cell`).

MLIP
  A machine-learned interatomic potential: a {term}`neural network`
  trained on quantum-chemistry data that predicts energies and forces from
  atomic positions, much faster than the calculations it was trained on.
  Examples are UMA, MACE and Orb; see
  {ref}`machine-learned-interatomic-potentials`.

Neural network and MLP
Neural network
  A function built from layers, each a linear map followed by a simple
  nonlinear function (the *activation*, such as GELU or tanh), whose
  coefficients are {term}`trainable parameters`. A multi-layer perceptron
  (MLP) is the simplest kind, a chain of such layers. Popcornn's `mlp` path
  uses a small MLP with one input, `t`, and `D` outputs; see
  {ref}`mlp-default`.

Optimizer
  The algorithm that updates the {term}`trainable parameters` from the
  {term}`gradient`, one {term}`iteration` at a time. Any class of
  `torch.optim` can be named in {confval}`optimizer_params.optimizer`; the
  examples use Adam, a gradient-descent method that adapts the step of each
  parameter to the size of its recent gradients.

Out-of-memory error
OOM
  The error raised when a computation needs more GPU memory than is free.
  See {doc}`user_guide/memory`.

Path
  The continuous curve of {term}`configurations <configuration>` from the
  reactant to the product that popcornn optimizes, written $x(t)$. Its
  shape is set by {term}`trainable parameters`; see {ref}`paths`.

Path integral
  The integral of the {term}`integrands <integrand>` along the path,
  $\int_0^1 \ell\big(x(t)\big)\,\mathrm{d}t$. It is the main part of the
  {term}`loss`. Popcornn computes it by {term}`adaptive quadrature`.

Path parameter
  The number `t`, from 0 (reactant) to 1 (product), that labels points
  along the path. It is not physical time, and equal steps in `t` are not
  equal distances along the path. The code calls it `time`.

Peak
  A local maximum of the energy along the path, found by the TS search (see
  {ref}`how-the-ts-is-found`). The `peaks` column of the progress table
  counts them; the highest one, if it is higher than both endpoints, is the
  {term}`transition state`.

Periodic boundary conditions
PBC
  The convention that a crystal or surface model repeats its cell in space,
  so an atom leaving one side of the cell re-enters on the other. Popcornn
  reads the cell and the PBC flags from the `ase.Atoms` images; see
  {ref}`periodic-cells-and-unwrapping`.

Potential
  The energy model: given configurations, it returns energies and usually
  forces. It is either an analytic function or an {term}`MLIP`. See
  {doc}`user_guide/potentials`.

Potential energy surface
PES
  The energy as a function of all atomic coordinates. Minima are stable
  structures; first-order saddle points are transition states. See
  {doc}`user_guide/how_it_works`.

pVRE and VRE
pVRE
VRE
  The *projected variational reaction energy* integrand,
  $|\mathbf{v} \cdot \mathbf{F}|$, where $\mathbf{v} = \mathrm{d}x/\mathrm{d}t$
  is the path's {term}`velocity` and $\mathbf{F}$ the force. Since
  $\mathbf{v} \cdot \mathbf{F} = -\mathrm{d}E/\mathrm{d}t$, its integral is
  the sum of all climbs and descents in energy along the path. For every
  path that rises steadily to its highest point and falls steadily after
  it, the integral is $2E_\text{TS} - E_\text{reactant} - E_\text{product}$,
  so it is smallest for paths over the lowest saddle but does not choose
  among them: the converged path is determined only near the TS and is not
  an {term}`MEP`. The *variational reaction energy* (VRE) integrand is
  $\lVert \mathbf{F} \rVert \lVert \mathbf{v} \rVert$; minimizing its
  integral gives an MEP. VRE is due to Crehuet and Bofill, 2005,
  *J. Chem. Phys.* 122, 234105,
  [doi:10.1063/1.1927521](https://doi.org/10.1063/1.1927521), and pVRE to
  Birkholz and Schlegel, 2015, *J. Chem. Phys.* 143, 244101,
  [doi:10.1063/1.4937764](https://doi.org/10.1063/1.4937764). Popcornn uses
  them as path-integral losses for a neural-network path, in the form of
  Hegazy et al., 2026, [arXiv:2611.22272](https://arxiv.org/abs/2611.22272),
  Sec. 2.1, Eqs. 3 and 4. See {ref}`loss-functions`.

Quadrature
  Numerical integration: approximating an integral by a weighted sum of the
  integrand's values at chosen points. See also {term}`adaptive quadrature`.

Saddle point
  A stationary point of the {term}`PES` that is a maximum along one
  direction and a minimum along all others. The transition state of a
  reaction is a first-order saddle point.

Scheduler
  A rule that changes a setting, such as the {term}`learning rate` or the
  weight of a {term}`loss term`, at every {term}`iteration` of a
  {term}`stage`, for example decaying it to zero. See {ref}`schedulers`.

Seed
  The starting value of PyTorch's random number generator
  ({confval}`initialization_params.seed`). It fixes the path network's
  starting weights and the integrator's random starting points, so the same
  seed on the same machine and software usually gives the same run (some
  GPU operations are not exactly reproducible).

Stage
  One dict of settings passed to {meth}`~popcornn.Popcornn.optimize_path`:
  a {term}`potential`, {term}`loss terms <loss term>`, an {term}`optimizer`
  and a stopping rule. A run is one or more stages, run in order; each
  starts from the path the previous one left. See
  {ref}`multi-stage-optimization`.

Tensor shapes
  Docstrings give array shapes with these letters. `N`: the number of
  points along the path evaluated at once. `D`: the number of coordinates
  of one {term}`configuration`, `3 * n_atoms` for atoms (positions are
  flattened) and 2 for the two-dimensional analytic potentials. `K`: the
  number of terms a potential splits its energy into
  (`energies_decomposed`), one per atom pair for `lennard_jones`, `morse`,
  `harmonic` and `repel`, and one per coordinate for `schwefel`; the other
  potentials do not split their energy, and asking them for
  `energies_decomposed` raises `ValueError`. `n_atoms`, `n_images`: the
  number of atoms and of {term}`images`. `B`, `C`: the two leading
  dimensions of a three-dimensional batch of `t` values, `[B, C, 1]`, which
  a path also accepts; the integrator does not use this form, it passes `t`
  as `[N, 1]`.

Trainable parameters
  The numbers that define the shape of the {term}`path`, written $\theta$:
  the weights and biases of its {term}`neural network`. The
  {term}`optimizer` changes them; the reactant and product never change.

Transition state
TS
  In popcornn's output, the highest energy {term}`peak` on the path
  strictly between the reactant and the product, provided it is higher than
  both. A path without such a peak has no TS. It approximates the
  {term}`saddle point` of the reaction; refine it with a saddle-point
  optimizer before using its energy quantitatively (see {ref}`refine-the-ts`).

TS loss
  An optional extra loss evaluated at the current {term}`transition state`
  only, for example its force magnitude (`F_mag`) or energy (`E`). Set with
  {confval}`optimizer_params.ts_time_loss`; see
  {ref}`transition-state-losses`.

TS region loss
  An optional extra loss integrated over a window of the path around the
  current {term}`transition state`. Set with
  {confval}`optimizer_params.ts_region_loss`; see {ref}`ts-region-loss`.

Unwrapping
  For periodic images: moving each atom by whole cell vectors so that it
  does not jump across the cell from one image to the next. See
  {ref}`periodic-cells-and-unwrapping`.

Velocity
  The derivative of the configuration with respect to the
  {term}`path parameter`, $\mathbf{v} = \mathrm{d}x/\mathrm{d}t$, in Å per
  unit of `t`. It points along the path. It is not a physical velocity.
```
