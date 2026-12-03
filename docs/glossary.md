# Glossary

The words these docs and popcornn's docstrings use, one short definition
each. Every term has its own anchor, so a page can link to it as
`glossary.md#<anchor>`. Terms are in alphabetical order.

## Adaptive quadrature {#adaptive-quadrature}

[Quadrature](#quadrature) that chooses its evaluation points as it goes:
it estimates its own error on each piece of the integration range and
splits the pieces where the error is too large, so more points land where
the [integrand](#integrand) changes quickly. Popcornn uses the
[padaquad](https://github.com/khegazy/padaquad) package, by default with a
7-point Gauss–Kronrod rule (`method: gk7`: on each piece, the integrand
is evaluated at 7 fixed points, and comparing the 7-point estimate with
the 3-point Gauss estimate from 3 of the same points gives the error);
`rtol` and `atol` in `integrator_params` set the accepted error
(see [Convergence](convergence.md)).

## Autograd {#autograd}

PyTorch's automatic differentiation: it computes exact derivatives of any
quantity built from PyTorch operations. Popcornn uses it for the path's
[velocity](#velocity), for forces of potentials that only compute an
energy ($F = -\partial E / \partial x$), and for the
[gradient](#gradient) of the [loss](#loss).

## Barrier {#barrier}

The energy of the [transition state](#transition-state) minus the energy
of the reactant, $E_\text{TS} - E_\text{reactant}$, in the potential's
energy units (eV for most atomistic potentials; see
[Units](structures.md#units)). Popcornn reports it in the `barrier` column of the progress
table. It is always positive, because popcornn only reports a TS that is
higher than both the reactant and the product.

It is a difference of potential energies on the chosen potential, with no
zero-point, thermal or entropy corrections, measured from the reactant
structure you gave (see
[endpoints must be minima](structures.md#endpoints-must-be-minima)) to an
unrefined TS. It is therefore not directly comparable with a measured
activation energy or a free energy of activation; see
[what the barrier is](concepts.md#what-the-barrier-is).

## Configuration {#configuration}

The positions of all atoms at one point on the [path](#path): a vector of
`D` numbers (see [tensor shapes](#tensor-shapes)), in Å. For a
two-dimensional analytic potential it is a point $(x, y)$. Not to be
confused with the YAML *configuration file* that sets up a run, which
these docs call a config (see [Configuration reference](configuration.md)).

## Convergence threshold and patience {#convergence-threshold}

The stopping rule of a [stage](#stage). After each
[iteration](#iteration), popcornn computes the [gradient norm](#gradient-norm)
of the [path integral](#path-integral) (starting at iteration
`start_threshold_after`; by default, as soon as every scheduled loss
weight and envelope parameter has stopped changing). The stage ends
early once that
norm has been below `threshold` for `patience` consecutive iterations
(default 1); otherwise it runs `num_optimizer_iterations` iterations.
Without a `threshold` it always runs them all. `threshold` is a bound on
a gradient with respect to the path network's parameters, not a force; for
the `pvre` integrand it is set from the force you accept at the TS (see
[force norm and fmax](#force-norm)). See [Convergence](convergence.md) for
how to choose the threshold, and for how much the gradient norm that the
check reads can fluctuate.

## Device and precision {#device}

The *device* is where the computation runs: `"cpu"` or `"cuda"` (an
NVIDIA GPU). The *precision* (`dtype`) is the floating-point format:
`"float32"` (popcornn's default, about 7 significant digits) or
`"float64"` (about 16 digits, slower and twice the memory).

## Fixed atoms {#fixed-atoms}

Atoms held by ASE's `FixAtoms` constraint in the input images. The
neural-network paths give their coordinates no learned correction, so they
move on the straight line between their reactant and product positions,
and stay put when those are the same. See
[Input structures](structures.md#fixed-atoms).

## Force norm and fmax {#force-norm}

Two ways to turn the force on all atoms into one number:

- The *force norm*, $\lVert \mathbf{F} \rVert_2 =
  \big(\sum_{j=1}^{D} F_j^2\big)^{1/2}$, the Euclidean norm over all `D`
  coordinates, that is, over all atoms together ([fixed atoms](#fixed-atoms)
  included).
- *fmax*, the largest force on any one atom, $\max_i \lVert
  \mathbf{F}_i \rVert$, where $\mathbf{F}_i$ is the three-component force
  on atom $i$. ASE's optimizers, NEB codes and Sella use fmax as their
  convergence criterion.

The two obey $\text{fmax} \le \lVert \mathbf{F} \rVert_2 \le
\sqrt{n_\text{atoms}}\; \text{fmax}$. Popcornn's force target
$F_2^{\text{target}}$ (0.05 eV/Å in the recommended recipe of
[Convergence](convergence.md)) is a force norm, so it is stricter than
fmax = 0.05 eV/Å: for 13 atoms, the norm can be up to $\sqrt{13} \approx
3.6$ times fmax.

Which popcornn output is which:

- Force norm: the `force` column of the progress table, `ts_force_norm` in
  the stage-end line and the metrics file, and `ts_force_norm` in
  `BasePath.ts_metrics()`.
- fmax: the path's `ts_force_mag` attribute after a TS search
  (`mep.path.ts_force_mag`), which no table column shows. For the
  two-dimensional analytic potentials, which have no atoms, it is the norm
  of the whole force instead.
- Neither: `threshold` and the `grad` column are a
  [gradient norm](#gradient-norm), a gradient with respect to the path
  network's parameters, not a force.

**With [fixed atoms](#fixed-atoms)** the numbers above disagree. The
`force` column, `ts_force_norm` and `ts_force_mag` include the forces on
the fixed atoms. The `threshold`, however, bounds the force on the free
atoms only, because the path never moves the fixed atoms and the
gradient therefore does not depend on their forces (see
[Paths](paths.md#sigma_min-calibration-why-width128)). The structure that
`get_ts()` returns carries the `FixAtoms` constraint, so its
`get_forces()` returns zero for the fixed atoms, as ASE optimizers, NEB
and Sella do. Compare your target with the number computed from
`get_ts()`:

```python
import numpy as np

forces = mep.get_ts().get_forces()  # fixed atoms zeroed
force_norm_free = np.linalg.norm(forces)  # compare with F2_target
fmax = np.linalg.norm(forces, axis=1).max()  # compare with an NEB or Sella fmax
```

Without fixed atoms, `force_norm_free` equals `ts_force_norm` and `fmax`
equals `ts_force_mag`.

## Geodesic interpolation {#geodesic-interpolation}

A way to build a first guess of a reaction path that avoids atoms passing
through each other (Zhu et al., 2019,
[doi:10.1063/1.5090303](https://doi.org/10.1063/1.5090303)). Popcornn does
it with the `repel` potential and the `geodesic` integrand, usually as a
first [stage](#stage); see
[why a separate repel pre-step](potentials.md#why-a-separate-repel-pre-step).

## Gradient {#gradient}

The vector of derivatives of the [loss](#loss) with respect to every
[trainable parameter](#trainable-parameters) of the path. The
[optimizer](#optimizer) moves the parameters against it to lower the loss.
Not to be confused with the energy gradient (minus the force) with
respect to the atomic positions.

## Gradient norm {#gradient-norm}

The length of the [gradient](#gradient), shown in the `grad` column of
the progress table: the Euclidean (L2) norm by default, or the largest
entry with `integrator_params.norm: max`. It is not a force (see
[force norm and fmax](#force-norm)). Popcornn's
[convergence threshold](#convergence-threshold) is a threshold on it. The
exact gradient goes to zero as the path approaches the optimum, but popcornn
computes it by [adaptive quadrature](#adaptive-quadrature), so the number in
the `grad` column carries the integration error. With the recommended
`rtol: 1.0` that error can be as large as the gradient itself near
convergence, so the column fluctuates from one iteration to the next instead
of falling smoothly; see [Convergence](convergence.md).

## Huber and pseudo-Huber loss {#huber-loss}

Functions that are quadratic for small values and grow only linearly for
large ones, so that a few large values do not dominate a sum. Popcornn's
`pvre_huber` and `pvre_pseudo_huber` integrands apply them to the
[pVRE](#pvre) quantity $v \cdot F$; the pseudo-Huber form is smooth
everywhere. See [Loss functions](loss-functions.md).

## Images {#images}

The input structures: the reactant first, the product last, and optional
intermediate structures between them. All images must have the same atoms
in the same order. See [Input structures](structures.md).

## Integrand {#integrand}

The quantity evaluated at each point of the [path](#path) whose integral
over the [path parameter](#path-parameter) `t` is the [loss](#loss), for
example `pvre`, $|v \cdot F|$. Popcornn has built-in integrands (see
[Loss functions](loss-functions.md)) and lets you register your own (see
[Custom integrands](custom-integrands.md)).

## Integration envelope {#envelope}

An optional weight $w(t)$ on the [path integral](#path-integral) that
changes along the path, so that some parts of the path count more than
others in the [loss](#loss). The built-in envelopes weight the ends of the
path more than its middle, and their strength can be scheduled down to
zero during a stage. See [Advanced](advanced.md#integration-envelope).

## Iteration {#iteration}

One step of the [optimizer](#optimizer): integrate the
[gradient](#gradient) of the [loss](#loss) along the path once, then
update the path's [trainable parameters](#trainable-parameters) once. A
[stage](#stage) runs at most `num_optimizer_iterations` of them.

## Learning rate {#learning-rate}

The step size of the [optimizer](#optimizer): how far the
[trainable parameters](#trainable-parameters) move in one
[iteration](#iteration). Set with `lr` in `optimizer_params.optimizer`.
Too large a value makes the optimization unstable; too small a value makes
it slow.

## Loss {#loss}

The single number the [optimizer](#optimizer) lowers. In popcornn it is
the [path integral](#path-integral) of the weighted sum of the
[loss terms](#loss-term), plus the optional [TS loss](#ts-loss) and
[TS region loss](#ts-region).

## Loss term {#loss-term}

One [integrand](#integrand) with its weight (its scale) in the
[loss](#loss). A stage lists its terms with `path_integrand_names` and
weights them with `path_integrand_scales`.

## Minimum-energy path (MEP) {#mep}

A steepest-descent path: from a first-order [saddle point](#saddle-point),
it follows the force downhill to a minimum on each side, so the force has
no component perpendicular to it. The same reactant and product can be
joined by several MEPs through different saddle points, so an MEP need not
go over the lowest saddle; the reaction of interest is usually the route
with the lowest barrier. Popcornn's `pvre` path is not an MEP (see
[pVRE](#pvre)); an intrinsic reaction coordinate (IRC) calculation from
the refined TS gives one. See [Concepts](concepts.md).

## Minimum-image convention {#minimum-image-convention}

In a periodic cell, the rule that the displacement between two atoms is
taken to the nearest periodic copy of the second atom. Popcornn uses it,
through `ase.geometry.find_mic`, to [unwrap](#unwrapping) periodic images.
The `lennard_jones` and `repel` potentials and the fit through
intermediate images use a simpler rule, which shifts the displacement
into the range from −0.5 to 0.5 cell vectors along each periodic
direction; that finds the nearest copy for pairs closer than half the
cell's smallest face-to-face width, but not always for pairs farther
apart in a skewed cell (see
[what the potentials do with the cell](structures.md#potentials-and-the-cell)).

## MLIP {#mlip}

A machine-learned interatomic potential: a [neural network](#neural-network)
trained on quantum-chemistry data that predicts energies and forces from
atomic positions, much faster than the calculations it was trained on.
Examples are UMA, MACE and Orb; see
[Potentials](potentials.md#machine-learned-interatomic-potentials).

## Neural network and MLP {#neural-network}

A function built from layers, each a linear map followed by a simple
nonlinear function (the *activation*, such as GELU or tanh), whose
coefficients are [trainable parameters](#trainable-parameters). A
multi-layer perceptron (MLP) is the simplest kind, a chain of such
layers. Popcornn's `mlp` path uses a small MLP with one input, `t`, and
`D` outputs; see [Paths](paths.md).

## Optimizer {#optimizer}

The algorithm that updates the [trainable parameters](#trainable-parameters)
from the [gradient](#gradient), one [iteration](#iteration) at a time.
Any class of `torch.optim` can be named in `optimizer_params.optimizer`;
the examples use Adam, a gradient-descent method that adapts the step of
each parameter to the size of its recent gradients.

## Out-of-memory error (OOM) {#oom}

The error raised when a computation needs more GPU memory than is free.
See [Memory & OOM](memory-and-oom.md).

## Path {#path}

The continuous curve of [configurations](#configuration) from the reactant
to the product that popcornn optimizes, written $x(t)$. Its shape is set
by [trainable parameters](#trainable-parameters); see [Paths](paths.md).

## Path integral {#path-integral}

The integral of the [integrands](#integrand) along the path,
$\int_0^1 \ell\big(x(t)\big)\,dt$. It is the main part of the
[loss](#loss). Popcornn computes it by [adaptive quadrature](#adaptive-quadrature).

## Path parameter `t` {#path-parameter}

The number from 0 (reactant) to 1 (product) that labels points along the
path. It is not physical time, and equal steps in `t` are not equal
distances along the path. The code calls it `time`.

## Peak {#peak}

A local maximum of the energy along the path, found by the
[TS search](advanced.md#how-the-ts-is-found). The `peaks` column of the
progress table counts them; the highest one, if it is higher than both
endpoints, is the [transition state](#transition-state).

## Periodic boundary conditions (PBC) {#pbc}

The convention that a crystal or surface model repeats its cell in space,
so an atom leaving one side of the cell re-enters on the other. Popcornn
reads the cell and the PBC flags from the `ase.Atoms` images; see
[Input structures](structures.md#periodic-cells-and-unwrapping).

## Potential {#potential}

The energy model: given configurations, it returns energies and usually
forces. It is either an analytic function or an [MLIP](#mlip). See
[Potentials](potentials.md).

## Potential energy surface (PES) {#pes}

The energy as a function of all atomic coordinates. Minima are stable
structures; first-order saddle points are transition states. See
[Concepts](concepts.md).

## pVRE and VRE {#pvre}

The *projected variational reaction energy* integrand, $|v \cdot F|$, where
$v = dx/dt$ is the path's [velocity](#velocity) and $F$ the force. Since
$v \cdot F = -dE/dt$, its integral is the sum of all climbs and descents
in energy along the path. For every path that rises steadily to its
highest point and falls steadily after it, the integral is
$2E_\text{TS} - E_\text{reactant} - E_\text{product}$, so it is smallest
for paths over the lowest saddle but does not choose among them: the
converged path is determined only near the TS and is not an
[MEP](#mep). The *variational reaction energy* (VRE) integrand is
$\lVert F \rVert \lVert v \rVert$; minimizing its integral gives an
[MEP](#mep). VRE is due to Crehuet and Bofill, 2005, *J. Chem. Phys.* 122,
234105, [doi:10.1063/1.1927521](https://doi.org/10.1063/1.1927521), and
pVRE to Birkholz and Schlegel, 2015, *J. Chem. Phys.* 143, 244101,
[doi:10.1063/1.4937764](https://doi.org/10.1063/1.4937764). Popcornn
uses them as path-integral losses for a neural-network path, in the form of
Hegazy et al., 2026, [arXiv:2611.22272](https://arxiv.org/abs/2611.22272),
Sec. 2.1, Eqs. 3 and 4. See [Loss functions](loss-functions.md).

## Quadrature {#quadrature}

Numerical integration: approximating an integral by a weighted sum of the
integrand's values at chosen points. See also
[adaptive quadrature](#adaptive-quadrature).

## Saddle point {#saddle-point}

A stationary point of the [PES](#pes) that is a maximum along one
direction and a minimum along all others. The transition state of a
reaction is a saddle point.

## Scheduler {#scheduler}

A rule that changes a setting, such as the [learning rate](#learning-rate)
or the weight of a [loss term](#loss-term), at every
[iteration](#iteration) of a [stage](#stage), for example decaying it to
zero. See [Advanced](advanced.md#schedulers).

## Seed {#seed}

The starting value of PyTorch's random number generator. It fixes the
path network's starting weights and the integrator's random starting
points, so the same seed on the same machine and software usually gives
the same run (some GPU operations are not exactly reproducible).
`Popcornn(seed=0)` is the default.

## Stage {#stage}

One dict of settings passed to `Popcornn.optimize_path`: a
[potential](#potential), [loss terms](#loss-term), an
[optimizer](#optimizer) and a stopping rule. A run is one or more stages,
run in order; each starts from the path the previous one left. See
[Multi-stage optimization](advanced.md#multi-stage-optimization).

## Tensor shapes {#tensor-shapes}

Docstrings give array shapes with these letters:

- `N`: the number of points along the path evaluated at once.
- `D`: the number of coordinates of one [configuration](#configuration):
  `3 * n_atoms` for atoms (positions are flattened), 2 for the
  two-dimensional analytic potentials.
- `K`: the number of terms a potential splits its energy into
  (`energies_decomposed`): one per atom pair for `lennard_jones`, `morse`,
  `harmonic` and `repel`, and one per coordinate for `schwefel`. The
  other potentials do not split their energy, and asking them for
  `energies_decomposed` raises `ValueError`.
- `n_atoms`, `n_images`: the number of atoms and of [images](#images).
- `B`, `C`: the two leading dimensions of a three-dimensional batch of
  `t` values, `[B, C, 1]`, which a path also accepts. The integrator
  does not use this form: it passes `t` as `[N, 1]`.

## Trainable parameters {#trainable-parameters}

The numbers that define the shape of the [path](#path), written $\theta$:
the weights and biases of its [neural network](#neural-network). The
[optimizer](#optimizer) changes them; the reactant and product never
change.

## Transition state (TS) {#transition-state}

In popcornn's output, the highest energy [peak](#peak) on the path
strictly between the reactant and the product, provided it is higher than
both. A path without such a peak has no TS. It approximates the
[saddle point](#saddle-point) of the reaction; refine it with a
saddle-point optimizer before using its energy quantitatively (see
[Concepts](concepts.md#what-about-the-transition-state)).

## TS loss {#ts-loss}

An optional extra loss evaluated at the current [transition state](#transition-state)
only, for example its force magnitude (`F_mag`) or energy (`E`). Set with
`ts_time_loss` in `optimizer_params`; see
[Advanced](advanced.md#transition-state-losses).

## TS region loss {#ts-region}

An optional extra loss integrated over a window of the path around the
current [transition state](#transition-state). Set with `ts_region_loss`
in `optimizer_params`; see [Advanced](advanced.md#ts-region-loss).

## Unwrapping {#unwrapping}

For periodic images: moving each atom by whole cell vectors so that it
does not jump across the cell from one image to the next. See
[Input structures](structures.md#periodic-cells-and-unwrapping).

## Velocity {#velocity}

The derivative of the configuration with respect to the
[path parameter](#path-parameter), $v = dx/dt$, in Å per unit of `t`. It
points along the path. It is not a physical velocity.
