# popcornn

**Pop**cornn (*Path Optimization with a Continuous Representation Neural
Network*) finds the path a chemical reaction takes between a known
reactant and a known product, and the transition state on it.

You give popcornn the reactant and product structures, relaxed on the
same [potential](glossary.md#potential) (an energy model) that it will
use (see [endpoints must be minima](structures.md#endpoints-must-be-minima)),
and the potential itself. It represents the
reaction path as one smooth curve, computed by a small neural network, and
adjusts the network until the path crosses the lowest energy barrier it can
find. Because the path is a differentiable function rather than a chain of
images, its energy can be evaluated wherever it is needed along the path,
and the whole path is optimized with PyTorch's gradient-based optimizers.
The method is described in Hegazy et al., 2026,
[arXiv:2611.22272](https://arxiv.org/abs/2611.22272).

## What popcornn is good for

- Finding a **transition state** when you have the reactant and product
  but no guess for the saddle point between them.
- **Reaction-path interpolation** that is better than a straight line:
  popcornn fits the path through any intermediate structures you provide,
  and a first stage with a repulsive potential bends the path so that
  atoms do not pass through each other.
- Working with **machine-learned interatomic potentials** (MACE, Orb,
  UMA, ...), which are fast enough to evaluate the many structures along a
  path.

Popcornn has no default loss: every stage names its integrands with
`path_integrand_names`. The `pvre` loss, which the examples and the
recommended recipe use, is built from the forces along the path, and
each iteration differentiates it with respect to the path's
parameters, so each iteration differentiates the forces themselves: it
needs second derivatives of the energy, where the nudged elastic band
(NEB) and the growing string method need only the forces (Hegazy et al.,
2026, [arXiv:2611.22272](https://arxiv.org/abs/2611.22272), Sec. 2.1, the
paragraph after Eq. 5). Two consequences:

- The potential must be a PyTorch model whose forces can themselves be
  differentiated, which is why popcornn runs on machine-learned
  potentials and not on a quantum-chemistry code.
- An iteration costs more time and memory than evaluating energies and
  forces at the same points; see [Memory & OOM](memory-and-oom.md).

## What popcornn is *not*

Popcornn targets the transition state directly; the converged path is
**not a minimum-energy path** (MEP). The `pvre` loss of the examples has
the same value, $2E_\text{TS} - E_\text{reactant} - E_\text{product}$,
for every path that rises steadily to its highest point and falls
steadily after it (Hegazy et al., 2026, Eq. 4), so away from the
transition state the path's shape is not determined by the loss; the
paper describes pVRE as "insensitive to structures along the rest of the
path" (Sec. 2.1). Do not read intermediates or a reaction coordinate off
the path. The reported transition state is not a converged saddle point
either. For quantitative results, refine it with a saddle-point optimizer
(for example [Sella](https://github.com/zadorlab/sella)) and run intrinsic
reaction coordinate (IRC) calculations from the refined saddle point;
[Concepts](concepts.md#what-about-the-transition-state) gives an outline.
The IRC gives the MEP through that saddle point (in mass-weighted
coordinates) and checks that it connects your reactant and product; the
paper recommends this route to the MEP (Sec. 1). The reported barrier is
a potential-energy difference on the chosen potential, without
zero-point, thermal or entropy corrections, so it is not directly
comparable with a measured activation energy (see
[what the barrier is](concepts.md#what-the-barrier-is)).

## How to read these docs

If you have never used popcornn:

1. [Getting started](getting-started.md): install it and run your first
   reaction.
2. [Concepts](concepts.md): reaction paths, transition states and how
   popcornn finds them. If you know NEB-type methods, read at least
   [What loss?](concepts.md#what-loss), which says what the converged
   path is.
3. [Input structures](structures.md): how to prepare the reactant,
   product and intermediate structures, and what popcornn returns.
4. [Configuration reference](configuration.md): every key of a config.
5. [Glossary](glossary.md): the terms these docs use, such as path
   parameter, integrand, stage and quadrature.

When a run does not do what you expect:

- [Convergence](convergence.md): choosing `threshold` and `patience`.
- [Memory & OOM](memory-and-oom.md): what to do when the GPU runs out of
  memory.

When you want more:

- [Potentials](potentials.md), [Paths](paths.md) and
  [Loss functions](loss-functions.md): what is built in, and how to add
  your own.
- [Custom integrands](custom-integrands.md): writing your own quantity to
  integrate along the path.
- [Advanced](advanced.md): multi-stage optimization, schedulers,
  integration envelopes and transition-state losses.
- [Derivation](derivation.md): the math behind the convergence recipe
  for the `pvre` loss, `threshold` ≈ 2 · σ_min · F2_target. Here
  F2_target is the force you accept at the transition state (the norm over
  all coordinates; see [force norm and fmax](glossary.md#force-norm)), and
  σ_min, a property of the path network that is close to 1 for the default
  path, converts it into a bound on the gradient that `threshold` tests.
- [Code reference](reference/popcornn.md): the API documentation,
  generated from the docstrings.
