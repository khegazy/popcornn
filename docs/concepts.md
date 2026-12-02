# Concepts

A one-page background on the problem popcornn solves and on how it is set
up. Terms in links are defined in the [Glossary](glossary.md).

## Reactions, energy surfaces, and barriers

A molecule's energy depends on where its atoms are. The energy as a
function of all atomic coordinates is the
[potential energy surface (PES)](glossary.md#pes). A stable structure sits
in a local minimum of the PES.

A chemical reaction takes the system from one minimum (the **reactant**)
to another (the **product**). Any path between them has to climb over an
energy ridge. The lowest point at which a path can cross that ridge is a
first-order [saddle point](glossary.md#saddle-point): a maximum along one
direction and a minimum along all others. That saddle point is the
**transition state (TS)**, and the energy difference between the TS and
the reactant is the **barrier height**, which controls how fast the
reaction goes.

A **minimum-energy path (MEP)** is a steepest-descent path: from a
first-order saddle point, it follows the force downhill to a minimum on
each side, so the force has no component perpendicular to it (Hegazy et
al., 2026, [arXiv:2611.22272](https://arxiv.org/abs/2611.22272), Sec. 1).
The same reactant and product can be joined by several MEPs through
different saddle points, or by a chain of MEPs through intermediate
minima; the shipped `wolfe_schlegel` surface, for example, has three
minima and three saddle points. An MEP therefore need not go over the
lowest saddle. The reaction of interest is usually the route with the
lowest barrier, and finding that barrier means finding its saddle point.

## Why this is hard

A system of $n$ atoms has $3n$ coordinates, so the PES lives in $3n$
dimensions. It cannot be mapped on a grid, and a saddle point cannot be
found by an ordinary minimizer, which goes downhill in every direction.
Two families of methods are common:

- **Chain-of-states methods**, such as the nudged elastic band (NEB) and
  the string method, represent the path as a chain of images and move
  each image with the component of the force perpendicular to the chain
  until the chain lies on the MEP. NEB adds spring forces along the chain
  to keep the images spaced; the string method instead redistributes the
  images along the chain after each step.
- **Surface-walking methods**, such as the dimer method, start from a
  guess near the TS and climb along the direction of negative curvature.
  They are fast, but need a good starting guess.

Popcornn takes a different route. It represents the whole path as one
smooth function: a small [neural network](glossary.md#neural-network) that
maps the [path parameter](glossary.md#path-parameter) $t \in [0, 1]$ (a
label along the path, not physical time) to a
[configuration](glossary.md#configuration) $x(t)$, with $x(0)$ the
reactant and $x(1)$ the product. It then adjusts the network so that the
path crosses the lowest barrier it can find on the chosen
[potential](glossary.md#potential).

## Why use a neural network for the path?

Once the path is a differentiable function $x(t; \theta)$ of
[trainable parameters](glossary.md#trainable-parameters) $\theta$:

1. Its energy and forces can be evaluated at any point along it, with no
   fixed set of images.
2. A [loss](glossary.md#loss) can be defined as an integral over $t$ of a
   quantity evaluated at each point, the [integrand](glossary.md#integrand),
   for example a measure of how much the energy climbs and falls.
3. The [gradient](glossary.md#gradient) of the loss with respect to
   $\theta$ is computed exactly by [autograd](glossary.md#autograd),
   through the path and the potential, and an
   [optimizer](glossary.md#optimizer) such as Adam updates $\theta$.
   When the integrand contains the forces, as `pvre` does, this gradient
   differentiates the forces, that is, it uses second derivatives of the
   energy at every evaluation point of every iteration (Hegazy et al.,
   2026, Sec. 2.1, the paragraph after Eq. 5). NEB and the string method
   need only the forces. The potential must therefore be a PyTorch model
   whose forces can be differentiated again, and an iteration costs more
   time and memory than a force evaluation at the same points (see
   [Memory & OOM](memory-and-oom.md)).

Repeating steps 2 and 3 is the whole optimization. The integral is
computed by [adaptive quadrature](glossary.md#adaptive-quadrature)
(numerical integration that places more evaluation points where the
integrand changes quickly), from the
[padaquad](https://github.com/khegazy/padaquad) package, so the
potential is evaluated densely near the barrier and sparsely elsewhere.
See [Paths](paths.md) for the network itself.

## What loss?

The integrand decides what kind of path the optimization prefers. The two
used most are:

- **Geodesic** (`geodesic`): with the soft-repulsive `repel` potential,
  its integral is the length of the path measured in scaled interatomic
  distances, so minimizing it gives
  [geodesic interpolation](glossary.md#geodesic-interpolation): a path on
  which atoms do not pass through each other. It is a cheap first stage,
  not a TS search.
- **Projected variational reaction energy** (`pvre`),
  $|\mathbf{v} \cdot \mathbf{F}|$, where $\mathbf{v} = dx/dt$ is the
  path's [velocity](glossary.md#velocity) and $\mathbf{F}$ the force.
  Since $\mathbf{v} \cdot \mathbf{F} = -dE/dt$, its integral is the sum
  of every climb and descent in energy along the path. For a path that
  rises steadily to its highest point and falls steadily after it, that
  sum is $2E_\text{TS} - E_\text{reactant} - E_\text{product}$, whatever
  the path does elsewhere (Hegazy et al., 2026, Eq. 4, and Supplementary
  Note B). The loss is therefore smallest for paths over the lowest
  saddle, but it does not pick one of them: the path is pinned down only
  near the TS, and the converged path is **not an MEP**. The paper
  describes pVRE as "insensitive to structures along the rest of the
  path" (Sec. 2.1). To get the MEP, run an IRC from the refined TS (see
  [below](#what-about-the-transition-state)); the `vre` integrand
  targets the MEP instead (see [Loss functions](loss-functions.md)).
  pVRE is due to Birkholz and
  Schlegel, 2015, *J. Chem. Phys.* 143, 244101,
  [doi:10.1063/1.4937764](https://doi.org/10.1063/1.4937764); popcornn
  uses it as the loss of a neural-network path, in the form of Hegazy et
  al., 2026, [arXiv:2611.22272](https://arxiv.org/abs/2611.22272), Sec. 2.1,
  Eq. 4. It is the integrand of the example configurations and of the recipe in
  [Convergence](convergence.md).

All the built-in integrands are listed in
[Loss functions](loss-functions.md).

## What about the transition state?

At every iteration and at the end of each stage (unless the stage sets
`track_ts: false`), popcornn scans the energy along the path for
[peaks](glossary.md#peak) strictly between the reactant and the product,
and takes the highest one as the TS, if it is higher than both the
reactant and the product (see
[how the TS is found](advanced.md#how-the-ts-is-found)). The YAML driver
writes it to `popcornn_ts.xyz`; in Python, `mep.get_ts()` returns it. An
endpoint is never reported: if the path has no peak higher than both
endpoints, for example in a reaction without a barrier, there is no TS,
`run.py` writes no `popcornn_ts.xyz`, and `get_ts()` raises
`ValueError`.

This TS is a **good guess**, not a converged saddle point. To get one:

1. Start from the popcornn TS.
2. Run a saddle-point optimizer (for example
   [Sella](https://github.com/zadorlab/sella)) to converge to the saddle
   point of the potential.
3. Run intrinsic reaction coordinate (IRC) calculations forward and
   backward from the saddle point, to check that it connects your
   reactant and product.

Popcornn's job is to give you that starting point cheaply.

## Where to go next

- [Input structures](structures.md) for how to prepare the reactant,
  product and intermediate images.
- [Loss functions](loss-functions.md) for the integrands popcornn can
  use.
- [Paths](paths.md) for the neural-network path and its settings.
- [Potentials](potentials.md) for the energy models popcornn can use.
