# How popcornn works

The background on the problem popcornn solves and on the idea behind it: a
reaction path written as a neural network and optimized by integrating a
loss along it. Read it before your first run on a real reaction, or when
you need to explain what the output means.

## Reactions, energy surfaces and barriers

A molecule's energy depends on where its atoms are. The energy as a
function of all atomic coordinates is the potential energy surface
({term}`PES`). A stable structure sits in a local minimum of the PES.

A chemical reaction takes the system from one minimum (the **reactant**)
to another (the **product**). Any path between them has to climb over an
energy ridge. The lowest point at which a path can cross that ridge is a
first-order {term}`saddle point`: a maximum along one direction and a
minimum along all others. That saddle point is the **transition state
(TS)**, and the energy difference between the TS and the reactant is the
**barrier height**. Together with the zero-point, thermal and entropy
contributions, which popcornn does not compute, it sets how fast the
reaction goes; see {ref}`what-the-barrier-is`.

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
smooth function: a small {term}`neural network` that maps the
{term}`path parameter` $t \in [0, 1]$ (a label along the path, not
physical time) to a {term}`configuration` $x(t)$, with $x(0)$ the reactant
and $x(1)$ the product. It then adjusts the network so that the path
crosses the lowest barrier it can find on the chosen {term}`potential`.

(why-use-a-neural-network-for-the-path)=
## Why a neural network for the path

Once the path is a differentiable function $x(t; \theta)$ of
{term}`trainable parameters` $\theta$:

1. **It can be evaluated at any $t$**, with no fixed set of images, so the
   integrator places its points where they are needed.
2. **Its velocity is exact.** The {term}`velocity`
   $\mathbf{v} = \mathrm{d}x/\mathrm{d}t$ is computed by {term}`autograd`,
   not by finite differences between neighboring images.
3. **A loss can be an integral over $t$** of a quantity evaluated at each
   point, the {term}`integrand`, for example a measure of how much the
   energy climbs and falls.
4. **The gradient of that loss** with respect to $\theta$ is computed
   exactly by autograd, through the path and the potential, in one pass,
   and an {term}`optimizer` such as Adam updates $\theta$.

Repeating steps 3 and 4 is the whole optimization. The integral is
computed by {term}`adaptive quadrature` (numerical integration that places
more evaluation points where the integrand changes quickly), from the
[padaquad](https://khegazy.github.io/padaquad/) package, so the potential
is evaluated densely near the barrier and sparsely elsewhere. See
{ref}`paths` for the network itself.

**The cost: second derivatives.** When the integrand contains the forces,
as `pvre` does, the gradient differentiates the forces, that is, it uses
second derivatives of the energy at every evaluation point of every
iteration (Hegazy et al., 2026, Sec. 2.1, the paragraph after Eq. 5). NEB
and the string method need only the forces. For a PyTorch model popcornn differentiates the forces again by {term}`autograd`, and an
iteration costs more time and memory than a force evaluation at the same
points (see {ref}`what-one-call-costs`). For any other ASE calculator it takes the derivative along the needed direction by a finite difference of two more force evaluations (see {ref}`your-own-ase-calculator`).

## Which loss

The integrand decides what kind of path the optimization prefers. The two
used most are:

- **Geodesic** (`geodesic`): with the soft-repulsive `repel` potential,
  its integral is the length of the path measured in scaled interatomic
  distances, so minimizing it gives {term}`geodesic interpolation`: a path
  on which atoms do not pass through each other. It is a cheap first
  stage, not a TS search.
- **Projected variational reaction energy** (`pvre`),
  $|\mathbf{v} \cdot \mathbf{F}|$, with $\mathbf{F}$ the force. Since
  $\mathbf{v} \cdot \mathbf{F} = -\mathrm{d}E/\mathrm{d}t$, its integral is
  the sum of every climb and descent in energy along the path. For a path
  that rises steadily to its highest point and falls steadily after it,
  that sum is $2E_\text{TS} - E_\text{reactant} - E_\text{product}$,
  whatever the path does elsewhere (Hegazy et al., 2026, Eq. 4, and
  Supplementary Note B). The loss is therefore smallest for paths over the
  lowest saddle, but it does not pick one of them: the path is pinned down
  only near the TS, and the converged path is **not an MEP**. The paper
  describes pVRE as "insensitive to structures along the rest of the path"
  (Sec. 2.1). To get the MEP, run an IRC from the refined TS (see
  {ref}`refine-the-ts`); the `vre` integrand targets the MEP instead. pVRE
  is due to Birkholz and Schlegel, 2015, *J. Chem. Phys.* 143, 244101,
  [doi:10.1063/1.4937764](https://doi.org/10.1063/1.4937764); popcornn uses
  it as the loss of a neural-network path, in the form of Hegazy et al.,
  2026, Sec. 2.1, Eq. 4. It is the integrand of the example configurations
  and of the recipe in {ref}`convergence`.

{ref}`loss-functions` lists every built-in integrand.

## What popcornn returns

At every iteration and at the end of each stage (unless the stage turns
{confval}`optimization_params.track_ts` off), popcornn scans the energy
along the path for {term}`peaks <peak>` strictly between the reactant and
the product, and takes the highest one as the TS if it is higher than both
endpoints ({ref}`how-the-ts-is-found`). An endpoint is never reported: a
path with no such peak has no TS. When the reactant and product are two
different minima of the potential, every path between them has such a
peak, since it must climb out of one and descend into the other, so a run
without a TS usually means that an endpoint is not relaxed on the stage's
potential, or that the last stage ran with `track_ts: false` (see
{ref}`when-there-is-no-ts`). A stage that converged can still have no TS.

This TS is a **good guess**, not a converged saddle point. Popcornn's job
is to give you that starting point cheaply; a saddle-point optimizer then
converges it, and an intrinsic reaction coordinate (IRC) calculation
checks that it connects your reactant and product; see
{ref}`refine-the-ts`. {ref}`output-structures` describes the structures popcornn
returns.

## Where to go next

- {doc}`structures` to prepare the reactant, product and intermediate
  images.
- {doc}`stages` for how a run is organized into stages.
- {doc}`losses`, {doc}`paths` and {doc}`potentials` for the three choices
  each run makes.
