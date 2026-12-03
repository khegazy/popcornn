(paths)=
# Paths

The path representations popcornn offers, what their settings do, and why
the default network's settings matter for the convergence threshold. Read
it when you consider changing {confval}`initialization_params.path_params`
or when you need $\sigma_{\min}$ for a threshold of your own.

A {term}`path` is a smooth curve of {term}`configurations <configuration>`
$x(t)$ from the reactant to the product. The {term}`path parameter` `t`
runs from 0 at the reactant to 1 at the product; it labels points along the
path and is not physical time. A *path representation* is the formula that
computes $x(t)$ from a set of {term}`trainable parameters` $\theta$. Every
representation in popcornn satisfies $x(0) = $ reactant and
$x(1) = $ product exactly, whatever the values of $\theta$, so the
optimization changes only the part of the path between them. (For periodic
systems the configurations popcornn returns, the endpoints included, are
wrapped into the cell, so they can differ from your input by whole cell
vectors; see {ref}`periodic-cells-and-unwrapping`.)

You choose a representation with {confval}`initialization_params.path_params`.
Its {confval}`path_params.name` is required: there is no default, and
leaving it out raises `ValueError`. The other keys are the arguments of
the representation's class.

```yaml
initialization_params:
  path_params:
    name: mlp
    width: 128
    depth: 2
    activation: gelu
```

(available-representations)=
## Available representations

| `name` | Class | Trainable | Use it for |
| --- | --- | --- | --- |
| `mlp` | {class}`~popcornn.paths.MLPpath` | yes | Every run. It is the representation of the shipped examples and of the {ref}`convergence recipe <convergence>`. |
| `linear` | {class}`~popcornn.paths.LinearPath` | no | Evaluating the straight line between reactant and product. It cannot be optimized. |
| `soft_one_hot`, `planted_softmax` | {class}`~popcornn.paths.SoftOneHotPath`, {class}`~popcornn.paths.PlantedSoftmaxPath` | yes | Experiments that compare representations. |

(linear)=
### `linear`

The straight line between the reactant $x_0$ and the product $x_1$:

$$x(t) = x_0 + t\,(x_1 - x_0).$$

It has no trainable parameters, so there is nothing to optimize: calling
`optimize_path` on it, or giving it intermediate images to fit, fails with
`ValueError: optimizer got an empty parameter list`. Its uses are as the
base that the other representations add their learned correction to, and
as a reference for the energy along the straight line:

```python
import torch
from popcornn.paths import get_path
from popcornn.potentials import get_potential
from popcornn.tools import process_images

cpu, dtype = torch.device("cpu"), torch.float64
images = process_images([[-0.558, 1.442], [0.623, 0.028]], device=cpu, dtype=dtype)
line = get_path("linear", images=images, device=cpu, dtype=dtype)
line.set_potential(
    get_potential("muller_brown", images=images, device=cpu, dtype=dtype)
)
# t must require gradients: the analytic potentials compute forces by
# autograd, and a path without parameters gives positions that do not.
t = torch.linspace(0, 1, 11, dtype=dtype, requires_grad=True)
energies = line(t, return_energies=True).energies  # shape [11, 1]
```

(mlp-default)=
### `mlp`

The straight line plus a learned correction from a small
{term}`neural network` (a multi-layer perceptron, MLP)
$\Delta(t'; \theta)$ with one input and `D` outputs. This is Eq. 2 of
Hegazy et al., 2026, [arXiv:2611.22272](https://arxiv.org/abs/2611.22272),
$x(t) = x_0 + t\,(x_1 - x_0) + t\,(1 - t)\,f_\theta(t)$, except that
popcornn feeds the network $t' = 2t - 1$ instead of $t$ (popcornn's own
choice, explained below):

$$x(t) = \underbrace{x_0 + t\,(x_1 - x_0)}_{\text{straight line}}
       + \underbrace{(1 - t)\, t \cdot \Delta(2t - 1;\, \theta)}_{\text{learned correction}}.$$

Two choices keep this path well behaved:

- The factor $(1 - t)\,t$ is zero at $t = 0$ and $t = 1$, so the path starts
  at the reactant and ends at the product whatever the network outputs.
- The network's input is $t' = 2t - 1$, which runs from $-1$ to $1$ and is
  zero at the middle of the path. At $t = 1/2$ each first-layer unit then
  sees only its bias, which makes the calibration below independent of the
  system.

Coordinates of {term}`fixed atoms` get no correction, so they follow the
straight line. At the start, the network's random weights (set by the
{confval}`initialization_params.seed`) give the path a random bend.

The keys are `width` (units per hidden layer), `depth` (number of linear
layers; `depth: 2` is one hidden layer: `Linear(1, width)`, the activation,
`Linear(width, D)`), `activation` (the name of an elementwise activation in
`torch.nn`, such as `gelu`, `tanh`, `silu` or `elu`, case-insensitive;
another name raises `ValueError`, which lists the names) and `kappa`; see
{class}`~popcornn.paths.MLPpath` for their defaults.

- **The defaults are calibrated together**, so that $\sigma_{\min} \approx 1$
  at the middle of the path (see {ref}`sigma-min-calibration`). The
  convergence `threshold` of the recipe assumes all four defaults. Changing
  any of them changes $\sigma_{\min}$, so compute it for your settings and
  rederive `threshold` (see {ref}`sigma-min-other-settings`).
- **`kappa`** sharpens the activation: a value other than 1 narrows the
  range of inputs over which the activation bends, by a factor `1/kappa`,
  so the path can form sharper features. In the developers' tests,
  `kappa: 10` with GELU helped on reactions where the default stalled, and
  `kappa` of 100 or more made the optimization unstable (this is the
  developers' experience, not a published result).
- **`activation: softmax`** (which needs `depth: 2`) is a special case: the
  hidden layer becomes $\mathrm{softmax}(-\kappa z^2)$ over the units, a set
  of bumps along the path.

### Experimental representations

These two share the form of `mlp`: the straight line plus $(1 - t)\,t$
times a learned correction, with fixed atoms following the straight line.
They differ in the hidden layer, which in both is a set of *bumps*: hidden
units that are each active mainly on their own stretch of the path and
whose values sum to 1 at every `t`. Their docstrings say to use `mlp`
unless you are comparing representations, and the convergence recipe is
calibrated for `mlp` only. `mlp` with `activation: softmax` and `depth: 2`
also has a hidden layer of bumps.

- **`soft_one_hot`** uses Gaussian bumps in $z = 2t - 1$ with trainable
  centers $c_i$ and a shared trainable width, normalized to sum to 1. The
  centers start evenly spaced from $-1$ to $1$. Keys: `n`, the number of
  bumps (at least 2), and `k`, the starting width of each bump in units of
  the spacing between centers.
- **`planted_softmax`** uses a softmax over `width` linear units,
  $\mathrm{softmax}\big(\kappa\,(w z + b)\big)$, whose weights start
  arranged so that each unit is the largest on its own evenly spaced
  interval of the path. With PyTorch's default random start, most units of
  such a layer are never the largest anywhere. Keys: `width` and `kappa`.

(sigma-min-calibration)=
## $\sigma_{\min}$ calibration (why `width: 128`)

The {ref}`convergence recipe <convergence>` turns a target for the norm of
the force at the transition state (over all coordinates, or over the free
atoms when some are fixed; see {ref}`force-norm`) into a `threshold` on the
{term}`gradient norm`. The conversion goes through $\sigma_{\min}$, the
smallest singular value of the path's Jacobian
$J = \partial x(t)/\partial\theta$ at the middle of the path, $t = 1/2$.
$J$ is a `D` × `P` matrix, where `P` is the number of trainable parameters.
The singular values of $J$ are the factors by which it stretches a change
of the parameters, direction by direction, into a change of the
configuration; the smallest, $\sigma_{\min}$, measures how little the path
can move for a unit change of the parameters, in the least responsive
direction. The recipe assumes $\sigma_{\min} \approx 1$ (see
{ref}`derivation`).

For the `mlp` path with its defaults, $\sigma_{\min}$ at the start of a
run, in the default `float32` precision with `seed=0`, is:

| System | `D` | `P` | $\sigma_{\min}$ at $t = 1/2$ |
| --- | ---:| ---:| ---:|
| Müller–Brown | 2 | 514 | 0.905 |
| LJ-13 (`examples/configs/lj13.xyz`) | 39 | 5,287 | 0.902 |
| gg3 (`examples/configs/gg3.xyz`) | 39 | 5,287 | 0.902 |

With other seeds it varies: over seeds 0 to 9 (in `float64`) it ranged
from 0.84 to 1.00 for both Müller–Brown and LJ-13. The paper's estimate is
0.93 (Hegazy et al., 2026, Supplementary Note A, Eq. A28).

Why it barely depends on the system (popcornn's own derivation): at
$t = 1/2$ the factor $(1 - t)\,t$ is $1/4$ and the network's input is 0, so
the hidden layer's values are $h = \mathrm{GELU}(b_1)$, which depend only
on the first-layer biases $b_1$; the first-layer weights multiply an input
of 0 and drop out. Differentiating $x = x_\text{line} + \tfrac14 (W_2 h + b_2)$
with respect to the output weights $W_2$, the output biases $b_2$ and $b_1$
gives

$$J J^\top = \tfrac{1}{16}\Big[\big(\lVert h \rVert^2 + 1\big)\, I_D
+ W_2\, \mathrm{diag}\big(\mathrm{GELU}'(b_1)^2\big)\, W_2^\top\Big],
\tag{1}$$

where $I_D$ is the `D` × `D` identity. The last term is positive
semidefinite and small, so

$$\sigma_{\min} \;\ge\; \tfrac14 \sqrt{\lVert h \rVert^2 + 1}
\;\approx\; \tfrac14 \sqrt{W\, \mathbb{E}\big[\mathrm{GELU}^2(b)\big] + 1},
\tag{2}$$

where $W$ is `width` and $b$ is uniform on $[-1, 1]$, PyTorch's default
range for the biases of a layer with one input. A Monte Carlo estimate
gives $\mathbb{E}[\mathrm{GELU}^2(b)] \approx 0.109$, so for $W = 128$ the
right-hand side is about 0.97; for the `seed=0` network above it is 0.901,
within 0.5% of the measured values. The paper's Eq. A25 (Supplementary
Note A) is the same estimate without the "+1". Nothing in Eq. (2) depends
on `D` or on the chemistry, which is why the recipe can use the same
$\sigma_{\min} \approx 1$ for every system. This is the value at $t = 1/2$
at the start of a run; at a TS elsewhere on the path, and after the network
has been trained, $\sigma_{\min}$ can be different. A value below 1 makes
the recipe's bound on the TS force looser than its target, since the bound
is `threshold` divided by $2\sigma_{\min}$ (see {ref}`choosing-threshold`).
Changing `width` scales $\sigma_{\min}$ by about $\sqrt{W/128}$, and the
`threshold` must then be rederived.

**With fixed atoms.** The path gives the coordinates of {term}`fixed atoms`
no correction, so their rows of $J$ are zero, and $\sigma_{\min}$ over all
`D` coordinates is exactly 0. What the recipe needs is $J$ restricted to
the free coordinates: Eq. (1) holds for it with $I_D$ replaced by the
identity on the free coordinates, so Eq. (2) and the value near 0.9 still
apply. On a 2 × 2 × 3 Pt(111) slab with an O atom (`D` = 39, `P` = 5,287,
bottom layer of 4 atoms fixed, `float32`, `seed=0`), $\sigma_{\min}$ at
$t = 1/2$ is 0 over all coordinates and 0.902 over the free ones. For the
same reason the gradient that `threshold` tests depends only on the forces
on the free atoms: with fixed atoms, the `threshold` bounds the force norm
over the free atoms, not the `force` column, which includes the fixed
atoms. See {ref}`force-norm` for the number to compare with your target.

(sigma-min-other-settings)=
### Settings other than the defaults

Eq. (2) and the values above assume `depth: 2`, `activation: gelu` and
`kappa: 1`, besides `width: 128`. Eq. (2) does not cover another `depth`,
and the activation and `kappa` change $\sigma_{\min}$ in ways that are
easiest to measure, in some cases by a factor of 3 or more. The developers
measured, with the snippet below (Müller–Brown images, `float32`,
`seed=0`, $t = 1/2$, a newly initialized path):

| `path_params` (besides `name: mlp`) | $\sigma_{\min}$ | `threshold` from {ref}`Eq. (2) of Convergence <choosing-threshold>` at $F_2^{\text{target}} = 0.05$ |
| --- | ---: | ---: |
| none (the defaults) | 0.90 | 0.090 |
| `width: 64` | 0.71 | 0.071 |
| `kappa: 10` | 1.10 | 0.110 |
| `activation: tanh` | 1.37 | 0.137 |
| `activation: silu` | 0.86 | 0.086 |
| `depth: 3` | 0.46 | 0.046 |
| `activation: softmax`, `kappa: 10` | 0.25 | 0.025 |
| `width: 16`, `depth: 4` (as in `examples/configs/loss_example.yaml`) | 0.28 | 0.028 |

Over seeds 0 to 4, `depth: 3` gave 0.42 to 0.48. A $\sigma_{\min}$ below 1
makes the shipped `threshold: 0.1` a looser bound on the TS force than its
target: with `depth: 3`, `threshold: 0.1` bounds the force norm only by
$0.1 / (2 \cdot 0.46) \approx 0.11$, about twice the target of 0.05. A
value above 1 makes it stricter than needed.

To set `threshold` for your own path settings:

1. **Measure $\sigma_{\min}$** of a newly built path, at the midpoint
   $t = 1/2$, with your images and `path_params`:

   ```python
   import torch
   from torch.func import functional_call, jacrev

   from popcornn import Popcornn

   mep = Popcornn(
       images=[[-0.558, 1.442], [0.623, 0.028]],  # your images
       path_params={"name": "mlp", "depth": 3},  # your path_params
       device="cpu",
       quiet=True,
   )
   path = mep.path
   params = {name: p for name, p in path.named_parameters() if p.requires_grad}
   t = torch.tensor([[0.5]], dtype=mep.dtype, device=mep.device)  # the midpoint
   jac = jacrev(lambda p: functional_call(path, p, (t,)).positions[0])(params)
   J = torch.cat([j.reshape(j.shape[0], -1) for j in jac.values()], dim=1)  # [D, P]
   J = J[J.abs().sum(dim=1) > 0]  # leave out fixed atoms, whose rows are zero
   sigma_min = torch.linalg.svdvals(J.double()).min().item()
   print(f"sigma_min = {sigma_min:.2f}, threshold = {2 * sigma_min * 0.05:.3f}")
   ```

   This prints `sigma_min = 0.46, threshold = 0.046`. `J` is the path
   Jacobian $\partial x(1/2)/\partial\theta$, computed with
   `torch.func.jacrev` (PyTorch's function that differentiates every output
   with respect to every parameter); `svdvals` gives its singular values.
   With the LJ-13 images (`examples/configs/lj13.xyz`) and the default
   network it gives 0.90, the value of the table above, also with two atoms
   fixed. Replace the images with yours (for example
   `read("my_reaction.xyz", index=":")` from `ase.io`).
2. **Set `threshold`** $= 2\,\sigma_{\min}\,F_2^{\text{target}}$, which the
   last line prints for $F_2^{\text{target}} = 0.05$.
3. **Allow for the spread.** The value depends on the seed, is smaller at a
   TS away from the midpoint, and can change as the network trains (see
   {ref}`choosing-threshold`). Use a somewhat smaller $\sigma_{\min}$ for a
   strict bound, and check the `force` column at the end of the stage.

## Your own representation

{ref}`adding-your-own-path-representation` shows how to write a path class
and select it by name.
