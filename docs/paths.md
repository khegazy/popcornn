# Paths

A [*path*](glossary.md#path) in popcornn is a smooth curve of
[configurations](glossary.md#configuration) $x(t)$ from the reactant to the
product. The [path parameter](glossary.md#path-parameter) `t` runs from 0
at the reactant to 1 at the product; it labels points along the path and
is not physical time. A *path representation* is the formula that computes
$x(t)$ from a set of [trainable parameters](glossary.md#trainable-parameters)
$\theta$. Every representation in popcornn satisfies $x(0) = $ reactant and
$x(1) = $ product exactly, whatever the values of $\theta$, so the
optimization changes only the part of the path between them. (For
periodic systems the configurations popcornn returns, the endpoints
included, are wrapped into the cell, so they can differ from your input
by whole cell vectors; see
[Input structures](structures.md#periodic-cells-and-unwrapping).)

You choose a representation with `path_params` in `initialization_params`
(the `path_params` argument of `Popcornn`). Its `name` is required: there is
no default, and leaving it out raises `TypeError`. The other keys are the
representation's own settings.

```yaml
initialization_params:
  path_params:
    name: mlp
    width: 128
    depth: 2
    activation: gelu
```

## Available representations

| `name` | Trainable | Use it for |
| --- | --- | --- |
| `mlp` | yes | Every run. It is the representation of the shipped examples and of the [convergence recipe](convergence.md). |
| `linear` | no | Evaluating the straight line between reactant and product. It cannot be optimized. |
| `softmax`, `soft_one_hot`, `planted_softmax` | yes | Experiments that compare representations. |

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

### `mlp` {#mlp-default}

The straight line plus a learned correction from a small
[neural network](glossary.md#neural-network) (a multi-layer perceptron,
MLP) $\Delta(t'; \theta)$ with one input and `D` outputs. This is Eq. 2 of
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

Coordinates of [fixed atoms](structures.md#fixed-atoms) get no correction,
so they follow the straight line. At the start, the network's random
weights (set by the `seed`) give the path a random bend.

| Key | Default | Effect |
| --- | --- | --- |
| `width` | `128` | Number of units in each hidden layer. Calibrated, together with the defaults of `depth`, `activation` and `kappa`, so that $\sigma_{\min} \approx 1$ at the middle of the path; see [below](#sigma_min-calibration-why-width128). |
| `depth` | `2` | Number of linear layers. `depth: 2` is one hidden layer: `Linear(1, width)`, the activation, `Linear(width, D)`. |
| `activation` | `"gelu"` | The nonlinear function between the layers: the name of any class in `torch.nn` that can be built without arguments (`gelu`, `tanh`, `silu`, ...), case-insensitive. `"softmax"` is a special case, described with `kappa`. |
| `kappa` | `1.0` | Sharpness of the activation. A value other than 1 narrows the range of inputs over which the activation bends, by a factor `1/kappa`, so the path can form sharper features. With `activation: softmax` (which needs `depth: 2`), the hidden layer becomes $\mathrm{softmax}(-\kappa z^2)$ over the units, a set of bumps along the path. |

The convergence `threshold` of the recipe assumes all four defaults.
Changing any of them changes $\sigma_{\min}$, so compute it for your
settings and rederive `threshold` (see [other settings](#sigma-min-other-settings)).
In the developers' tests, `kappa: 10` with GELU helped on reactions where
the default stalled, and `kappa` of 100 or more made the optimization
unstable (this is the developers' experience, not a published result).

### Experimental representations

These three share the form of `mlp`: the straight line plus
$(1 - t)\,t$ times a learned correction, with fixed atoms following the
straight line. They differ in the hidden layer, which in all three is a
set of *bumps*: hidden units that are each active mainly on their own
stretch of the path and whose values sum to 1 at every `t`. Their
docstrings say to use `mlp` unless you are comparing representations, and
the convergence recipe is calibrated for `mlp` only.

- **`softmax`** is the same network as
  `mlp` with `activation: softmax`, `depth: 2` and
  `kappa` = `sharpening`². Keys: `width` (default 128, the number of
  bumps) and `sharpening` (default 1; larger values give narrower bumps).
- **`soft_one_hot`** uses Gaussian bumps in $z = 2t - 1$ with trainable
  centers $c_i$ and a shared trainable width, normalized to sum to 1. The
  centers start evenly spaced from $-1$ to $1$. Keys: `n` (default 128, the
  number of bumps, at least 2) and `k` (default 1.0, the starting width of
  each bump in units of the spacing between centers).
- **`planted_softmax`** uses a softmax over `width` linear units,
  $\mathrm{softmax}\big(\kappa\,(w z + b)\big)$, whose weights start
  arranged so that each unit is the largest on its own evenly spaced
  interval of the path. With PyTorch's default random start, most units of
  such a layer are never the largest anywhere. Keys: `width` (default 128)
  and `kappa` (default 1.0).

The formulas are in each class's docstring in the
[code reference](reference/popcornn.md).

## $\sigma_{\min}$ calibration (why `width=128`?) {#sigma_min-calibration-why-width128}

The [convergence recipe](convergence.md) turns a target for the norm of
the force at the transition state (over all coordinates, or over the free
atoms when some are fixed; see
[force norm and fmax](glossary.md#force-norm)) into a `threshold` on the [gradient norm](glossary.md#gradient-norm).
The conversion goes through $\sigma_{\min}$, the smallest singular value of
the path's Jacobian $J = \partial x(t)/\partial\theta$ at the middle of the
path, $t = 1/2$. $J$ is a `D` × `P` matrix, where `P` is the number of
trainable parameters. The singular values of $J$ are the factors by which
it stretches a change of the parameters, direction by direction, into a
change of the configuration; the smallest, $\sigma_{\min}$, measures how
little the path can move for a unit change of the parameters, in the least
responsive direction.
The recipe assumes $\sigma_{\min} \approx 1$ (see [Derivation](derivation.md)).

For the `mlp` path with its defaults, $\sigma_{\min}$ at the start of a
run, in the default `float32` precision with `seed=0`, is:

| System | `D` | `P` | $\sigma_{\min}$ at $t = 1/2$ |
| --- | ---:| ---:| ---:|
| Müller–Brown | 2 | 514 | 0.905 |
| LJ-13 (`examples/configs/lj13.xyz`) | 39 | 5,287 | 0.902 |
| gg3 (`examples/configs/gg3.xyz`) | 39 | 5,287 | 0.902 |

With other seeds it varies: over seeds 0 to 9 (in `float64`) it ranged
from 0.84 to 1.00 for both Müller–Brown and LJ-13.

Why it barely depends on the system (popcornn's own derivation): at
$t = 1/2$ the factor $(1 - t)\,t$ is $1/4$ and the network's input is 0, so
the hidden layer's values are $h = \mathrm{GELU}(b_1)$, which depend only
on the first-layer biases $b_1$; the first-layer weights multiply an
input of 0 and drop out. Differentiating
$x = x_\text{line} + \tfrac14 (W_2 h + b_2)$ with respect to the output
weights $W_2$, the output biases $b_2$ and $b_1$ gives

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
right-hand side is about 0.97; for the `seed=0` network above it is
0.901, within 0.5% of the measured values. Nothing in Eq. (2) depends on
`D` or on the chemistry, which is why the recipe can use the same
$\sigma_{\min} \approx 1$ for every system. This is the value at
$t = 1/2$ at the start of a run; at a TS elsewhere on the path, and after
the network has been trained, $\sigma_{\min}$ can be different. A value
below 1 makes the recipe's bound on the TS force looser than its target,
since the bound is `threshold` divided by $2\sigma_{\min}$ (see
[Convergence](convergence.md)). Changing `width` scales $\sigma_{\min}$ by about
$\sqrt{W/128}$, and the `threshold` must then be rederived.

**With fixed atoms.** The path gives the coordinates of
[fixed atoms](structures.md#fixed-atoms) no correction, so their rows of
$J$ are zero, and $\sigma_{\min}$ over all `D` coordinates is exactly 0.
What the recipe needs is $J$ restricted to the free coordinates: Eq. (1)
holds for it with $I_D$ replaced by the identity on the free coordinates,
so Eq. (2) and the value near 0.9 still apply. On a 2 × 2 × 3 Pt(111)
slab with an O atom (`D` = 39, `P` = 5,287, bottom layer of 4 atoms
fixed, `float32`, `seed=0`), $\sigma_{\min}$ at $t = 1/2$ is 0 over all
coordinates and 0.902 over the free ones. For the same reason the
gradient that `threshold` tests depends only on the forces on the free
atoms: with fixed atoms, the `threshold` bounds the force norm over the
free atoms, not the `force` column, which includes the fixed atoms. See
[force norm and fmax](glossary.md#force-norm) for the number to compare
with your target.

### Settings other than the defaults {#sigma-min-other-settings}

Eq. (2) and the values above assume `depth: 2`, `activation: gelu` and
`kappa: 1`, besides `width: 128`. Changing any of them changes
$\sigma_{\min}$, in some cases by a factor of 3 or more. For Müller–Brown at $t = 1/2$ (`float32`,
`seed=0`), the developers measured:

| Settings | $\sigma_{\min}$ at $t = 1/2$ |
| --- | ---: |
| defaults | 0.90 |
| `kappa: 10` | 1.10 |
| `activation: tanh` | 1.37 |
| `activation: silu` | 0.86 |
| `depth: 3` | 0.46 |
| `activation: softmax`, `kappa: 10` | 0.25 |
| `width: 16`, `depth: 4` (as in `examples/configs/loss_example.yaml`) | 0.28 |

With `depth: 3`, for example, the recipe's `threshold: 0.1` bounds the TS
force norm only by about 0.11 instead of 0.05. If you change any of these
settings, compute $\sigma_{\min}$ for your path and choose `threshold`
from it as described in
[Changing the path network](convergence.md#changing-the-path-network).
This computes it at the start of a run, over the free coordinates:

```python
import torch
from torch.func import functional_call, jacrev

from popcornn.paths import get_path
from popcornn.tools import process_images

cpu, dtype = torch.device("cpu"), torch.float32
torch.manual_seed(0)  # the run's seed
images = process_images([[-0.558, 1.442], [0.623, 0.028]], device=cpu, dtype=dtype)
path = get_path(
    "mlp", images=images, device=cpu, dtype=dtype, depth=3
)  # your path_params
t = torch.tensor([[0.5]], dtype=dtype)
J = jacrev(lambda p: functional_call(path, p, (t,)).positions[0])(
    dict(path.named_parameters())
)
J = torch.cat([j.reshape(j.shape[0], -1) for j in J.values()], dim=1)
J = J[~path.fix_positions]  # keep only the free coordinates
print(torch.linalg.svdvals(J.double()).min().item())  # sigma_min, 0.46 here
```

Replace the images with yours (for example `read("my_reaction.xyz",
index=":")` from `ase.io`) and the keyword arguments of `get_path` with
your `path_params`.

## Adding your own path representation

A path representation is a subclass of
[`BasePath`][popcornn.paths.base_path.BasePath] that implements
`get_positions(time)`. It receives `time`, a tensor of shape `[N, 1]` with
values of `t` in $[0, 1]$, and returns configurations of shape `[N, D]`.
This example adds a trainable parabolic bend to the straight line:

```python
import torch

from popcornn.paths.base_path import BasePath


class BendPath(BasePath):
    """The straight line plus a trainable parabolic bend, zero at both ends."""

    def __init__(self, **kwargs):
        # kwargs holds images, device and dtype; BasePath stores the
        # reactant and product as self.initial_position and self.final_position.
        super().__init__(**kwargs)
        # One trainable vector of D numbers, on the path's device and dtype.
        self.bend = torch.nn.Parameter(torch.zeros_like(self.initial_position))

    def get_positions(self, time):
        # time: [N, 1] values of t in [0, 1]; returns [N, D].
        line = self.initial_position + time * (
            self.final_position - self.initial_position
        )
        bend = self.bend.masked_fill(self.fix_positions, 0.0)  # fixed atoms get no bend
        return line + 4 * time * (1 - time) * bend
```

A representation must:

- return exactly the reactant at $t = 0$ and the product at $t = 1$, for
  any parameter values;
- hold its trainable parameters as `torch.nn.Parameter`s or `torch.nn`
  layers, created in the path's `dtype` and moved to its `device`;
- leave the coordinates of fixed atoms on the straight line, using the
  boolean mask `self.fix_positions` (shape `[D]`), since `BasePath` does
  not do this for you.

To use it by name, add it to `path_dict`, the dictionary that
[`get_path`][popcornn.paths.get_path] looks names up in. Either add an
entry to `path_dict` in `popcornn/paths/__init__.py`, or add one at run
time, before building `Popcornn`:

```python
from popcornn import Popcornn
from popcornn.paths import path_dict

path_dict["bend"] = BendPath

mep = Popcornn(
    images=[[-0.558, 1.442], [0.623, 0.028]],
    path_params={"name": "bend"},
    device="cpu",
)
mep.optimize_path(
    {
        "potential_params": {"name": "muller_brown"},
        # max_batch caps the points per call of the path and potential; on a
        # CPU, set it, since the automatic batch-size search can exhaust memory.
        "integrator_params": {"path_integrand_names": "pvre", "max_batch": 1000},
        "optimizer_params": {"optimizer": {"name": "adam", "lr": 0.01}},
        "num_optimizer_iterations": 5,
    }
)
```

`BasePath` provides the rest: `forward` evaluates the path at any `t` and,
on request, its [velocity](glossary.md#velocity) $dx/dt$ (by
[autograd](glossary.md#autograd)) and the attached potential's energies
and forces; positions are wrapped into the cell for periodic systems; and
`ts_search` locates the transition state. After a search it sets
`ts_time`, `ts_energy`, `ts_force`, `ts_force_mag`, `barrier` and
`endpoint_energies` on the path (all None when the path has no TS) and
`n_peaks`; the progress table, the TS losses and `Popcornn.get_ts()` read
these fields. See [how the TS is found](advanced.md#how-the-ts-is-found).

## Why parameterize the path?

Writing the path as a differentiable function $x(t; \theta)$ is what lets
popcornn treat the whole path at once:

- The path can be evaluated at any `t`, so the integrator places its
  points where they are needed, with no fixed set of images.
- The velocity $dx/dt$ is exact, computed by autograd rather than by
  finite differences between neighboring images.
- The [loss](glossary.md#loss) is an integral over `t`, and its gradient
  with respect to $\theta$ is computed in one pass.

Chain-of-images methods such as the nudged elastic band (NEB) or the
string method instead move a fixed number of images and estimate the path
direction from neighboring images. They need only the forces, whereas the
gradient of a force-based loss such as `pvre` differentiates the forces
and so needs second derivatives of the energy. See
[Concepts](concepts.md#why-use-a-neural-network-for-the-path) for more.
