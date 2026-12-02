# Convergence

Each stage of `optimize_path` ends when the first of two things happens:

1. The *gradient norm*, the length of the gradient of the path integral
   with respect to the path's parameters $\theta$,
   $g = \big\| \int_0^1 \nabla_\theta \ell \, \mathrm{d}t \big\|_2$, stays
   below `threshold` for `patience` consecutive iterations. The norm is the
   one set by `integrator_params.norm` (the Euclidean norm, L2, by default).
2. `num_optimizer_iterations` is reached.

The gradient norm is the number in the `grad` column of the progress
table. The TS losses never enter this check (see
[Transition-state losses](advanced.md#transition-state-losses)).

`threshold` is the number you have to choose. For the `pvre` integrand it
follows from the force you are willing to accept at the transition state
(TS), and the same argument fixes the integrator's tolerances. The recipe
below is that of Hegazy et al., 2026,
[arXiv:2611.22272](https://arxiv.org/abs/2611.22272), Supplementary
Note C; the [Derivation](derivation.md) page derives it step by step.

## The derivation chain

Two settings follow from one physical target, $F_2^{\text{target}}$, the
Euclidean norm of the force over all coordinates at the TS that you accept
as converged (eV/Å for atomic systems):

```
F2_target  →  threshold     (the convergence check)
           →  atol, rtol    (the integrator's tolerances)
```

### 1. `threshold`

When the path has one energy barrier, the gradient of the pVRE loss is
twice the gradient of the TS energy with respect to the path's parameters
(Hegazy et al., 2026, Supplementary Note B.2, Eq. B39):

$$\nabla_\theta \mathcal{L}_\text{pVRE} = -2\, J(t^\ast)^\top \mathbf{F}^\ast ,
\tag{1}$$

where $t^\ast$ is the path parameter of the TS, $\mathbf{F}^\ast$ the force
there, and $J(t^\ast) = \partial x(t^\ast)/\partial\theta$ the *path
Jacobian*, which says how much the TS configuration moves when each
parameter changes. Its smallest singular value
$\sigma_{\min}(J)$ bounds how small $J^\top \mathbf{F}$ can be for a given
force, $\|J^\top \mathbf{F}\|_2 \geq \sigma_{\min}(J)\,\|\mathbf{F}\|_2$, so
a gradient norm below

$$\text{threshold} = 2\, \sigma_{\min}(J) \, F_2^{\text{target}}
\tag{2}$$

means that the force at the TS is below $F_2^{\text{target}}$.

For the default `mlp` path (`width: 128`, `depth: 2`, GELU activation),
$\sigma_{\min}(J) \approx 0.93$ at the midpoint of a newly initialized
path, whatever the system (Hegazy et al., 2026, Supplementary Note A,
Eq. A28; [Paths](paths.md) lists measured values near 0.90). The paper
rounds it to 1, so in practice

$$\text{threshold} \approx 2\, F_2^{\text{target}} .
\tag{3}$$

Equation (2) assumes one barrier, an exact gradient, and the value of
$\sigma_{\min}$ of a new network at the midpoint of the path, while the
TS may lie elsewhere and the weights change during optimization. Treat it
as an estimate, and check the `force` column of the progress table, which
reports $\|\mathbf{F}^\ast\|_2$ directly.

### Integrator tolerances

The adaptive quadrature (numerical integration that splits the range of
`t` into panels and keeps splitting a panel until its estimated error is
small enough) accepts a panel once the norm of its error estimate is below

$$\max\big(\text{atol},\ \text{rtol}\cdot g\big),
\tag{4}$$

with $g$ the norm of the whole gradient integral. The paper sets
$\text{atol} = 0$, so that the accuracy follows the gradient, and
$\text{rtol} = 1$, so that at convergence, where $g \approx$ `threshold`,
the tolerance equals the threshold: loose enough to avoid needless
refinement, but not looser than the quantity being tested (Hegazy et al.,
2026, Supplementary Note C). These are popcornn's defaults
(`rtol: 1.0`, `atol: 0.0`).

A consequence: with $\text{rtol} = 1$ the error of the computed gradient
can be as large as the gradient itself near convergence. The gradient
norm then fluctuates from iteration to iteration, and the iteration at
which it first dips below `threshold` changes from run to run with the
seed, the hardware and the package versions. A smaller `rtol` gives a
steadier gradient norm at the cost of more points per iteration; a
larger `patience` makes the check ignore a single dip (see
[How to pick `patience`](#how-to-pick-patience)).

## Worked example

At $F_2^{\text{target}} = 0.05$ eV/Å (unitless for the analytic
two-dimensional potentials), with $\sigma_{\min} \approx 1$:

| Setting | Value | From |
| --- | --- | --- |
| `F2_target` | 0.05 | your choice |
| `threshold` | 0.1 | $2 \cdot 1 \cdot 0.05$, Eq. (2) |
| `atol` | 0.0 | Eq. (4) with the paper's choice |
| `rtol` | 1.0 | Eq. (4) with the paper's choice |

## Shipped recipe

Every example configuration (`examples/configs/muller_brown.yaml`,
`wolfe.yaml`, `lj13.yaml`, and the second stage of `gg3.yaml`) uses
$F_2^{\text{target}} = 0.05$:

```yaml
integrator_params:
  path_integrand_names: pvre
  rtol: 1.0          # atol keeps its default, 0.0
optimizer_params:
  optimizer: {name: adam, lr: 0.01}
  threshold: 0.1
```

`patience` keeps its default of 1, and the path is the `mlp`
path, for which $\sigma_{\min} \approx 1$ holds. The first stage of
`gg3.yaml`, which uses the `geodesic` integrand, uses the same `threshold`
and `rtol`; Eq. (2) does not apply to it, since `geodesic` is not pVRE.

## A smooth alternative: `pvre_pseudo_huber`

`pvre_pseudo_huber` (see [Loss functions](loss-functions.md#pvre_pseudo_huber))
replaces $|s|$ by a function with no corner, which behaves like
$\delta\,|s|$ far from the peaks and dips of the energy. Its gradient is
then about $\delta$ times that of pVRE, so Eq. (2) becomes

$$\text{threshold}_\delta \approx 2\, \delta \, \sigma_{\min}(J)\, F_2^{\text{target}} .
\tag{5}$$

This is popcornn's own extension of the paper's recipe, derived on the
[Derivation](derivation.md#part-b-pseudo-huber) page; it is not in the
paper, and no example configuration uses it. It holds only when
$|\mathrm{d}E/\mathrm{d}t| \gg \delta$ on both sides of the TS; otherwise the
gradient is smaller than Eq. (5) assumes, and the check fires before the
force reaches $F_2^{\text{target}}$. With $\delta = 0.05$ and
$F_2^{\text{target}} = 0.05$, Eq. (5) gives `threshold` $= 5 \times
10^{-3}$. The tolerance argument of Eq. (4) is unchanged by the factor
$\delta$, so `rtol: 1.0` and `atol: 0.0` still tie the tolerance to the
threshold.

## Why L2 (not L∞)?

The bound behind Eq. (2) is a statement about the Euclidean (L2) norm, so
the recipe holds for `norm: '2'`, the default. `norm: 'max'` (the largest
absolute entry, L∞) is also available; it changes both the convergence
check and the accept test (4). The two differ by up to a factor
$\sqrt{P}$, where $P$ is the number of path parameters (514 for the
Müller–Brown path, 5,287 for a 13-atom molecule with the default network),
so with `'max'` the threshold must be chosen anew; Eq. (2) does not give
it.

## How to pick `patience`

The default is 1: the stage ends at the first iteration whose gradient
norm is below `threshold`. Since that norm is noisy near convergence (see
[Integrator tolerances](#integrator-tolerances)), a single dip can come
from the integration error alone. A `patience` of a few iterations requires
the norm to stay below the threshold, at the cost of a few more iterations
per stage. The example configurations use 1.

## Disabling the trigger

`threshold: null` (the default when you leave it out) turns the check off,
and the stage always runs all `num_optimizer_iterations`. Use it for:

- a first run, to watch the gradient norm and the force at the TS before
  choosing `threshold`;
- runs with a fixed number of iterations (benchmarks, or stages whose
  schedules set their length).

## Checking which stages converged

`optimize_path` returns one flag per stage: `True` if the check ended the
stage, `False` if the stage ran all its `num_optimizer_iterations` (always
`False` when the check is off). The same list is kept as `mep.converged`,
so it can be stored with the path:

```python
converged = mep.optimize_path(stage0, stage1)
if not converged[-1]:
    print("The last stage reached its iteration limit.")
```

## Monitoring loss and TS

The convergence check reads only the gradient norm. To also follow the
loss itself and the TS at each iteration, set `track_loss: true` and keep
`track_ts: true` (the default) in `initialization_params`; a stage can
override `track_ts`. The [configuration reference](configuration.md#initialization_params)
describes both settings and their cost. The progress table and the
metrics file show their values; see
[Logging per-iteration state](advanced.md#logging-per-iteration-state).

## Where the formula comes from

Equation (2) is derived step by step on the [Derivation](derivation.md)
page, from the gradient of pVRE (an integration by parts over `t`) and
the singular-value bound. Read it if you change the path representation,
the integrand, or the quantity you want to bound.
