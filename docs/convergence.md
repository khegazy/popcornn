# Convergence

Each stage of `optimize_path` ends when the first of two things happens:

1. The *gradient norm* $g$ stays below `threshold` for `patience`
   consecutive iterations. $g$ is the length of the gradient of the path
   integral with respect to the path's parameters $\theta$, as the
   quadrature computes it: the norm of its estimate of
   $\int_0^1 \nabla_\theta \ell \, \mathrm{d}t$, which differs from the
   exact integral by the integration error (see
   [Integrator tolerances](#integrator-tolerances)). The norm is the one set
   by `integrator_params.norm` (the Euclidean norm, L2, by default).
   The check runs only from iteration `start_threshold_after` on (counting
   from 0). By default that is the iteration at which every scheduled loss
   weight and integration-envelope parameter has stopped changing, or 0
   when nothing is scheduled; a schedule that never stops (for example
   `cosineannealinglr`), or whose end popcornn cannot tell (for example a
   [custom scheduler](advanced.md#custom-schedulers)), together with a
   `threshold` raises `ValueError` unless `start_threshold_after` is set (see
   [Schedulers](advanced.md#schedulers)).
2. `num_optimizer_iterations` is reached.

The gradient norm is the number in the `grad` column of the progress
table. The TS losses never enter this check (see
[Transition-state losses](advanced.md#transition-state-losses)).
`threshold` is a bound on this gradient norm, a quantity of the path's
network, not a force; for `pvre` it is tied to a force by the argument
below.

`threshold` is the number you have to choose. For the `pvre` integrand it
follows from the force you are willing to accept at the transition state
(TS), and the same argument fixes the integrator's tolerances. The recipe
below is that of Hegazy et al., 2026,
[arXiv:2611.22272](https://arxiv.org/abs/2611.22272), Supplementary
Note C; the [Derivation](derivation.md) page derives it step by step.

## The derivation chain

Two settings follow from one physical target, $F_2^{\text{target}}$, the
Euclidean norm of the force at the TS that you accept as converged (eV/Å
for atomic systems):

```
F2_target  →  threshold     (the convergence check)
           →  atol, rtol    (the integrator's tolerances)
```

**$F_2^{\text{target}}$ is not fmax.** It bounds the Euclidean norm of the
force over all $D$ coordinates, all atoms together (see
[force norm](glossary.md#force-norm)). NEB, the growing string method
and Sella usually stop on *fmax*, the largest force on any one atom. For
$n$ atoms, $\text{fmax} \le \|\mathbf{F}\|_2 \le \sqrt{n}\,\text{fmax}$,
so a norm of 0.05 eV/Å is a stricter criterion than an fmax of
0.05 eV/Å. The `force` column of the progress table reports the norm;
`path.ts_force_mag` holds fmax (see
[How the TS is found](advanced.md#how-the-ts-is-found)).

### 1. `threshold`

When the path has one energy barrier, the gradient of the pVRE loss is
twice the gradient of the TS energy with respect to the path's parameters
(Hegazy et al., 2026, Supplementary Note B.2, Eq. B39):

$$\nabla_\theta \mathcal{L}_\text{pVRE} = -2\, J(t^\ast)^\top \mathbf{F}^\ast ,
\tag{1}$$

where $t^\ast$ is the path parameter of the TS, $\mathbf{F}^\ast$ the force
there, and $J(t^\ast) = \partial x(t^\ast)/\partial\theta$ the *path
Jacobian*, which says how much the TS configuration moves when each
parameter changes. Its smallest singular value $\sigma_{\min}(J)$, the
smallest factor by which $J^\top$ can shorten a vector, bounds how small
$J^\top \mathbf{F}$ can be for a given force,
$\|J^\top \mathbf{F}\|_2 \geq \sigma_{\min}(J)\,\|\mathbf{F}\|_2$, so
a gradient norm below

$$\text{threshold} = 2\, \sigma_{\min}(J) \, F_2^{\text{target}}
\tag{2}$$

means that the force at the TS is below $F_2^{\text{target}}$.
With fixed atoms (ASE's `FixAtoms`), the network's parameters do not move
them, so $\sigma_{\min}$ over all coordinates is 0 and this bound covers
only the force on the free atoms, while the `force` column
also includes the fixed atoms (see [force norm](glossary.md#force-norm)).

For the default `mlp` path (`width: 128`, `depth: 2`, GELU activation,
`kappa: 1.0`),
$\sigma_{\min}(J) \approx 0.93$ at the midpoint of a newly initialized
path, whatever the system (Hegazy et al., 2026, Supplementary Note A,
Eq. A28; [Paths](paths.md#sigma_min-calibration-why-width128) lists
measured values near 0.90). The paper rounds it to 1, so in practice

$$\text{threshold} \approx 2\, F_2^{\text{target}} .
\tag{3}$$

Equation (2) assumes one barrier, an exact gradient, and the value of
$\sigma_{\min}$ of a new network at the midpoint of the path, while the
TS may lie elsewhere and the weights change during optimization. These
approximations err toward a larger force than $F_2^{\text{target}}$:
the bound gives $\|\mathbf{F}^\ast\|_2 < \text{threshold} /
(2\,\sigma_{\min})$, so rounding $\sigma_{\min}$ up to 1 loosens it, and
$\sigma_{\min}$ is smaller at a TS away from the midpoint. In the
developers' test on Müller–Brown (default `mlp` path, seed 0, a path
converged in float64), the singular values of $J$ at the TS
($t^\ast = 0.305$) were 0.84 and 0.82, so `threshold: 0.1` guarantees
only $\|\mathbf{F}^\ast\|_2 < 0.061$, not 0.05. The bound is a worst
case, and the force at the stopping iteration is usually lower (see the
seed test below). Treat Eq. (2) as an estimate, and check the `force`
column of the progress table, which reports $\|\mathbf{F}^\ast\|_2$
directly; for a strict bound, use $\sigma_{\min} \approx 0.8$ in Eq. (2).

**More than one barrier.** When the `peaks` column of the progress table
is above 1, the energy profile has several peaks with dips between them.
The gradient of pVRE then has a term $\pm 2\,\partial E/\partial\theta$
from every peak and every dip ([Derivation](derivation.md), Eq. 5), so
`threshold` bounds a combination of the forces at all these points, not
the force at the TS. The check can then fire while the force at the TS is
above $F_2^{\text{target}}$, or never fire (popcornn's own reasoning from
Eq. 5; not measured). Judge such a path by the `force` and `barrier`
columns. If the intermediate is real, a run from reactant to intermediate
and another from intermediate to product each have one barrier, and the
recipe applies to each.

#### Changing the path network {#changing-the-path-network}

The recipe's $\sigma_{\min} \approx 1$ holds only for the default `mlp`
path: `width: 128`, `depth: 2`, `activation: gelu` and `kappa: 1.0`.
Changing any of these changes $\sigma_{\min}$, and with it the
`threshold` that Eq. (2) gives. The width enters through Eq. A25 of
Hegazy et al., 2026 (Supplementary Note A), which gives
$\sigma_{\min} \approx \tfrac14\sqrt{W\,\mathbb{E}[\phi(b)^2]}$ for width
$W$ and activation $\phi$
([Paths](paths.md#sigma_min-calibration-why-width128) derives the
formula, with its small correction, for one hidden layer). It does not
cover another `depth`, and the activation and `kappa` change it in ways
that are easiest to measure. Values measured for this page with
the snippet below (Müller–Brown images, `float32`, seed 0, $t = 1/2$, a
newly initialized path):

| `path_params` (besides `name: mlp`) | $\sigma_{\min}$ | `threshold` from Eq. (2) at $F_2^{\text{target}} = 0.05$ |
| --- | ---: | ---: |
| none (the default) | 0.90 | 0.090 |
| `width: 64` | 0.71 | 0.071 |
| `kappa: 10` | 1.10 | 0.110 |
| `activation: tanh` | 1.37 | 0.137 |
| `activation: silu` | 0.86 | 0.086 |
| `depth: 3` | 0.46 | 0.046 |
| `activation: softmax`, `kappa: 10` | 0.25 | 0.025 |
| `width: 16`, `depth: 4` (as in `loss_example.yaml`) | 0.28 | 0.028 |

Over seeds 0 to 4, `depth: 3` gave 0.42 to 0.48. A $\sigma_{\min}$
below 1 makes the shipped `threshold: 0.1` a looser bound on the TS force
than its target: with `depth: 3`, `threshold: 0.1` bounds the force norm
only by $0.1 / (2 \cdot 0.46) \approx 0.11$, about twice the target of
0.05. A value above 1 makes it stricter than needed.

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
    Jacobian $\partial x(1/2)/\partial\theta$ of Eq. (1), computed with
    `torch.func.jacrev` (PyTorch's function that differentiates every
    output with respect to every parameter); `svdvals` gives its singular
    values. With the LJ-13 images (`examples/configs/lj13.xyz`) and the
    default network it gives 0.90, the value of the
    [Paths](paths.md#sigma_min-calibration-why-width128) table, also with
    two atoms fixed.
2. **Set `threshold`** $= 2\,\sigma_{\min}\,F_2^{\text{target}}$, Eq. (2),
   which the last line prints for $F_2^{\text{target}} = 0.05$.
3. **Allow for the spread.** The value depends on the seed, and is
   smaller at a TS away from the midpoint and can change as the network
   trains (see the caveats under Eq. 3). Use a somewhat smaller
   $\sigma_{\min}$ for a strict bound, and check the `force` column at the
   end of the stage.

### 2. Integrator tolerances {#integrator-tolerances}

The adaptive quadrature (numerical integration that splits the range of
`t` into panels and keeps splitting a panel until its estimated error is
small enough) accepts each panel on its own, once the norm of that
panel's error estimate is below

$$\max\big(\text{atol},\ \text{rtol}\cdot g\big),
\tag{4}$$

with $g$ the norm of the current estimate of the whole gradient integral.
A panel that still fails this test after `max_iter` splits is accepted
anyway. The paper sets $\text{atol} = 0$, so that the accuracy follows
the gradient, and $\text{rtol} = 1$, so that at convergence, where
$g \approx$ `threshold`, the tolerance equals the threshold (Hegazy et
al., 2026, Supplementary Note C). These are popcornn's defaults
(`rtol: 1.0`, `atol: 0.0`).

**The stopping iteration is noisy at `rtol: 1.0`.** The paper's argument
treats Eq. (4) as a bound on the error of the whole gradient. padaquad
applies it to each panel, and the errors of the panels add up, so with
`rtol: 1.0` the error of the computed gradient can be several times the
gradient itself near convergence. Since $g$ in Eq. (4) is the computed
estimate (during the integral, the estimate so far), a large error also
loosens its own tolerance. The gradient norm
that the stopping rule reads therefore fluctuates from iteration to
iteration, and the iteration at which it first falls below `threshold`
changes a lot with the seed, the hardware and the package versions. The
developers' tests on Müller–Brown with the shipped recipe (CPU, float32)
show the size of the effect:

- **Seeds.** Over seeds 0 to 9, the check fired after 48 to 504
  iterations. The barriers agreed to 7 significant digits (106.0346), and
  the force norm at the TS was 0.0003 to 0.044, below 0.05 in every run.
- **One path, many integrals.** On the path where seed 0 stopped, an
  accurate integral (`rtol` 1e-5) gave a gradient norm of 0.070. The
  `rtol: 1.0` integrator, started from 20 random meshes and called 6 times
  from each (each call starting from the previous call's panels, as in a
  run), gave norms from 0.065 to 4.3; about one call in five read below
  0.1.

What this means for you: the iteration at which a stage stops is noisy,
but the TS is still found (every seed above reached the same barrier).
The error goes both ways, but in the second test most readings were
*above* the accurate 0.070, so a path that is converged can go many
iterations without a reading below `threshold`, and a single reading can
also fall below `threshold` while the accurate gradient norm is above it.
Check the `force` column at the end of a stage when the force bound
matters. [If a stage does not converge](#if-a-stage-does-not-converge)
says what to do when the check never fires, and what a smaller `rtol` or
a larger `patience` costs.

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

The example configurations `examples/configs/muller_brown.yaml`,
`wolfe.yaml`, `lj13.yaml` and the second stage of `gg3.yaml` use the
recipe of the paper with $F_2^{\text{target}} = 0.05$:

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
and `rtol`, as an empirical value: Eq. (2) does not apply to it, since
`geodesic` is not pVRE. `loss_example.yaml` is a demonstration of a
weighted sum of two integrands (`pvre` and `vre`, with a small `mlp`
path, whose $\sigma_{\min}$ is 0.28; see
[Changing the path network](#changing-the-path-network)); its
`threshold: 1.0`, `rtol: 1.0e-2` and `atol: 1.0e-2` are not derived from
the recipe.

## When Eq. (2) does not apply {#when-eq-2-does-not-apply}

The check reads the gradient of the whole path integral: every term of
`path_integrand_names`, times its weight, and times the integration
envelope if there is one. Eq. (2) is derived for `pvre` alone, with
weight 1 and no envelope. Otherwise:

- **A weight $c$ on `pvre`** multiplies its gradient by $c$, so the
  threshold becomes $2\,c\,\sigma_{\min}(J)\,F_2^{\text{target}}$, with
  $c$ the weight once its schedule has finished.
- **Other terms added to `pvre`** (for example `vre`, as in
  Supplementary Note D of the paper) add gradients that are not
  proportional to the force at the TS, so no threshold follows from
  $F_2^{\text{target}}$.
- **An integration envelope** that is still on when the check starts
  (a `strength` that is not 0) multiplies the TS contribution by the
  envelope's weight at the TS and adds terms from the envelope's slope
  along the whole path (popcornn's own reasoning, from the integration
  by parts of [Derivation](derivation.md), Eq. 4). An envelope whose
  `strength` is scheduled to 0 weights every `t` by 1 by the time the
  check starts, and then changes nothing.
- **`geodesic` and other integrands** have no derived threshold.

In these cases, run the stage first with `threshold: null`, watch the
`grad` and `force` columns, and choose a threshold from the iterations
where the force at the TS is small enough.

## A smooth alternative: `pvre_pseudo_huber`

*Not recommended: its threshold below is popcornn's own extension, is
not validated, and fails badly in a test the developers ran.*

`pvre_pseudo_huber` (see [Loss functions](loss-functions.md#pvre_pseudo_huber))
replaces $|s|$ by a function with no corner, which behaves like
$\delta\,|s|$ where $|s| \gg \delta$. If the energy profile is steep
compared with $\delta$ everywhere except right at the TS, its gradient is
about $\delta$ times that of pVRE, and Eq. (2) becomes

$$\text{threshold}_\delta \approx 2\, \delta \, \sigma_{\min}(J)\, F_2^{\text{target}} .
\tag{5}$$

This is derived on the [Derivation](derivation.md#part-b-pseudo-huber)
page; it is not in the paper, and no example configuration uses
`pvre_pseudo_huber`. The estimate can fail in both directions:

1. **Too small a gradient.** Where $|\mathrm{d}E/\mathrm{d}t|$ is not
   much larger than $\delta$ on both sides of the TS, the TS contributes
   less than Eq. (5) assumes, and the check can fire before the force
   reaches $F_2^{\text{target}}$.
2. **Too large a gradient, in another direction.** Every stretch of the
   path where $|\mathrm{d}E/\mathrm{d}t| \lesssim \delta$, not only the TS,
   contributes to the gradient. A path converged with `pvre` usually has
   such flat stretches, since `pvre` does not penalize motion at constant
   energy. These contributions can then dominate, so the check may never
   fire even with zero force at the TS; and at the optimum of the
   pseudo-Huber loss they balance the TS contribution, so a small gradient
   does not imply a small force at the TS.

In the developers' test, on a Müller–Brown path converged with `pvre`
(seed 0, float64, force norm 0.0026 at the TS), the accurately integrated
pseudo-Huber gradient at $\delta = 0.05$ was 0.996 times $\delta$ times
the pVRE gradient and nearly parallel to it, as Eq. (5) assumes. At the
default $\delta = 1.0$ it was 31 times $\delta$ times the pVRE gradient
and nearly perpendicular to it (cosine 0.05). Eq. (5) therefore does not cover the default
$\delta$ there. Use `pvre` with the recipe above.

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
the norm to stay below the threshold. At `rtol: 1.0` most readings near
convergence are above the accurate value, so several low readings in a row
are rare, and a larger `patience` makes a stage much more likely to run
all its iterations: in a test on Müller–Brown, `patience: 3` stopped only
2 of 5 seeds (see
[If a stage does not converge](#if-a-stage-does-not-converge)). The
example configurations use 1.

## If a stage does not converge {#if-a-stage-does-not-converge}

A stage that runs all `num_optimizer_iterations` (its flag in
`optimize_path`'s return value is `False`; see
[Checking which stages converged](#checking-which-stages-converged)) has
not necessarily failed: at `rtol: 1.0` the gradient-norm reading is
noisy, and most readings near convergence are above the accurate value
(see [Integrator tolerances](#integrator-tolerances)). Work through these
steps.

1. **Read the stage-end line.** It gives the `barrier` and the
   `ts_force_norm` of the path the stage returns. If the force norm is
   below your $F_2^{\text{target}}$ and `peaks` was 1, the path is
   converged by the force criterion, whatever the check did.
2. **Read the metrics file** (`log_path`; see
   [Logging per-iteration state](advanced.md#logging-per-iteration-state)).
   Look at `barrier`, `force` (`ts_force_norm`) and `grad_norm` over the
   whole stage:
    - *The force fell below the target and then grew again.* The path was
      converged and the optimizer moved it away. With a constant learning
      rate this is common; see the test below. Lower the learning rate
      toward the end of the stage (a decaying `lr_scheduler`, see
      [Schedulers](advanced.md#schedulers)), or keep the default `patience`
      and `rtol` so that the stage stops when the check first fires.
    - *The force is still falling.* Raise `num_optimizer_iterations`.
    - *The force stays large.* Look at `peaks` (above 1: see
      [More than one barrier](#1-threshold)), at TS losses with large
      weights, which can keep the gradient norm above `threshold` (see
      [Transition-state losses](advanced.md#transition-state-losses)), and
      at other terms in the path integral or a weight on `pvre` (see
      [When Eq. (2) does not apply](#when-eq-2-does-not-apply)).
3. **Change the check only if needed**, knowing each option's cost:
    - `threshold: null` with a decaying learning rate: no early stop, and
      you judge the path by its final `force` and `barrier`. The stage
      always runs all its iterations.
    - A smaller `rtol`: more points per iteration. In the test below,
      `rtol: 0.3` and `rtol: 0.1` cost about 1.3 and 1.7 times the points
      per iteration of `rtol: 1.0`, and did not make the stopping
      iteration less variable. They are untested on molecules with an
      MLIP.
    - A larger `patience`: guards against stopping on one low reading, but
      makes non-convergence more likely (see
      [How to pick `patience`](#how-to-pick-patience)).

**Test (measured for this page, Müller–Brown).** The shipped recipe
(`mlp` path, Adam with `lr: 0.01`, `threshold: 0.1`, at most 1,000
iterations), on a CPU in float32, seeds 0 to 4. "Accurate" is the
gradient norm of the returned path integrated at `rtol` 1e-5.

| Setting | Stages stopped by the check | Stopping iteration | Points per iteration | TS force norm at the end | Accurate gradient norm at the end |
| --- | --- | --- | --- | --- | --- |
| `rtol: 1.0` (default) | 5 of 5 | 95 to 504 | 51 to 56 | 0.022 to 0.044 | 0.043 to 0.089 |
| `rtol: 0.3` | 5 of 5 | 51 to 204 | 56 to 75 | 0.003 to 0.046 | 0.006 to 0.069 |
| `rtol: 0.1` | 5 of 5 | 61 to 606 | 89 to 101 | 0.005 to 0.038 | 0.011 to 0.170 |
| `rtol: 1.0`, `patience: 3` | 2 of 5 | 272 and 445 | 58 to 63 | 0.023 to 8.6 | 0.042 to 14.9 |
| `rtol: 0.3`, `patience: 3` | 2 of 5 | 135 and 206 | 72 to 88 | 0.037 to 3.4 | 0.065 to 4.3 |

Every stage that stopped reached the barrier 106.0346. The three that did
not stop in each `patience: 3` row ended with force norms of 0.63 to 8.6
and barriers up to 106.098: after 1,000 iterations at a constant
learning rate, the path had moved away from the converged path it had
passed through. The same happened with `threshold: null` (seeds 0 to 4,
`rtol: 1.0`): the force norm first fell below 0.05 at iterations 59 to
503, but was 1.6 to 8.6 at iteration 1,000. With the learning rate decayed
by `lr_scheduler: {name: cosineannealinglr, T_max: 1000, eta_min: 1.0e-5}`,
the force norm at iteration 1,000 was 0.049 to 0.124 and the barrier
106.0346 or 106.0347. The `force` column also varied from iteration to
iteration in these decayed runs (between 0.002 and 3.5 within the last
100 iterations, over the five seeds), so judge the force over several
iterations, not from one row.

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
`False` when the check is off). `True` does not mean that a TS was
found: the stage-end line shows `barrier=—` when the final path has no
TS. The same list is kept as `mep.converged`, so it can be stored with
the path:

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
