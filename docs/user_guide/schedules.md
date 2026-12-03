# Schedules and integration envelopes

How to change a value during a stage (the learning rate, the weight of a
loss term, an envelope parameter) and how to weight the path integral
along `t` with an integration envelope. Read it when a stage should change
what it optimizes as it goes, for example to add `vre` near its end or to
work on the ends of the path first. Throughout, `t` is the
{term}`path parameter`, from 0 (reactant) to 1 (product); it is not
physical time.

(schedulers)=
## Schedulers

A {term}`scheduler` is a rule that changes a value once per iteration
(optimizer step), for example a learning rate that decays, or a loss weight
that ramps up. The {term}`learning rate` is the size of each optimizer step
in the path's parameters. One mechanism schedules every value popcornn can
change during a stage:

| Value | Where its schedulers go |
| --- | --- |
| The learning rate | {confval}`optimizer_params.lr_scheduler` |
| The scale of each path-integral term | {confval}`integrator_params.path_integrand_schedulers`, keyed by integrand name |
| The scale of each TS-loss term | `schedulers` inside {confval}`optimizer_params.ts_time_loss`, keyed by name |
| The scale of each TS-region-loss term | `schedulers` inside {confval}`optimizer_params.ts_region_loss`, keyed by name |
| The integration envelope's parameters | `schedulers` inside {confval}`integrator_params.integration_envelope`, keyed by parameter |

Each scheduler is a dict `{name: <class>, <argument>: <value>, ...}` (the
{ref}`scheduler-dict`). `name` is any class of
[`torch.optim.lr_scheduler`](https://pytorch.org/docs/stable/optim.html#how-to-adjust-learning-rate),
case-insensitive (`cosineannealinglr`, `steplr`, `sequentiallr`, …),
popcornn's `anneal` ({class}`~popcornn.tools.scheduler.Anneal`, below), or
a class you add with {func}`~popcornn.tools.register_scheduler` (see
{ref}`custom-schedulers`). Every other key is passed to the class's
constructor as a keyword argument, so each class takes its own arguments:
`T_max` and `eta_min` for `cosineannealinglr`, `step_size` and `gamma` for
`steplr`, `milestones` for `multisteplr`, and so on, as in the torch
documentation. The one argument popcornn supplies is `optimizer`. A
scheduled value starts from its configured value, the scale or the
parameter, and changes the way a learning rate would: for example
`{name: cosineannealinglr, T_max: 100}` takes a scale from its configured
value to 0 over 100 steps. A loss weight or envelope parameter is held as
the learning rate of a stand-in optimizer that moves nothing, which is how
every torch class can drive it.

Details:

- **When values change.** The first iteration of a stage uses the
  configured values (for example `path_integrand_scales`). At the end of
  every iteration, after the path's parameters are updated, each scheduler
  advances by one step, so the next iteration uses the next value. With a
  scale of 1.0 and `{name: anneal, end_value: 0.0, total_iters: 4}`, the
  iterations use:

  | Iteration | 0 | 1 | 2 | 3 | 4 | 5 | … |
  | --- | --- | --- | --- | --- | --- | --- | --- |
  | Scale | 1.0 | 0.75 | 0.5 | 0.25 | 0.0 | 0.0 | 0.0 |

  Schedulers advance on every iteration, including those where a TS loss
  is skipped because the path has no TS. The metrics file logs each
  iteration's values (see {ref}`logging-per-iteration-state`).
- **Each stage restarts its schedules**, from the stage's own settings.
- **`anneal`** goes from the configured value to `end_value` in
  `total_iters` steps, then holds: `{name: anneal, end_value: 1.0,
  total_iters: 100, shape: linear}` (`shape` is `linear`, the default, or
  `cosine`). It fills two gaps in torch: `linearlr` only scales by factors
  in (0, 1], so it cannot ramp a weight up from 0, and `cosineannealinglr`
  rises again after `T_max`.
- **`sequentiallr` and `chainedscheduler`** take `schedulers` as a list of
  scheduler dicts. In `sequentiallr`, each scheduler after the first starts
  again from the configured value at its milestone (torch's behavior), and
  a nested `sequentiallr` or `chainedscheduler` can only come first: torch
  cannot hand over to one. `chainedscheduler` applies every scheduler to
  the value of the previous step, so it cannot hold `anneal`, `onecyclelr`,
  `cycliclr`, `cosineannealingwarmrestarts` or `lambdalr`, which set the
  value outright and so undo the others. Building the stage raises
  `ValueError` for either.
- **`cycliclr` and `onecyclelr`** set the value from their own `base_lr`
  and `max_lr` and ignore the configured one. A scheduled loss weight stops
  stepping at its finish step, so `onecyclelr` then holds its last value.
  torch's own `onecyclelr` raises if stepped past `total_steps`, which
  still applies to a learning-rate scheduler and to a `onecyclelr` that is
  not last in a `sequentiallr`: give each at least as many steps as it
  runs.
- **Not supported:** `reducelronplateau`, which steps on a measured loss
  rather than once per step.
- **Arguments that are Python functions** (`lr_lambda` of `lambdalr` and
  `multiplicativelr`, `scale_fn` of `cycliclr`) can be given from Python,
  but not from a YAML file. To use such a schedule from YAML, write it as a
  {ref}`custom scheduler <custom-schedulers>` and refer to it by name.
- **Numbers in YAML.** Popcornn's YAML loader
  ({func}`~popcornn.tools.import_run_config`, used by `examples/run.py`)
  reads `1e-5` as a number. Plain PyYAML (`yaml.safe_load`) reads it as the
  string `"1e-5"`, which torch then rejects or misuses; write `1.0e-5` if
  you load configs that way.
- **`constantlr` with `factor: 0`** raises `ZeroDivisionError` inside torch
  when it ends. To turn a weight off and then on, put it inside
  `sequentiallr`, which hands over before it ends (example below).

(convergence-waits-for-the-schedules)=
### Convergence waits for the schedules

The convergence check ({confval}`optimizer_params.threshold`: the stage
stops once the norm of the path integral's gradient stays below it for
`patience` iterations) reads a gradient that the schedules change; while a
large integration-envelope `strength` shrinks the middle of the path, for
example, the norm is small without the path having converged. So
iterations count toward convergence only from the step at which every
scheduled loss weight and integration-envelope parameter has stopped
changing, its *finish step*. The weights of the TS losses count too: they
are not in the gradient the check reads, but they steer the path. The
finish steps are:

| Scheduler | Finish step |
| --- | --- |
| `anneal`, `constantlr`, `linearlr`, `polynomiallr` | `total_iters` |
| `multisteplr` | its last milestone |
| `onecyclelr` | `total_steps` − 1 |
| `sequentiallr` | its last milestone (0 with one scheduler) + the finish step of its last scheduler |
| `chainedscheduler` | the latest finish step of its schedulers |
| none (constant value) | 0 |

The others have none: `cosineannealinglr` is periodic (it returns to the
configured value at step `2 T_max`), `cosineannealingwarmrestarts` and
`cycliclr` repeat, `steplr` and `exponentiallr` change forever, and
popcornn cannot read `lambdalr`, `multiplicativelr` or a
{ref}`custom scheduler <custom-schedulers>`. With any of these and a
`threshold`, set {confval}`optimizer_params.start_threshold_after`, the
iteration (counting from 0) from which the check runs; building the stage
raises `ValueError` without it. `start_threshold_after` can also be given
with finish steps known, and then wins. The learning-rate scheduler does
not count: it changes the step size, not the loss. The stage-start line
shows the check's start, for example `threshold=1.0e-01 from iter 100`.
When the check would start at or after `num_optimizer_iterations`, it can
never end the stage early, and building the stage logs a warning.

(scheduler-examples)=
### Examples

Ramp `vre` in alongside `pvre` near the end of a 600-iteration stage,
which keeps `pvre`'s speed but resolves local minima along the path
(Hegazy et al., 2026, [arXiv:2611.22272](https://arxiv.org/abs/2611.22272),
Supplementary Note D). The weight of `vre` is 0 up to iteration 400 and
reaches 0.1 at iteration 500, the schedule's finish step, so the
convergence check runs from iteration 500 on; a stage of 500 iterations or
fewer could never stop early. With `vre` in the loss, the `threshold` of
{ref}`convergence` no longer follows from a target force (see
{ref}`when-eq-2-does-not-apply`).

```yaml
integrator_params:
  path_integrand_names: [pvre, vre]
  path_integrand_scales: [1.0, 0.0]
  path_integrand_schedulers:
    vre:
      name: sequentiallr
      milestones: [400]
      schedulers:
        - {name: constantlr, factor: 1.0, total_iters: 1}
        - {name: anneal, end_value: 0.1, total_iters: 100}
```

Leave the TS loss off for the first 3/4 of a 1000-iteration stage, to
avoid steering toward an inferior path, then turn it on (same note):

```yaml
optimizer_params:
  ts_time_loss:
    names: [F_mag]
    scales: [1.0]
    schedulers:
      F_mag:
        name: sequentiallr
        milestones: [750]
        schedulers:
          - {name: constantlr, factor: 0.0, total_iters: 750}
          - {name: constantlr, factor: 1.0, total_iters: 1}
```

When a `sequentiallr` schedule reaches a milestone, torch prints
"UserWarning: The epoch parameter in `scheduler.step()` was not necessary
and is being deprecated ...". The warning comes from torch's own
`SequentialLR`, which steps the next scheduler that way; the values are
correct (for the two examples above, `vre` is 0 at iteration 400, 0.05 at
450 and 0.1 from 500, and `F_mag` is 0 up to iteration 749 and 1 from
750).

A cosine learning-rate decay:

```yaml
optimizer_params:
  optimizer: {name: adam, lr: 5.0e-3}
  lr_scheduler: {name: cosineannealinglr, T_max: 1000, eta_min: 1.0e-5}
```

### The removed `linear` and `cosine` schedulers

Popcornn's `linear` and `cosine` schedulers (`start_value`, `end_value`,
`last_step` = $N$) were removed. They went from $s$ = `start_value` to
$e$ = `end_value` in $N - 1$ steps and then held $e$:

$$
v_k^\text{linear} = s + (e - s)\,\frac{\min(k, N-1)}{N-1}, \qquad
v_k^\text{cosine} = e - (e - s)\,\frac{1 + \cos\!\big(\pi \min(k, N-1)/(N-1)\big)}{2}.
\tag{1}
$$

Set the configured value (the scale) to $s$ and use:

| Removed | Exact replacement | torch class | Where the torch class differs |
| --- | --- | --- | --- |
| `linear` | `{name: anneal, end_value: e, total_iters: N-1}` | `{name: linearlr, start_factor: s/m, end_factor: e/m, total_iters: N-1}`, with the configured value $m = \max(s, e)$ instead of $s$ | needs $s > 0$: `linearlr` cannot start from 0 |
| `cosine` | `{name: anneal, end_value: e, total_iters: N-1, shape: cosine}` | `{name: cosineannealinglr, T_max: N-1, eta_min: e}` | rises back toward $s$ after step $N - 1$ instead of holding $e$ |

The tests check each replacement against (1) for every step, and each
torch class over the steps where it matches.

(integration-envelope)=
## Integration envelope

An {term}`integration envelope` is a weight on the path integral that
depends on `t`, set with {confval}`integrator_params.integration_envelope`.
With one set, the path integral becomes

$$
\mathcal{L} = \int_{t_0}^{t_1} w(t)\, L(t)\, \mathrm{d}t, \qquad
w(t) = \frac{1}{1 + \lambda\, e(s)}, \qquad
s = 1 - \frac{|t - t_m|}{(t_1 - t_0)/2},
\tag{2}
$$

where $L(t)$ is the weighted sum of the path integrands, $t_0, t_1$ are the
integration bounds (0 and 1), $t_m = (t_0 + t_1)/2$ their midpoint,
$\lambda$ the `strength`, and $s$ runs from 0 at the bounds to 1 at $t_m$.
The envelope function $e$ is 0 at $s = 0$ and 1 at $s = 1$, so $w$ is 1 at
the bounds and $1/(1 + \lambda)$ at $t_m$: the ends of the path are
weighted more than its middle. Scheduling `strength` to 0 ends with every
`t` weighted evenly. This makes the envelope a *curriculum*, a schedule
that changes what the loss emphasizes during optimization: the
growing-string-like curriculum of Hegazy et al., 2026, Supplementary
Note D, which describes it in words. The formula (2) is popcornn's own.
The built-in envelope functions:

| `name` | $e(s)$ | Parameters |
| --- | --- | --- |
| `sine` | $(1 - \cos \pi s)/2$ | none |
| `poly` | $s^p$ | `order` $p > 0$, default 1 |
| `gauss` | $\exp(-16 (1 - s)^2/\sigma) - (1 - s)\exp(-16/\sigma)$ | `variance` $\sigma > 0$, required |
| `sine_gauss` | the product of `sine` and `gauss` | `variance`, required |

Despite its name, `variance` is a width parameter, not the variance of the
Gaussian: $\exp(-16(1-s)^2/\sigma) = \exp\!\big(-(1-s)^2 / (2 \cdot \sigma/32)\big)$,
so the Gaussian's variance in $s$ is $\sigma/32$ (standard deviation
$\sqrt{\sigma/32}$), and $\sigma/128$ in $t$ for an integral from 0 to 1.

`sine` is smooth at $t_m$. `poly` has a corner there (and `gauss` a tiny
one, of size $e^{-16/\sigma}$), which costs the adaptive quadrature extra
refinement. The weight depends on $t$ alone, so the gradient is
$\int w(t)\, \partial L/\partial\theta\, \mathrm{d}t$. It weights only the
path integral, not the TS losses. Set it in `integrator_params`:

```yaml
integrator_params:
  path_integrand_names: pvre
  integration_envelope:
    name: sine
    strength: 1000.0
    schedulers:
      strength: {name: anneal, end_value: 0.0, total_iters: 100, shape: cosine}
```

`strength` and the envelope's parameters (`order`, `variance`) can each be
scheduled, and the metrics file logs them as
`integration_envelope_<parameter>`. A schedule that takes `strength` below
0, or `order` or `variance` to 0 or below, raises `ValueError` at the next
integral. With `track_loss` on, the reported loss is the weighted integral
(2), and the convergence check reads the gradient of (2), so see
{ref}`convergence-waits-for-the-schedules` and
{ref}`when-eq-2-does-not-apply`. To write your own envelope function, see
{ref}`custom-envelopes`.

### Example: an envelope that grows from the endpoints

The config above is a curriculum analogous to the growing string method
(GSM; Peters, Heyden, Bell and Chakraborty, 2004, *J. Chem. Phys.* 120,
7877, [doi:10.1063/1.1691018](https://doi.org/10.1063/1.1691018)). GSM
starts from two short strings at the reactant and the product, adds images
at their free ends and relaxes them, and so grows the two strings toward
each other until they join. Here, while `strength` is large, the weight is
near 1 only close to the endpoints and near $1/(1+\lambda)$ elsewhere, so
the gradient comes mostly from the two ends of the path. As `strength` is
annealed to 0, the well-weighted part grows inward from both ends until it
covers the whole path. For the `sine` envelope, $w > 1/2$ exactly where
$\lambda\, e(s) < 1$, that is, for

$$
s < s_{1/2} = \frac{1}{\pi} \arccos\!\left(1 - \frac{2}{\lambda}\right)
\quad (\lambda \geq 1),
\tag{3}
$$

so on $[0, 1]$ each end has $w > 1/2$ over a width $s_{1/2}/2$ in $t$:

| `strength` $\lambda$ | 1000 | 100 | 10 | 4 | 2 | 1 |
| --- | --- | --- | --- | --- | --- | --- |
| Width of each end with $w > 1/2$ | 0.010 | 0.032 | 0.102 | 0.167 | 0.250 | 0.500 (all) |

The analogy stops there. GSM adds images, and only the images that exist
are optimized. Here the path is continuous and complete from the start,
every point moves at every iteration (the middle only more slowly), and the
growth follows the `strength` schedule rather than the convergence of the
strings' ends.
