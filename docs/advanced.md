# Advanced

Topics beyond a first run: several stages, schedules of the loss weights
and the learning rate, the integration envelope, the transition-state (TS)
losses, how the TS is found, and the progress output. Throughout, `t` is
the path parameter, a number from 0 (reactant) to 1 (product) that labels
points along the path; it is not physical time.

## Multi-stage optimization

`Popcornn.optimize_path` accepts any number of stage dicts. Each stage
starts from the path the previous one ended with, and builds its own
potential, integrator and optimizer. The common pattern is a stage that
removes atom clashes, followed by a stage on a machine-learned interatomic
potential (MLIP) that finds the TS. This is `examples/configs/gg3.yaml`
written in Python, with `mep` a `Popcornn` object built from the images:

```python
mep.optimize_path(
    {
        # stage 1: cheap repulsive geodesic interpolation
        "potential_params": {"name": "repel"},
        "integrator_params": {"path_integrand_names": "geodesic", "rtol": 1.0},
        "optimizer_params": {
            "optimizer": {"name": "adam", "lr": 0.01},
            "threshold": 0.1,
        },
        "num_optimizer_iterations": 1000,
        "track_ts": False,  # no TS search while interpolating
    },
    {
        # stage 2: MLIP-driven TS search
        "potential_params": {
            "name": "uma",
            "model_name": "uma-s-1p1",
            "task_name": "omol",
        },
        "integrator_params": {"path_integrand_names": "pvre", "rtol": 1.0},
        "optimizer_params": {
            "optimizer": {"name": "adam", "lr": 0.01},
            "threshold": 0.1,
        },
        "num_optimizer_iterations": 1000,
    },
)
```

You can chain more stages, for example to switch integrands, lower the
learning rate, or change potentials. The path's network parameters carry
over from stage to stage; everything else, including the schedules and the
batch size the integrator found, starts again in each stage.

### Choice of stage-2 loss

The example configurations use `pvre` in the stage that finds the TS, with
the `threshold` of [Convergence](convergence.md); use it. Two smooth
variants exist, but neither has a tested convergence threshold:

- **`pvre_pseudo_huber`** has no corner where $\mathrm{d}E/\mathrm{d}t$
  changes sign, so the adaptive quadrature (numerical integration that
  places more points where the integrand changes quickly) does not refine
  around the peaks and dips of the energy. popcornn's estimate of its
  `threshold` is not validated and failed at the default $\delta$ in the
  developers' test (see
  [Convergence](convergence.md#a-smooth-alternative-pvre_pseudo_huber)).
- **`pvre_squared`** is smooth too, but its slope with respect to
  $\mathrm{d}E/\mathrm{d}t$ fades as $\mathrm{d}E/\mathrm{d}t \to 0$, so
  progress slows near the end. Using it as a first stage before `pvre` is
  an untested idea.

See [Loss functions](loss-functions.md) for all integrands.

## Schedulers

A *scheduler* is a rule that changes a value once per iteration
(optimizer step), for example a learning rate that decays, or a loss
weight that ramps up. The *learning rate* is the size of each optimizer
step in the path's parameters. One mechanism schedules every value
popcornn can change during a stage:

| Value | Where its schedulers go |
| --- | --- |
| The learning rate | `optimizer_params.lr_scheduler` |
| The scale of each path-integral term | `integrator_params.path_integrand_schedulers`, keyed by integrand name |
| The scale of each TS-loss term | `schedulers` inside `optimizer_params.ts_time_loss`, keyed by name |
| The scale of each TS-region-loss term | `schedulers` inside `optimizer_params.ts_region_loss`, keyed by name |
| The integration envelope's parameters | `schedulers` inside `integrator_params.integration_envelope`, keyed by parameter |

Each scheduler is a dict `{name: <class>, <argument>: <value>, ...}`.
`name` is any class of
[`torch.optim.lr_scheduler`](https://pytorch.org/docs/stable/optim.html#how-to-adjust-learning-rate),
case-insensitive (`cosineannealinglr`, `steplr`, `sequentiallr`, …),
popcornn's `anneal` (below), or a class you add with
`register_scheduler` (see [Custom schedulers](#custom-schedulers)). Every
other key is passed to the class's constructor as a keyword argument, so
each class takes its own arguments: `T_max` and `eta_min` for
`cosineannealinglr`, `step_size` and `gamma` for `steplr`, `milestones`
for `multisteplr`, and so on, as in the torch documentation. The one
argument popcornn supplies is `optimizer`. A scheduled value starts from its configured value, the
scale or the parameter, and changes the way a learning rate would: for
example `{name: cosineannealinglr, T_max: 100}` takes a scale from its
configured value to 0 over 100 steps. A loss weight or envelope
parameter is held as the learning rate of a stand-in optimizer that moves
nothing, which is how every torch class can drive it.

Details:

- **When values change.** The first iteration of a stage uses the
  configured values (for example `path_integrand_scales`). At the end of
  every iteration, after the path's parameters are updated, each
  scheduler advances by one step, so the next iteration uses the next
  value. With a scale of 1.0 and `{name: anneal, end_value: 0.0,
  total_iters: 4}`, the iterations use:

  | Iteration | 0 | 1 | 2 | 3 | 4 | 5 | … |
  | --- | --- | --- | --- | --- | --- | --- | --- |
  | Scale | 1.0 | 0.75 | 0.5 | 0.25 | 0.0 | 0.0 | 0.0 |

  Schedulers advance on every iteration, including those where a TS loss
  is skipped because the path has no TS. The metrics file logs each
  iteration's values (see [Logging](#logging-per-iteration-state)).
- **Each stage restarts its schedules**, from the stage's own settings.
- **`anneal`** goes from the configured value to `end_value` in
  `total_iters` steps, then holds: `{name: anneal, end_value: 1.0,
  total_iters: 100, shape: linear}` (`shape` is `linear`, the default,
  or `cosine`). It fills two gaps in torch: `linearlr` only scales by
  factors in (0, 1], so it cannot ramp a weight up from 0, and
  `cosineannealinglr` rises again after `T_max`.
- **`sequentiallr` and `chainedscheduler`** take `schedulers` as a list
  of scheduler dicts. In `sequentiallr`, each scheduler after the first
  starts again from the configured value at its milestone (torch's
  behavior), and a nested `sequentiallr` or `chainedscheduler` can only
  come first: torch cannot hand over to one. `chainedscheduler` applies
  every scheduler to the value of the previous step, so it cannot hold
  `anneal`, `onecyclelr`, `cycliclr`, `cosineannealingwarmrestarts` or
  `lambdalr`, which set the value outright and so undo the others.
  Building the stage raises `ValueError` for either.
- **`cycliclr` and `onecyclelr`** set the value from their own
  `base_lr` and `max_lr` and ignore the configured one. A scheduled loss
  weight stops stepping at its finish step, so `onecyclelr` then holds
  its last value. torch's own `onecyclelr` raises if stepped past
  `total_steps`, which still applies to a learning-rate scheduler and to
  a `onecyclelr` that is not last in a `sequentiallr`: give each at least
  as many steps as it runs.
- **Not supported:** `reducelronplateau`, which steps on a measured
  loss rather than once per step.
- **Arguments that are Python functions** (`lr_lambda` of `lambdalr` and
  `multiplicativelr`, `scale_fn` of `cycliclr`) can be given from
  Python, but not from a YAML file. To use such a schedule from YAML,
  write it as a [custom scheduler](#custom-schedulers) and refer to it by
  name.
- **Numbers in YAML.** popcornn's YAML loader (`import_run_config`, used by
  `examples/run.py`) reads `1e-5` as a number. Plain PyYAML
  (`yaml.safe_load`) reads it as the string `"1e-5"`, which torch then
  rejects or misuses; write `1.0e-5` if you load configs that way.
- **`constantlr` with `factor: 0`** raises `ZeroDivisionError` inside
  torch when it ends. To turn a weight off and then on, put it inside
  `sequentiallr`, which hands over before it ends (example below).
- **Convergence waits for the schedules.** The convergence check
  (`optimizer_params.threshold`: the stage stops once the norm of the
  path integral's gradient stays below it for `patience` iterations)
  reads a gradient that the schedules change; while a large
  integration-envelope `strength` shrinks the middle of the path, for example,
  the norm is small without the path having converged. So iterations
  count toward convergence only from the step at which every scheduled
  loss weight and integration-envelope parameter has stopped changing, its
  *finish step*. The weights of the TS losses count too: they are not
  in the gradient the check reads, but they steer the path.
  The finish steps are:

  | Scheduler | Finish step |
  | --- | --- |
  | `anneal`, `constantlr`, `linearlr`, `polynomiallr` | `total_iters` |
  | `multisteplr` | its last milestone |
  | `onecyclelr` | `total_steps` − 1 |
  | `sequentiallr` | its last milestone (0 with one scheduler) + the finish step of its last scheduler |
  | `chainedscheduler` | the latest finish step of its schedulers |
  | none (constant value) | 0 |

  The others have none: `cosineannealinglr` is periodic (it returns to
  the configured value at step `2 T_max`), `cosineannealingwarmrestarts`
  and `cycliclr` repeat, `steplr` and `exponentiallr` change forever,
  and popcornn cannot read `lambdalr`, `multiplicativelr` or a
  [custom scheduler](#custom-schedulers). With any of these and a
  `threshold`, set `optimizer_params.start_threshold_after`, the
  iteration (counting from 0) from which the check runs; building the
  stage raises `ValueError` without it. `start_threshold_after` can also
  be given with finish steps known, and then wins. The learning-rate
  scheduler does not count: it changes the step size, not the loss. The
  stage-start line shows the check's start, for example
  `threshold=1.0e-01 from iter 100`. When the check would start at or
  after `num_optimizer_iterations`, it can never end the stage early,
  and building the stage logs a warning.

### Examples

Ramp `vre` in alongside `pvre` near the end of a 600-iteration stage,
which keeps `pvre`'s speed but resolves local minima along the path
(Hegazy et al., arXiv:2611.22272 (2026), Supplementary Note D). The
weight of `vre` is 0 up to iteration 400 and reaches 0.1 at iteration
500, the schedule's finish step, so the convergence check runs from
iteration 500 on; a stage of 500 iterations or fewer could never stop
early. With `vre` in the loss, the `threshold` of
[Convergence](convergence.md) no longer follows from a target force (see
[When Eq. (2) does not apply](convergence.md#when-eq-2-does-not-apply)).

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

popcornn's `linear` and `cosine` schedulers (`start_value`, `end_value`,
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

### Custom schedulers

Write a subclass of `torch.optim.lr_scheduler.LRScheduler` and register
it under a name. Its constructor takes the optimizer as `optimizer`,
then its own arguments, which are the other keys of the scheduler dict.
Its `get_lr()` returns one value per parameter group (popcornn's
stand-in optimizer has one); `self.last_epoch` is the step, starting
from 0, and `self.base_lrs` holds the configured values.

```python
from torch.optim.lr_scheduler import LRScheduler
from popcornn.tools import register_scheduler


class ExponentialRamp(LRScheduler):
    """From the configured value toward target, closing a fraction rate per step."""

    def __init__(self, optimizer, target, rate):
        self.target, self.rate = target, rate
        super().__init__(optimizer)

    def get_lr(self):
        remaining = (1 - self.rate) ** self.last_epoch
        return [
            self.target + (base - self.target) * remaining for base in self.base_lrs
        ]


register_scheduler("exponential_ramp", ExponentialRamp)
```

Then use it by name, from Python or YAML, anywhere a scheduler goes.
popcornn cannot tell when a registered scheduler stops changing (its
finish step; see "Convergence waits for the schedules" in
[Schedulers](#schedulers)). So a stage that schedules a loss weight or
an integration-envelope parameter with it and sets `threshold` must also
set `optimizer_params.start_threshold_after`; without it, building the
stage raises `ValueError` ("The schedules of ['path_scale_vre'] have no
step after which they stop changing ..."). Here `vre` ramps from 0
toward 0.1 and is within 1% of it after 100 steps
($0.95^{100} \approx 0.006$), so the check starts there:

```yaml
integrator_params:
  path_integrand_names: [pvre, vre]
  path_integrand_scales: [1.0, 0.0]
  path_integrand_schedulers:
    vre: {name: exponential_ramp, target: 0.1, rate: 0.05}
optimizer_params:
  optimizer: {name: adam, lr: 0.01}
  threshold: 0.1
  start_threshold_after: 100
```

A registered learning-rate scheduler (`lr_scheduler`) needs no
`start_threshold_after`, since the learning rate does not count toward
the finish step.

A built-in name (`anneal`, or a torch class) cannot be registered;
registering one of your names again replaces it and logs a warning.
Register before `Popcornn.optimize_path` (or, if you build a
`PathIntegrator` or `PathOptimizer` yourself, before building it).

## Integration envelope

An **integration envelope** is a weight on the path integral that
depends on `t`. With one set, the path integral becomes

$$
\mathcal{L} = \int_{t_0}^{t_1} w(t)\, L(t)\, dt, \qquad
w(t) = \frac{1}{1 + \lambda\, e(s)}, \qquad
s = 1 - \frac{|t - t_m|}{(t_1 - t_0)/2},
\tag{2}
$$

where $L(t)$ is the weighted sum of the path integrands, $t_0, t_1$ are
the integration bounds (0 and 1), $t_m = (t_0 + t_1)/2$ their midpoint,
$\lambda$ the `strength`, and $s$ runs from 0 at the bounds to 1 at
$t_m$. The envelope function $e$ is 0 at $s = 0$ and 1 at $s = 1$, so
$w$ is 1 at the bounds and $1/(1 + \lambda)$ at $t_m$: the ends of the
path are weighted more than its middle. Scheduling `strength` to 0 ends
with every `t` weighted evenly. This makes the envelope a *curriculum*, a
schedule that changes what the loss emphasizes during optimization: the
growing-string-like curriculum of Hegazy et al., 2026,
[arXiv:2611.22272](https://arxiv.org/abs/2611.22272), Supplementary
Note D, which describes it in words. The formula (2) is popcornn's own.
The built-in envelope functions:

| `name` | $e(s)$ | Parameters |
| --- | --- | --- |
| `sine` | $(1 - \cos \pi s)/2$ | none |
| `poly` | $s^p$ | `order` $p > 0$, default 1 |
| `gauss` | $\exp(-16 (1 - s)^2/\sigma) - (1 - s)\exp(-16/\sigma)$ | `variance` $\sigma > 0$, required |
| `sine_gauss` | the product of `sine` and `gauss` | `variance`, required |

Despite its name, `variance` is a width parameter, not the variance of
the Gaussian: $\exp(-16(1-s)^2/\sigma) = \exp\!\big(-(1-s)^2 / (2 \cdot \sigma/32)\big)$,
so the Gaussian's variance in $s$ is $\sigma/32$ (standard deviation
$\sqrt{\sigma/32}$), and $\sigma/128$ in $t$ for an integral from 0 to 1.

`sine` is smooth at $t_m$. `poly` has a corner there (and `gauss` a tiny
one, of size $e^{-16/\sigma}$), which costs the adaptive quadrature
extra refinement. The weight depends on $t$ alone, so the gradient is
$\int w(t)\, \partial L/\partial\theta\, dt$. It weights only the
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

`strength` and the envelope's parameters (`order`, `variance`) can each
be scheduled, and the metrics file logs them as
`integration_envelope_<parameter>`. A schedule that takes `strength`
below 0, or `order` or `variance` to 0 or below, raises `ValueError` at
the next integral. With `track_loss` on, the reported loss is the
weighted integral (2), and the convergence check reads the gradient of
(2), so see the note on convergence above.

### Example: an envelope that grows from the endpoints

The config above is a curriculum analogous to the growing string method
(GSM; Peters, Heyden, Bell and Chakraborty, 2004, *J. Chem. Phys.* 120,
7877, [doi:10.1063/1.1691018](https://doi.org/10.1063/1.1691018)). GSM starts from two short strings at the reactant and the
product, adds images at their free ends and relaxes them, and so grows
the two strings toward each other until they join. Here, while
`strength` is large, the weight is near 1 only close to the endpoints
and near $1/(1+\lambda)$ elsewhere, so the gradient comes mostly from
the two ends of the path. As `strength` is annealed to 0, the
well-weighted part grows inward from both ends until it covers the
whole path. For the `sine` envelope, $w > 1/2$ exactly where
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

The analogy stops there. GSM adds images, and only the images that
exist are optimized. Here the path is continuous and complete from the
start, every point moves at every iteration (the middle only more
slowly), and the growth follows the `strength` schedule rather than the
convergence of the strings' ends.

### Custom envelopes

An integration envelope's function is a Python function `e(s, ...)` of
the tensor `s` in $[0, 1]$, with $e(0) = 0$ and $e(1) = 1$, returning a
tensor of the shape of `s`. Its arguments after `s` are its parameters:
each is set in `integration_envelope` by name, can be scheduled, and is
logged as `integration_envelope_<parameter>`; one without a default is
required. Raise `ValueError` to reject a parameter value. Register it
under a name:

```python
from popcornn.tools import register_integration_envelope


def smoothstep(s, sharpness=1.0):
    """3 s^2 - 2 s^3, raised to sharpness."""
    if sharpness <= 0:
        raise ValueError(f"sharpness must be > 0; it is {sharpness}.")
    return (3 * s**2 - 2 * s**3) ** sharpness


register_integration_envelope("smoothstep", smoothstep)
```

```yaml
integrator_params:
  integration_envelope:
    name: smoothstep
    strength: 100.0
    sharpness: 2.0
    schedulers:
      strength: {name: anneal, end_value: 0.0, total_iters: 100}
```

Whenever the weight is built or evaluated, popcornn checks that the
envelope returns a tensor of the shape of `s` with $e(0) = 0$ and
$e(1) = 1$ (to $10^{-10}$), and raises `ValueError` if not; your
envelope's own `ValueError` for a parameter value, scheduled values
included, reaches you the same way. A parameter cannot be named
`name`, `strength` or `schedulers`, an envelope cannot take `*args`
or `**kwargs`, and a built-in name cannot be registered; registering one
of your names again replaces it and logs a warning. The built-in
envelopes are the functions `sine_envelope`, `poly_envelope`,
`gauss_envelope` and `sine_gauss_envelope` in `popcornn.tools.integrand`.

## Transition-state losses

The **TS loss** is an extra loss evaluated at the path parameter
$t_\text{TS}$ of the TS that each iteration's TS search finds (Hegazy et
al., 2026, [arXiv:2611.22272](https://arxiv.org/abs/2611.22272),
Supplementary Note B.5, Eq. B47, with one integrand; popcornn allows a
weighted sum):

$$L_\text{TS} = \sum_j w_j\, \ell_j\big(x(t_\text{TS})\big),$$

where $\ell_j$ are integrands, built-in or
[your own](custom-integrands.md), and $w_j$ their weights (constant unless
scheduled). Set
them with the `ts_time_loss` dict of a stage's `optimizer_params`:

```yaml
optimizer_params:
  optimizer: {name: adam, lr: 5.0e-3}
  ts_time_loss:
    names: [F_mag]  # or [E], or [E, F_mag]
    scales: [1.0]  # default: all 1.0
    kwargs: {}  # default: none; constructor arguments per name
    schedulers: {}  # default: none; a scheduler per name, see Schedulers
```

The TS loss's integrands can also read `reactant_energy` and
`product_energy`, the energies at $t = 0$ and $t = 1$ from the TS search,
so a loss on the barrier is possible; see
[Custom integrands](custom-integrands.md#the-variables).

`F_mag` lowers the force magnitude at the TS; `E` lowers the energy
there. Each iteration, $t_\text{TS}$ comes from that iteration's TS
search and is held fixed, so no gradient flows through the search. The
gradient of $L_\text{TS}$ is added to the path integral's gradient
before the optimizer step. The paper reports that in its tests the TS
losses made the path converge faster but to worse paths, often of
multi-step reactions, so it did not use them, and suggests turning them on
near the end of the optimization (Supplementary Notes B.5 and D; the
`sequentiallr` example in [Schedulers](#examples) does this). Details:

- **Convergence ignores it.** The `threshold` check reads only the path
  integral's gradient norm. At the optimum of the combined loss, that
  norm equals the norm of the TS loss's gradient, which is generally not
  zero, so a large TS weight can keep a stage from converging. This is
  most likely with `F_mag`: $|F|$ has a corner at the saddle, so its
  gradient need not shrink as the path approaches the saddle.
- **It needs `track_ts`** on in the stage; otherwise building the stage
  raises `ValueError`.
- **No TS, no loss.** On an iteration whose path has no TS, the TS loss
  is skipped. The first skip of a stage logs a warning; every skip is
  counted in the metrics field `ts_loss_skips`.
- **Weights can be scheduled** with `schedulers`, keyed by name (see
  [Schedulers](#schedulers)). On an iteration where every weight is 0,
  the loss is not evaluated.

### TS region loss

The **TS region loss** integrates the integrands over a window
$[t_i, t_f]$ around $t_\text{TS}$, instead of evaluating them at one
point (Hegazy et al., 2026, Supplementary Note B.5, Eq. B48, with one
integrand):

$$L_\text{TSR} = \sum_j w_j \int_{t_i}^{t_f} \ell_j\big(x(t)\big)\,dt, \qquad t_i < t_\text{TS} < t_f.$$

The paper suggests `E` (to lower the energy of the highest stretch of
the path, so that the TS stands out from nearby structures of similar
energy) and `F_mag`, and does not say how wide the window is. popcornn
offers four window definitions; a stage picks one with the `window` of
its `ts_region_loss` dict:

```yaml
optimizer_params:
  optimizer: {name: adam, lr: 5.0e-3}
  ts_region_loss:
    names: [E]  # or [F_mag], or [E, F_mag]
    scales: [1.0]  # default: all 1.0
    window: {name: fixed, half_width: 0.02}  # required
    kwargs: {}  # default: none; constructor arguments per name
    schedulers: {}  # default: none; a scheduler per name, see Schedulers
    rtol: 1.0e-2  # default
    atol: 0.0  # default
```

Its integrands, built-in or [your own](custom-integrands.md), read the
same variables as the path integral's.

| `name` | Parameter | Window |
| --- | --- | --- |
| `fixed` | `half_width` $h > 0$ | $[t_\text{TS} - h,\ t_\text{TS} + h]$, clipped to $[0, 1]$. |
| `samples` | `n_samples` $k \ge 1$, an integer | From the $k$-th quadrature node of the iteration's path integral below $t_\text{TS}$ to the $k$-th above it. A side with fewer than $k$ nodes ends at its endpoint. |
| `energy` | `delta_energy` $\Delta E > 0$ | The stretch around $t_\text{TS}$ where $E \ge E_\text{TS} - \Delta E$. On each side, the bound is where the energy, interpolated linearly from $t_\text{TS}$ through the iteration's quadrature nodes, first drops below $E_\text{TS} - \Delta E$; a side with no node below it ends at its endpoint. |
| `barrier_fraction` | `fraction` $\alpha$, with $0 < \alpha \le 1$ | As `energy`, with $\Delta E = \alpha\,\big(E_\text{TS} - \max(E_R, E_P)\big)$: a fraction of the smaller of the two barriers. With $\alpha < 1$, $E_\text{TS} - \Delta E$ is then above both endpoint energies, so the window ends before an endpoint whenever a node on that side is below it. |

Details:

- **The window is held fixed** within an iteration. It comes from that
  iteration's TS search, and no gradient flows through it. A second
  integrator, with the stage's integrator settings but the region's own
  integrands and tolerances, integrates the gradient over the window and
  adds it to the path integral's gradient before the optimizer step. It
  uses the batch size the stage's integrator found (see
  [`max_batch`](memory-and-oom.md#2-max_batch)), and no integration
  envelope.
- **Tolerances.** As in the path integral, they are tested on each panel
  (see [Integrator tolerances](convergence.md#integrator-tolerances)).
  The default `rtol` of 0.01 is tighter than the path integral's 1. In the developers' tests on a converged Müller–Brown path, with `F_mag` and a
  `fixed` window of half-width 0.02, the region gradient was off by up
  to 19% at `rtol` 1 and by up to 2.3% at 0.01. A smaller `rtol` did not
  help: the corner of $|F|$ at the TS, inside the window, limits the
  accuracy, because `max_iter` caps how often a quadrature panel is
  split. With `integrate_gradient: false` the error reached 16%, since
  padaquad then checks the error of the loss integral, not of its
  gradient. In the same tests, the region integral took 7 to 77 extra
  quadrature points per iteration, against about 77 for the path
  integral.
- **Convergence ignores it**, as it ignores the TS loss, so a large
  weight, especially with `F_mag`, can keep a stage from converging.
- **The loss grows with the window's width**, since it is an integral.
  With the adaptive windows (`samples`, `energy`, `barrier_fraction`),
  the width, and so the effective weight, changes between iterations.
- **The window can jump.** The `samples` bounds move whenever the
  quadrature mesh changes, and every window follows $t_\text{TS}$, which
  can switch between two peaks of nearly equal energy.
- **It needs `track_ts`** on in the stage; otherwise building the stage
  raises `ValueError`. On an iteration whose path has no TS, both TS
  losses are skipped, and the skip is counted once in `ts_loss_skips`.
- Weights can be scheduled with `schedulers`, keyed by name (see
  [Schedulers](#schedulers)); on an iteration where every weight is 0,
  the loss is not evaluated.

### How the TS is found

The TS search (`path.ts_search`, run at every iteration and at the end of
each stage while `track_ts` is on) follows Hegazy et al., 2026,
Sec. 4.1.5, with three small differences that the code reference of
`BasePath.ts_search` lists. It reads the
energy and its slope `dE/dt` at the points where the integrator already
evaluated the path (the quadrature points), so it adds only one small
evaluation of the path. It finds every **peak** of the energy strictly
between the endpoints (where `dE/dt` goes from positive to zero or
negative between two neighboring points), interpolates $t$ linearly to
`dE/dt = 0` inside each, evaluates the path and potential again at every
peak and at both endpoints in one call, and keeps the peak with the
highest of these energies. Consequences:

- On a path with several peaks, the peaks are ranked by their energies
  evaluated again at the interpolated $t$, not by the sampled energies,
  so the highest barrier is the one reported. Dips (energy minima) are
  never candidates.
- An endpoint is never the TS. The TS must be strictly higher in energy
  than both the reactant ($t = 0$) and the product ($t = 1$). A path
  with no peak, or whose highest peak is not higher than both endpoints,
  has **no TS**. Between two distinct relaxed minima every path has such a
  peak, so no TS usually means an endpoint is not a minimum of the potential
  used (see [Input structures](structures.md#endpoints-must-be-minima)) or
  the last stage ran with `track_ts: false`
  (see [Getting started](getting-started.md#when-there-is-no-ts)).
- Samples at exactly $t = 0$ or $t = 1$ are not scanned: an endpoint
  cannot be the TS, and at an endpoint that is a minimum of the
  potential, as it should be, `dE/dt` is zero up to rounding, so its
  sign is noise.

With a TS, the search sets `path.ts_time` (its $t$), `path.ts_energy`
(eV), `path.ts_force` (eV/Å), `path.ts_force_mag` (for atomic systems the
largest force on any one atom, often called fmax, which is what NEB and
Sella usually stop on; for the analytic potentials the norm of the whole
force; not the `force` column, which is the Euclidean norm over all
coordinates), `path.barrier`
($E_\text{TS} - E_R$, positive, eV) and `path.endpoint_energies` (the
energies at $t = 0$ and $t = 1$ that the TS was compared with). Without
one, these six are `None` and `Popcornn.get_ts()` raises `ValueError`.
Every search also sets `path.n_peaks`, the number of peaks found. The
extra evaluation has $2 + n_\text{peaks}$ points, usually 3.

## Logging per-iteration state

Every run prints a progress table to the screen (stdout): one header at
stage start, one row per iteration, plus the convergence and stage-end
lines. Columns: `iter / step_s / loss / grad / ts_loss / ts_grad / tsr_loss / tsr_grad / tsr_t_i / tsr_t_f / barrier / force / ts_time / peaks`.
`step_s` is the iteration's wall-clock time in seconds, `grad` the
gradient norm that the convergence check reads (see
[Convergence](convergence.md)), `barrier` the potential energy of the TS
above the reactant on the stage's potential (eV for atomistic
potentials; an energy difference on that potential, not a free energy,
so not directly comparable with a measured activation energy), `force`
the Euclidean norm of the force at the TS over all coordinates (not the
largest force on one atom), and `peaks` the number of energy peaks the
TS search found. An empty value prints as `—`.
The table is on by default, with no setup needed. It is written through Python's
standard `logging` module, at INFO, on loggers named `popcornn.*`.
Two `Popcornn` constructor arguments control where it goes:

- `log_file="run.log"` also writes the table to that file. The file is
  appended to, so a re-run adds to it; its folder is created if needed.
- `quiet=True` stops the screen output. With `log_file` set, the table
  then goes only to the file.

While it runs, popcornn attaches its own handlers to the `popcornn`
logger and turns off propagation to the root logger, so a root handler
(fairchem attaches one when UMA is imported) cannot print the table a
second time. Everything is removed again when the constructor or
`optimize_path` returns. A level you set yourself is respected:
`logging.getLogger("popcornn").setLevel(logging.DEBUG)` also shows the
path summary and the progress of the initial path fit, and
`logging.WARNING` hides the table.

To handle the output with your own logging configuration (for example
Hydra's job log), pass `quiet=True` and no `log_file`: popcornn then
attaches nothing, and the records follow your configuration. If you
call `logging.config.dictConfig` after importing popcornn, pass
`disable_existing_loggers=False`, otherwise it disables popcornn's loggers.

For a record of the numbers that a script can read, pass `log_path=<dir>`
to the `Popcornn` constructor. Each stage `i` writes one line of JSON per
iteration (the JSON Lines format) to `<dir>/stage_<i>_metrics.jsonl`,
overwriting a file of the same name. The fields:

```
iter, loss, grad_norm, ts_loss, ts_grad_norm, tsr_loss, tsr_grad_norm, tsr_t_i, tsr_t_f, ts_loss_skips, lr, <scheduled values>, step_s, wall_s, converged, barrier, ts_force_norm, ts_time, n_peaks
```

`step_s` is the iteration's time and `wall_s` the time since the stage
started, in seconds; `converged` is whether the convergence check has
fired. `lr` and the scheduled values are those the iteration used. The
scheduled values are every weight and parameter that a
[scheduler](#schedulers) can change, scheduled or not:
`path_scale_<name>` for each path integrand, `ts_scale_<name>` and
`tsr_scale_<name>` for each integrand of the TS loss and the TS region
loss, and `integration_envelope_strength` (with `integration_envelope_order`
or `integration_envelope_variance`) when the stage has an integration
envelope.

Rows are flushed each iteration so a killed run still leaves a valid
file. The `barrier`, `ts_force_norm`, `ts_time` and `n_peaks` fields are
non-null only in stages with `track_ts` on, and `barrier`,
`ts_force_norm` and `ts_time` are also null on an iteration whose path
has no TS; the `loss` field
is non-null only when `track_loss=True` was passed. `ts_loss` and
`ts_grad_norm` (the TS loss's value and the norm of its gradient; the
`ts_loss` and `ts_grad` table columns) are null when the stage has no
TS loss, when all its weights are 0 at that iteration (for example before
a scheduled weight ramps up), or when the path has no TS, and `ts_loss_skips` counts the
iterations of the stage so far on which the TS losses were skipped.
`tsr_loss`, `tsr_grad_norm`, `tsr_t_i` and `tsr_t_f` (the TS region
loss's value, the norm of its gradient, and its window; the `tsr_*`
table columns) are null in the same cases for the TS region loss (none
set, all its weights 0 at that iteration, or no TS), and `tsr_loss` also
when `track_loss` is off.

At the end of each stage with `track_ts` on, after the last iteration,
popcornn integrates the path once more and runs one more TS search, so
that the stage-end line and `get_ts()` describe the final path. That
integral uses the stage's `rtol` and `atol`, unless the stage sets
`ts_search_rtol` or `ts_search_atol` (see
[`optimization_params`](configuration.md#optimization_params)). The
stage-end line reports
the barrier (eV) and the Euclidean norm of the force at the TS (eV/Å):

```
stage 0 done  iters=5  time=0.4s  time/iter=0.0878s  barrier=119.2379  ts_force_norm=86.1377
```

When the path has no TS, or the stage has `track_ts` off, both values
print as `—`. Compare `ts_force_norm` with the force you aimed for (see
[Convergence](convergence.md)).

## Custom path integrands

To use your own integrand in the path integral, the TS loss or the TS
region loss, see [Custom integrands](custom-integrands.md).

## Custom path / potential classes

See [Adding your own path representation](paths.md#adding-your-own-path-representation)
and [Adding your own potential](potentials.md#adding-your-own-potential).
