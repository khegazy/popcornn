# Losses

A path loss is a quantity evaluated at each point of the path; the loss of a
stage is the integral over the path parameter `t` of a weighted sum of path
losses, chosen with {confval}`integrator_params.loss_names`.
{ref}`loss-functions` explains when to use which.

## Built-in losses

Each class is selected by its name in a configuration, and is the class that
`BUILTIN_LOSSES` gives for the name. The registries hold every name in lower
case, so `BUILTIN_LOSSES` and the unknown-name error list `e` and `f_mag` for
the names written `E` and `F_mag` here:

| Name | Class |
| --- | --- |
| `pvre` | {class}`~popcornn.loss.pVRE` |
| `pvre_pseudo_huber` | {class}`~popcornn.loss.pVREPseudoHuber` |
| `pvre_huber` | {class}`~popcornn.loss.pVREHuber` |
| `pvre_squared` | {class}`~popcornn.loss.pVRESquared` |
| `pvre_mag` | {class}`~popcornn.loss.pVREMag` |
| `vre` | {class}`~popcornn.loss.VRE` |
| `vre_error` | {class}`~popcornn.loss.VREError` |
| `geodesic` | {class}`~popcornn.loss.Geodesic` |
| `E` | {class}`~popcornn.loss.Energy` |
| `F_mag` | {class}`~popcornn.loss.ForceMagnitude` |

```{eval-rst}
.. autosummary::
   :toctree: generated

   ~popcornn.loss.pVRE
   ~popcornn.loss.pVREPseudoHuber
   ~popcornn.loss.pVREHuber
   ~popcornn.loss.pVRESquared
   ~popcornn.loss.pVREMag
   ~popcornn.loss.VRE
   ~popcornn.loss.VREError
   ~popcornn.loss.Geodesic
   ~popcornn.loss.Energy
   ~popcornn.loss.ForceMagnitude
```

## Your own losses

Subclass {class}`~popcornn.loss.BaseLoss` and register it with the decorator
{func}`~popcornn.loss.register_loss` to use it by name (see
{ref}`custom-losses`).

```{eval-rst}
.. autosummary::
   :toctree: generated

   ~popcornn.loss.BaseLoss
   ~popcornn.loss.register_loss
   ~popcornn.loss.base_loss.LOSSES
   ~popcornn.loss.base_loss.BUILTIN_LOSSES
   ~popcornn.loss.terms.LOSS_VARIABLES
```

(ts-loss-classes)=
## TS losses

Optional losses evaluated at, or around, the transition state (TS) that each
step's TS search finds, set with {confval}`optimizer_params.ts_time_loss` and
{confval}`optimizer_params.ts_region_loss` (see
{ref}`transition-state-losses`). {class}`~popcornn.optimization.PathOptimizer`
builds them from those settings and evaluates them after each TS search.
Each setting selects one class, and the settings of its dict
are that class's arguments:

| Setting | Class | Evaluates its path losses | Settings |
| --- | --- | --- | --- |
| `optimizer_params.ts_time_loss` | {class}`~popcornn.loss.TSTimeLoss` | At the TS, $t = t_\text{TS}$. | `names` (required), `scales`, `kwargs`, `schedulers`. |
| `optimizer_params.ts_region_loss` | {class}`~popcornn.loss.TSRegionLoss` | Integrated over a window around the TS. | The same, and `window` (required) and `rtol`, `atol`. The `name` of the window is `fixed`, `samples`, `energy` or `barrier_fraction`; {ref}`ts-region-loss` defines each. |

```{eval-rst}
.. autosummary::
   :toctree: generated

   ~popcornn.loss.TSTimeLoss
   ~popcornn.loss.TSRegionLoss
   ~popcornn.loss.TSLossResult
```

## Weighted sums of losses

The functions that turn the names, weights and arguments of a configuration
into weighted terms and evaluate their sum. The integrator and the TS losses
call them; call them yourself only to evaluate a loss outside a run.

```{eval-rst}
.. autosummary::
   :toctree: generated

   ~popcornn.loss.build_loss_terms
   ~popcornn.loss.LossTerm
   ~popcornn.loss.evaluate_loss_sum
```
