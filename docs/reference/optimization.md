# Optimization and TS losses

{class}`~popcornn.optimization.PathOptimizer` takes the optimizer steps of
one stage; `Popcornn` builds one per stage from the stage's
`optimizer_params`. Each step returns a
{class}`~popcornn.optimization.optimizer.StepLosses`.

```{eval-rst}
.. autosummary::
   :toctree: generated

   ~popcornn.optimization.PathOptimizer
   ~popcornn.optimization.optimizer.StepLosses
```

## TS losses

Optional losses evaluated at, or around, the transition state (TS) that each
step's TS search finds, set with {confval}`optimizer_params.ts_time_loss` and
{confval}`optimizer_params.ts_region_loss` (see
{ref}`transition-state-losses`).

```{eval-rst}
.. autosummary::
   :toctree: generated

   ~popcornn.optimization.ts_losses.TSTimeLoss
   ~popcornn.optimization.ts_losses.TSRegionLoss
   ~popcornn.optimization.ts_losses.TSLossResult
```

## Starting path

With intermediate images, `Popcornn` fits the path through them before the
first stage.

```{eval-rst}
.. autosummary::
   :toctree: generated

   ~popcornn.optimization.initialize_path
   ~popcornn.optimization.randomly_initialize_path
```
