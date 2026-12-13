# Optimization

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

The optional TS losses, set with {confval}`optimizer_params.ts_time_loss` and
{confval}`optimizer_params.ts_region_loss`, are documented on the
{doc}`losses page <losses>`.

## Starting path

With intermediate images, `Popcornn` fits the path through them before the
first stage.

```{eval-rst}
.. autosummary::
   :toctree: generated

   ~popcornn.optimization.initialize_path
   ~popcornn.optimization.randomly_initialize_path
```
