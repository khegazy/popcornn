# Schedulers

A scheduler changes a value once per iteration: the learning rate, the
weight of an integrand, or a parameter of the integration envelope. Each is
set with a {ref}`scheduler dict <scheduler-dict>`, whose `name` is a key of
{data}`~popcornn.tools.scheduler.SCHEDULERS`; see {ref}`schedulers` for
examples and {ref}`custom-schedulers` for adding your own.

```{eval-rst}
.. autosummary::
   :toctree: generated

   ~popcornn.tools.scheduler.Anneal
   ~popcornn.tools.register_scheduler
   ~popcornn.tools.scheduler.SCHEDULERS
   ~popcornn.tools.scheduler.BUILTIN_SCHEDULERS
   ~popcornn.tools.scheduler.ScheduledValue
   ~popcornn.tools.scheduler.build_scheduler
```
