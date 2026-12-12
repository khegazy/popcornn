# Schedulers

A scheduler changes a value once per iteration: the learning rate, the
weight of a path loss, or a parameter of the integration envelope. Each is
set with a {ref}`scheduler dict <scheduler-dict>`, whose `name` is a key of
{data}`~popcornn.optimization.scheduler.SCHEDULERS`; see {ref}`schedulers` for
examples and {ref}`custom-schedulers` for adding your own.

## Built-in schedulers

A scheduler dict's `name` is matched without regard to case. The names are
those of `SCHEDULERS`: popcornn's own class, and every class of
`torch.optim.lr_scheduler` except `ReduceLROnPlateau`, which steps on a
measured loss and not once per iteration. A name is never taken by a class of
yours: `BUILTIN_SCHEDULERS` gives the class that defines each built-in.

| Name | Class |
| --- | --- |
| `anneal` | {class}`~popcornn.optimization.Anneal` |
| `lambdalr` | `torch.optim.lr_scheduler.LambdaLR` |
| `multiplicativelr` | `torch.optim.lr_scheduler.MultiplicativeLR` |
| `steplr` | `torch.optim.lr_scheduler.StepLR` |
| `multisteplr` | `torch.optim.lr_scheduler.MultiStepLR` |
| `constantlr` | `torch.optim.lr_scheduler.ConstantLR` |
| `linearlr` | `torch.optim.lr_scheduler.LinearLR` |
| `exponentiallr` | `torch.optim.lr_scheduler.ExponentialLR` |
| `sequentiallr` | `torch.optim.lr_scheduler.SequentialLR` |
| `polynomiallr` | `torch.optim.lr_scheduler.PolynomialLR` |
| `cosineannealinglr` | `torch.optim.lr_scheduler.CosineAnnealingLR` |
| `chainedscheduler` | `torch.optim.lr_scheduler.ChainedScheduler` |
| `cycliclr` | `torch.optim.lr_scheduler.CyclicLR` |
| `cosineannealingwarmrestarts` | `torch.optim.lr_scheduler.CosineAnnealingWarmRestarts` |
| `onecyclelr` | `torch.optim.lr_scheduler.OneCycleLR` |

## Your own schedulers

Subclass `torch.optim.lr_scheduler.LRScheduler` and register it with the
decorator {func}`~popcornn.optimization.register_scheduler` to use it by
name (see {ref}`custom-schedulers`).

```{eval-rst}
.. autosummary::
   :toctree: generated

   ~popcornn.optimization.Anneal
   ~popcornn.optimization.register_scheduler
   ~popcornn.optimization.scheduler.SCHEDULERS
   ~popcornn.optimization.scheduler.BUILTIN_SCHEDULERS
   ~popcornn.optimization.ScheduledValue
   ~popcornn.optimization.build_scheduler
```
