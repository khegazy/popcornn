# Paths

The path is built by {func}`~popcornn.path.get_path` from `path_params`:
`name` picks the class below, and every other key is passed to that class's
constructor. {ref}`available-representations` compares them.

```{eval-rst}
.. autosummary::
   :toctree: generated

   ~popcornn.path.get_path
```

## Built-in paths

Each class is selected by its name in a configuration, which is the name of
its module in `popcornn/path/`:

| Name | Class |
| --- | --- |
| `mlp` | {class}`~popcornn.path.MLP` |
| `linear` | {class}`~popcornn.path.Linear` |
| `soft_one_hot` | {class}`~popcornn.path.SoftOneHot` |
| `planted_softmax` | {class}`~popcornn.path.PlantedSoftmax` |

```{eval-rst}
.. autosummary::
   :toctree: generated

   ~popcornn.path.MLP
   ~popcornn.path.Linear
   ~popcornn.path.PlantedSoftmax
   ~popcornn.path.SoftOneHot
```

## Base class

Every path is a {class}`~popcornn.path.BasePath`, which evaluates
the path and its potential at values of the path parameter `t` and runs the
TS search. Subclass it and register it with the decorator
{func}`~popcornn.path.register_path` to use a representation of your own by
name (see {ref}`adding-your-own-path-representation`).

```{eval-rst}
.. autosummary::
   :toctree: generated

   ~popcornn.path.BasePath
   ~popcornn.path.PathOutput
   ~popcornn.path.register_path
   ~popcornn.path.base_path.PATHS
   ~popcornn.path.base_path.BUILTIN_PATHS
```

## The TS search

`BasePath` inherits the TS search, {meth}`~popcornn.path.BasePath.ts_search`,
from {class}`~popcornn.path.TSSearch`. It stores its result as `path.ts`, a
{class}`~popcornn.path.TSResult`, and reads a
{class}`~popcornn.path.SamplesCache` of energies along the path, which the
integrator records, or evaluates the path at the values of `t` that you give it
(see {ref}`how-the-ts-is-found`).

```{eval-rst}
.. autosummary::
   :toctree: generated

   ~popcornn.path.TSSearch
   ~popcornn.path.TSResult
   ~popcornn.path.SamplesCache
```
