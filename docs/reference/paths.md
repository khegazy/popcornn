# Paths

The path is built by {func}`~popcornn.paths.get_path` from `path_params`:
`name` picks the class below, and every other key is passed to that class's
constructor. {ref}`available-representations` compares them.

```{eval-rst}
.. autosummary::
   :toctree: generated

   ~popcornn.paths.get_path
```

## Built-in paths

Each class is selected by its name in a configuration, which is the name of
its module in `popcornn/paths/`:

| Name | Class |
| --- | --- |
| `mlp` | {class}`~popcornn.paths.MLP` |
| `linear` | {class}`~popcornn.paths.Linear` |
| `soft_one_hot` | {class}`~popcornn.paths.SoftOneHot` |
| `planted_softmax` | {class}`~popcornn.paths.PlantedSoftmax` |

```{eval-rst}
.. autosummary::
   :toctree: generated

   ~popcornn.paths.MLP
   ~popcornn.paths.Linear
   ~popcornn.paths.PlantedSoftmax
   ~popcornn.paths.SoftOneHot
```

## Base class

Every path is a {class}`~popcornn.paths.base_path.BasePath`, which evaluates
the path and its potential at values of the path parameter `t` and runs the
TS search. Subclass it and register it with the decorator
{func}`~popcornn.paths.register_path` to use a representation of your own by
name (see {ref}`adding-your-own-path-representation`).

```{eval-rst}
.. autosummary::
   :toctree: generated

   ~popcornn.paths.base_path.BasePath
   ~popcornn.paths.base_path.PathOutput
   ~popcornn.paths.register_path
   ~popcornn.paths.base_path.PATHS
   ~popcornn.paths.base_path.BUILTIN_PATHS
```
