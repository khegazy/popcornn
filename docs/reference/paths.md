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

Every path is a {class}`~popcornn.path.base_path.BasePath`, which evaluates
the path and its potential at values of the path parameter `t` and runs the
TS search. Subclass it and register it with the decorator
{func}`~popcornn.path.register_path` to use a representation of your own by
name (see {ref}`adding-your-own-path-representation`).

```{eval-rst}
.. autosummary::
   :toctree: generated

   ~popcornn.path.base_path.BasePath
   ~popcornn.path.base_path.PathOutput
   ~popcornn.path.register_path
   ~popcornn.path.base_path.PATHS
   ~popcornn.path.base_path.BUILTIN_PATHS
```
