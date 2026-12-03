# Paths

The path is built by {func}`~popcornn.paths.get_path` from `path_params`:
`name` picks the class below, and every other key is passed to that class's
constructor. {ref}`available-representations` compares them.

```{eval-rst}
.. autosummary::
   :toctree: generated

   ~popcornn.paths.get_path
   ~popcornn.paths.MLPpath
   ~popcornn.paths.LinearPath
   ~popcornn.paths.PlantedSoftmaxPath
   ~popcornn.paths.SoftOneHotPath
```

## Base class

Every path is a {class}`~popcornn.paths.base_path.BasePath`, which evaluates
the path and its potential at values of the path parameter `t` and runs the
TS search. Subclass it to add a representation of your own (see
{ref}`adding-your-own-path-representation`).

```{eval-rst}
.. autosummary::
   :toctree: generated

   ~popcornn.paths.base_path.BasePath
   ~popcornn.paths.base_path.PathOutput
```
