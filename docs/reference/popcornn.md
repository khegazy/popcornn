# Run popcornn

{class}`~popcornn.Popcornn` is the entry point: build it from the images and
`path_params`, call {meth}`~popcornn.Popcornn.optimize_path` with one dict per
stage, and read the result with {meth}`~popcornn.Popcornn.get_discrete_path`
and {meth}`~popcornn.Popcornn.get_ts`. The keys of the constructor and of a
stage are documented on the {doc}`/configuration` page.
{func}`~popcornn.find_ts` does all of this in one call for `ase.Atoms` with
an ASE calculator attached, running the stages of
{func}`~popcornn.default_stages`.
{func}`~popcornn.tools.import_run_config` reads a YAML configuration into
those dicts, and {func}`~popcornn.tools.build_default_arg_parser` is the
command line of the example script `examples/run.py`.

```{eval-rst}
.. autosummary::
   :toctree: generated

   ~popcornn.Popcornn
   ~popcornn.find_ts
   ~popcornn.default_stages
   ~popcornn.tools.import_run_config
   ~popcornn.tools.build_default_arg_parser
```
