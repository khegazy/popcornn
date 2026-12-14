# API reference

Every public class and function of popcornn, with one page each, generated
from the docstrings. Most runs need only {class}`~popcornn.Popcornn` and a
configuration: the meaning and default of every configuration key is on the
{doc}`/configuration` page. The pages below are for looking up a class's own
settings (for example the keys of one potential), for writing your own
path losses, schedulers or potentials, and for using popcornn's parts outside
a `Popcornn` run.

```{toctree}
:hidden:
:maxdepth: 1

source_map
popcornn
potentials
paths
losses
optimization
integration
schedulers
io
```

{doc}`Where the code is <source_map>`
: What each folder and file of `popcornn/` holds, and where to find the total
  loss, the path evaluation, the integral, the TS search and the schedules.
  Start here to find a class or a step in the code.

{doc}`Run popcornn <popcornn>`
: The {class}`~popcornn.Popcornn` class, which holds the images and the path,
  runs the optimization stages and returns the path and its transition state
  (TS), and the helpers that read a YAML configuration and the example
  script's command line. Start here.

{doc}`Potentials <potentials>`
: The energy models a path can be optimized on: analytic test surfaces, pair
  potentials, and machine-learned interatomic potentials (MLIPs). Look here
  for the keys a potential takes besides `name` (for example `model_name` of
  UMA), and for the base class to subclass when adding your own potential.

{doc}`Paths <paths>`
: The path representations, the curves from reactant to product that
  popcornn optimizes. Look here for the keys of `path_params` besides `name`
  (for example `width` of the neural-network path), and for the base class
  and the TS search.

{doc}`Losses <losses>`
: The path losses, the quantities along the path whose integral is the loss,
  with their names in `loss_names`, how to register your own, and the TS
  losses.

{doc}`Optimization <optimization>`
: The optimizer of one stage, the losses it reports at each step, and the fit
  of the starting path through intermediate images.

{doc}`Integration <integration>`
: The path integrator, which computes the loss's gradient by adaptive
  quadrature (numerical integration that places more evaluation points where
  the integrated function changes quickly), and the integration envelope, a weight on
  the integral that depends on the path parameter `t`.

{doc}`Schedulers <schedulers>`
: The rules that change a learning rate, a loss weight or an envelope
  parameter once per iteration, and how to register your own.

{doc}`Structures and I/O <io>`
: Reading the images, converting path points back to `ase.Atoms`, and the
  periodic-cell helpers.
