# Extending popcornn

How to add your own loss, scheduler, integration envelope, potential
or path representation, and select it by name like a built-in one. Read it
when the built-in choices do not cover what you need, for example a
restraint on a bond length or a potential popcornn does not wrap.

| To add | Register with | Section |
| --- | --- | --- |
| A path loss (a loss term or TS loss) | {func}`~popcornn.loss.register_loss` (a decorator) | {ref}`custom-losses` |
| A scheduler | {func}`~popcornn.optimization.register_scheduler` (a decorator) | {ref}`custom-schedulers` |
| An integration envelope | {func}`~popcornn.integrator.envelopes.register_envelope` (a decorator) | {ref}`custom-envelopes` |
| A potential | {func}`~popcornn.potential.register_potential` (a decorator) | {ref}`adding-your-own-potential` |
| A path representation | {func}`~popcornn.path.register_path` (a decorator) | {ref}`adding-your-own-path-representation` |

Register before {meth}`~popcornn.Popcornn.optimize_path`, in the same
Python process (or, if you build a {class}`~popcornn.integrator.PathIntegrator`
or {class}`~popcornn.optimization.PathOptimizer` yourself, before building
it, since names are looked up then). A built-in name cannot be registered;
registering one of your own names again (for example by running a
notebook cell twice) replaces the earlier one and logs a warning. Names are
case-insensitive for every kind: `E` and `e` are the same loss, and `Bend` and
`bend` the same path, so two names that differ only in case cannot both be
registered. An unknown name raises `ValueError`, whatever the kind, with the
message `Unknown <kind> 'name'. Available: ...`, which lists the available
names.

To see where the classes you subclass live in the source, read
{doc}`/reference/source_map`.

Import what you subclass or return from the package of its kind:
`from popcornn.loss import BaseLoss`, `from popcornn.path import BasePath,
PathOutput` and `from popcornn.potential import BasePotential,
PotentialOutput`. Classes can be imported from their package, except the
potential classes, which are imported from their own module
(`popcornn.potential.uma.UMA`), because each loads its machine-learned
model's package only when it is used.

(custom-losses)=
## Your own loss

A {term}`path loss` is a quantity $\ell\big(x(t)\big)$ evaluated at one
point of the path, for example the energy $E$ or the force magnitude
$|F|$. Its integral over the {term}`path parameter` $t$ is the loss that
popcornn minimizes. Popcornn ships the path losses of {ref}`loss-functions`;
this section shows how to write your own, and where you can use it.

### Where a path loss is used

The same path loss can be used in three places. Each one is a list of names
with weights $w_j$, constant unless {ref}`scheduled <schedulers>`:

| Place | Setting | What it computes |
| --- | --- | --- |
| The path integral | {confval}`integrator_params.loss_names` | $\displaystyle\sum_j w_j \int_0^1 \ell_j\big(x(t)\big)\,\mathrm{d}t$ |
| The TS loss | `names` of {confval}`optimizer_params.ts_time_loss` | $\displaystyle\sum_j w_j\, \ell_j\big(x(t_\text{TS})\big)$ |
| The TS region loss | `names` of {confval}`optimizer_params.ts_region_loss` | $\displaystyle\sum_j w_j \int_{t_i}^{t_f} \ell_j\big(x(t)\big)\,\mathrm{d}t$ |

Here $t_\text{TS}$ is the path parameter of the transition state (TS) that
each iteration's TS search finds, and $[t_i, t_f]$ is a window around it.
The TS loss and the TS region loss are Eqs. B47 and B48 of Hegazy et al.,
2026, [arXiv:2611.22272](https://arxiv.org/abs/2611.22272), Supplementary
Note B.5, which write each with a single path loss; see
{ref}`transition-state-losses` for their settings.

### The class you write

A path loss is a subclass of {class}`~popcornn.loss.BaseLoss` with
two parts:

- `requires`: a tuple of the names of the variables it reads (see
  {ref}`the-variables`). A single name still needs the comma,
  `("positions",)`; `("positions")` is a string and raises `ValueError`.
  The constructor may set `self.requires` instead, for example to depend on
  an argument.
- `evaluate(self, variables)`: computes the value from `variables`, a dict
  that holds exactly the variables named in `requires`.

Settings of the path loss, such as atom indices or a target value, are
arguments of `__init__`. A complete example, the squared deviation of the
distance between atoms $i$ and $j$ from a target length $r_0$. Here `i` and
`j` count from 0 in the order of the atoms in your images (the first atom
of the `.xyz` file is 0, not 1), `r0` is in Å, and the value is in Å²:

```python
import torch

from popcornn.loss import BaseLoss, register_loss


@register_loss("bond_length")
class BondLength(BaseLoss):
    """(|x_i - x_j| - r0)^2 for atoms i and j."""

    requires = ("positions",)

    def __init__(self, i, j, r0):
        self.i, self.j, self.r0 = i, j, r0

    def evaluate(self, variables):
        x = variables["positions"].unflatten(-1, (-1, 3))  # [N, n_atoms, 3]
        r = torch.linalg.norm(x[:, self.i] - x[:, self.j], dim=-1, keepdim=True)
        return (r - self.r0) ** 2  # [N, 1]
```

(the-variables)=
### The variables

`N` is the number of points of the path evaluated at once. It varies from
call to call in the integrals, and it is 1 in the TS loss. `D` is the
number of coordinates: 3 times the number of atoms for a molecule, 2 for
the two-dimensional analytic potentials such as Müller–Brown. `K` is the
number of terms of a decomposed potential (a potential that also reports
its energy split into a sum of terms): one per pair of atoms, $n(n-1)/2$
for $n$ atoms, for the pair potentials, and `D` for `schwefel`. Units are
ASE's for atomic systems (Å, eV, eV/Å); the analytic two-dimensional
potentials are unitless.

| Variable | Shape | Meaning | Where it is available |
| --- | --- | --- | --- |
| `time` | `[N, 1]` | The path parameters $t$ of the points | Everywhere |
| `positions` | `[N, D]` | The coordinates $x(t)$ (Å), including fixed atoms. For a periodic cell they are wrapped into the cell. | Everywhere |
| `velocities` | `[N, D]` | $\mathrm{d}x/\mathrm{d}t$ (Å per unit $t$), of the path before wrapping | Everywhere |
| `energies` | `[N, 1]` | The potential energy $E\big(x(t)\big)$ (eV) | Everywhere |
| `forces` | `[N, D]` | The potential's forces (eV/Å): $-\partial E/\partial x$ for the analytic potentials, and the model's force output for the machine-learned ones (a direct `orb` model predicts them directly unless `use_autograd: true`). Not zeroed on fixed atoms. | Everywhere |
| `energies_decomposed` | `[N, K]` | The energy split into the potential's terms | Everywhere, with the `repel`, `morse`, `harmonic`, `lennard_jones` and `schwefel` potentials only |
| `forces_decomposed` | `[N, K, D]` | The forces split into the same terms | As `energies_decomposed` |
| `reactant_energy` | `[1, 1]` | $E$ at $t = 0$, from this iteration's TS search | The TS loss only |
| `product_energy` | `[1, 1]` | $E$ at $t = 1$, from this iteration's TS search | The TS loss only |

`reactant_energy` and `product_energy` are constants: no gradient flows
through them. The other results of the TS search are not separate
variables, because each one is already available:

- The energy and forces at the TS are `energies` and `forces` in the TS
  loss, which evaluates the path at $t_\text{TS}$. These carry the
  gradient; the copies the TS search stores (`path.ts_energy`,
  `path.ts_force`) do not.
- The forward barrier $E_\text{TS} - E_\text{R}$ is
  `energies - reactant_energy`, and the reverse barrier is
  `energies - product_energy`.
- $t_\text{TS}$ is `time`.

### Rules for `evaluate`

- **Return shape `[N, 1]`**: one value per point.
- **Each row depends only on its own point.** Do not sum, average or index
  across the `N` rows. The integrators evaluate arbitrary batches of
  points, and with `integrate_gradient: true` they differentiate all rows
  at once.
- **Use differentiable PyTorch operations.** Popcornn moves the path with
  the gradient of the loss, which PyTorch's automatic differentiation
  ({term}`autograd`) computes through the operations of `evaluate`.
  `.item()`, `.numpy()`, `float(...)` or `.detach()` on part of the
  computation remove that part from the gradient, so it no longer moves the
  path. An output with no gradient at all, although the variables it was
  computed from have one, raises a `ValueError` that names the loss.
- **Use operations that support batched gradients.** With
  `integrate_gradient: true`, the gradients of all rows are computed in one
  vectorized backward pass (`torch.autograd.grad` with
  `is_grads_batched=True`), which differentiates every row at once. We know
  of no standard PyTorch operation that fails there, and popcornn's tests
  run the `BondLength` example above in both gradient modes. If the
  gradient computation raises an error that mentions `vmap` or batching,
  set {confval}`integrator_params.integrate_gradient` to false, which
  differentiates with one ordinary backward pass.
- **Create constants on the variables' device and in their dtype**, for
  example `torch.as_tensor(r0, dtype=x.dtype, device=x.device)`.
  `torch.tensor(r0)` is float32 on the CPU.
- **For a periodic cell, apply the minimum-image convention yourself.**
  `positions` are wrapped into the cell, so a distance computed directly,
  as in `BondLength`, is wrong across a cell boundary.
- **Each variable costs work.** `energies` and `forces` cost a potential
  evaluation, and the `_decomposed` ones need a potential that provides
  them. `evaluate` receives only the variables in `requires`.

### Registering and using it

Once registered, the name works in all three places, with constructor
arguments under {confval}`integrator_params.loss_kwargs` (the
path integral) or `kwargs` (the TS losses):

```yaml
integrator_params:
  loss_names: [pvre]
optimizer_params:
  optimizer: {name: adam, lr: 5.0e-3}
  ts_time_loss:
    names: [bond_length]
    kwargs: {bond_length: {i: 0, j: 3, r0: 1.8}}
  ts_region_loss:
    names: [E, bond_length]
    scales: [1.0, 10.0]
    window: {name: energy, delta_energy: 0.1}
    kwargs: {bond_length: {i: 0, j: 3, r0: 1.8}}
```

`examples/run.py` imports no file of yours, so a YAML file that names your
loss fails there with `Unknown loss 'bond_length'`. Use a copy of it that
imports the file that defines your class first, which registers it. With the
`BondLength` class saved in `my_losses.py` next to it, this `my_run.py` runs
a YAML file as `run.py` does (`python my_run.py --config my.yaml`) and writes
the path and the TS of an atomic system:

```python
from ase.io import write

import my_losses  # noqa: F401  (registers bond_length, before optimize_path)
from popcornn import Popcornn
from popcornn.tools import build_default_arg_parser, import_run_config

args = build_default_arg_parser().parse_args()
config = import_run_config(args.config)
reaction_path = Popcornn(**config.get("initialization_params", {}))
reaction_path.optimize_path(*config.get("optimization_params", []))
write("popcornn_path.xyz", reaction_path.get_discrete_path())
write("popcornn_ts.xyz", reaction_path.get_ts())
```

(choosing-the-place)=
### Choosing the place

A restraint such as `BondLength` can go in any of the three places, with
different effects on convergence and on what you can read in the metrics
file (see {ref}`logging-per-iteration-state`):

- **The path integral** (`loss_names`) restrains the whole path.
  Its gradient adds to the gradient that `threshold` is compared with, so
  the recipe of {ref}`convergence` no longer gives `threshold` (see
  {ref}`when-eq-2-does-not-apply`); choose it from a run with
  `threshold: null`. Its value is not logged on its own: `loss` (with
  `track_loss: true`) is the sum of all terms, and `path_scale_bond_length`
  is only its weight.
- **The TS loss** (`ts_time_loss`) restrains only the TS. The convergence
  check ignores it, but its gradient moves the path, so a large weight can
  keep the stage from converging (see {ref}`transition-state-losses`). It
  is logged as `ts_loss` and `ts_grad_norm`, its weight as
  `ts_scale_bond_length`.
- **The TS region loss** (`ts_region_loss`) restrains the window around
  the TS, with the same effect on convergence as the TS loss. It is logged
  as `tsr_loss` (with `track_loss: true`), `tsr_grad_norm`, the window
  `tsr_t_i` and `tsr_t_f`, and its weight as `tsr_scale_bond_length`.

A second example, a TS loss on the forward barrier, which uses a variable
only the TS loss has:

```python
@register_loss("forward_barrier")
class ForwardBarrier(BaseLoss):
    """E - E_reactant at the TS."""

    requires = ("energies", "reactant_energy")

    def evaluate(self, variables):
        return variables["energies"] - variables["reactant_energy"]
```

```yaml
optimizer_params:
  ts_time_loss: {names: [forward_barrier]}
```

### Errors you may see

| Message (start) | Cause | Fix |
| --- | --- | --- |
| `register_loss: 'E' is a built-in loss's name` | The name is taken by a built-in loss. | Choose another name. |
| `register_loss: the decorated class must be a subclass of BaseLoss` | An instance, or a class that does not subclass `BaseLoss`, was decorated. | Decorate the class itself, `@register_loss("name")`. |
| `register_loss: give the loss's name, @register_loss('name')` | The decorator was written without the name, as `@register_loss`. | Write `@register_loss("name")`. |
| `Unknown loss 'name'` | The name was never registered, or was registered after the stage was built. | Import the file that defines the class before `optimize_path`. |
| `Path loss 'name' requires 'x', which is not available here` | `requires` names a variable that does not exist, or one that this place does not provide (for example `reactant_energy` outside the TS loss). | Fix `requires`; see {ref}`the-variables`. |
| `Path loss 'name': requires must be a tuple of variable names` | `requires` is a string, as in `("positions")`. | Add the comma: `("positions",)`. |
| `register_loss: X must define evaluate` | The class does not define `evaluate`. | Implement `evaluate(self, variables)`. |
| `Path loss 'name' (X) read the variable 'x', which is not in its requires` (a `KeyError`) | `evaluate` reads a variable missing from `requires`. | Add it to `requires`. |
| `Path loss 'name' (X) returned a tensor that is not attached to the autograd graph` | `evaluate` detached its output (`.detach()`, `.item()`, `numpy`, `torch.no_grad`). | Compute the value with differentiable torch operations only. |
| `integrator_params.loss_kwargs.name (loss 'name'): unknown key ...` or `missing required key(s) ...` | The `loss_kwargs` entry does not fit the constructor. | Use the keys that the message lists. |
| `Path loss 'name' returned shape (...)` | The output is not `[N, 1]`. | Keep the last dimension, for example with `keepdim=True`. |

### Checking your loss

1. Evaluate the path at a few points and compare your loss with the
   value computed by hand. The path needs a potential, which
   `optimize_path` normally attaches; before it, attach one yourself with
   {func}`~popcornn.potential.get_potential`:

   ```python
   import torch

   from my_losses import BondLength
   from popcornn import Popcornn
   from popcornn.potential import get_potential

   reaction_path = Popcornn(
       images="configs/lj13.xyz", path_params={"name": "mlp"}, device="cpu"
   )
   reaction_path.path.set_potential(
       get_potential(
           "lennard_jones",
           images=reaction_path.images,
           device=reaction_path.device,
           dtype=reaction_path.dtype,
       )
   )

   t = torch.linspace(0, 1, 5, dtype=reaction_path.dtype).reshape(-1, 1)  # [N, 1]
   out = reaction_path.path(t, return_energies=True, return_forces=True)
   value = BondLength(0, 3, 1.8).evaluate({"positions": out.positions})  # [N, 1]

   x = out.positions.detach().reshape(len(t), -1, 3)  # [N, n_atoms, 3]
   by_hand = ((x[:, 0] - x[:, 3]).norm(dim=-1, keepdim=True) - 1.8) ** 2
   print(value.shape, torch.allclose(value.detach(), by_hand))  # torch.Size([5, 1]) True
   ```

   Run it from the `examples/` folder of the repository, which holds
   `configs/lj13.xyz`, with the `BondLength` class above saved there as
   `my_losses.py`. `out` also holds `energies`, `forces` and, with
   `return_velocities=True`, `velocities`, for a path loss that reads
   them. This is also how to check a term of the path integral, whose value
   is not logged on its own.
2. Run a few iterations with {confval}`initialization_params.log_path` set
   (see {ref}`logging-per-iteration-state`) and watch `ts_loss` or
   `tsr_loss` in the metrics file (`tsr_loss` needs `track_loss: true`): it
   should change from iteration to iteration and, with a positive weight,
   tend to decrease.

(custom-schedulers)=
## Your own scheduler

Write a subclass of `torch.optim.lr_scheduler.LRScheduler` (not
`ReduceLROnPlateau`, which steps on a measured loss) and register it under a
name with the decorator
{func}`~popcornn.optimization.register_scheduler`. Its constructor takes the optimizer as `optimizer`, then its
own arguments, which are the other keys of the scheduler dict. Its
`get_lr()` returns one value per parameter group (popcornn's stand-in
optimizer has one); `self.last_epoch` is the step, starting from 0, and
`self.base_lrs` holds the configured values.

```python
from torch.optim.lr_scheduler import LRScheduler
from popcornn.optimization import register_scheduler


@register_scheduler("exponential_ramp")
class ExponentialRamp(LRScheduler):
    """From the configured value toward target, closing a fraction rate per step."""

    def __init__(self, optimizer, target, rate):
        self.target, self.rate = target, rate
        super().__init__(optimizer)

    def get_lr(self):
        remaining = (1 - self.rate) ** self.last_epoch
        return [
            self.target + (base - self.target) * remaining for base in self.base_lrs
        ]
```

Then use it by name, from Python or YAML, anywhere a scheduler goes.
Popcornn cannot tell when a registered scheduler stops changing (its
finish step; see {ref}`convergence-waits-for-the-schedules`). So a stage
that schedules a loss weight or an integration-envelope parameter with it
and sets `threshold` must also set
{confval}`optimizer_params.start_threshold_after`; without it, building the
stage raises `ValueError` ("The schedules of ['path_scale_vre'] have no
step after which they stop changing ..."). Here `vre` ramps from 0 toward
0.1 and is within 1% of it after 100 steps ($0.95^{100} \approx 0.006$),
so the check starts there:

```yaml
integrator_params:
  loss_names: [pvre, vre]
  loss_scales: [1.0, 0.0]
  loss_schedulers:
    vre: {name: exponential_ramp, target: 0.1, rate: 0.05}
optimizer_params:
  optimizer: {name: adam, lr: 0.01}
  threshold: 0.1
  start_threshold_after: 100
```

A registered learning-rate scheduler
({confval}`optimizer_params.lr_scheduler`) needs no
`start_threshold_after`, since the learning rate does not count toward the
finish step.

(custom-envelopes)=
## Your own envelope

An integration envelope's function (see {ref}`integration-envelope`) is a
Python function `e(s, ...)` of the tensor `s` in $[0, 1]$, with $e(0) = 0$
and $e(1) = 1$, returning a tensor of the shape of `s`. Its arguments after
`s` are its parameters: each is set in `integration_envelope` by name, can
be scheduled, and is logged as `integration_envelope_<parameter>`; one
without a default is required. Raise `ValueError` to reject a parameter
value. Register it under a name with the decorator
{func}`~popcornn.integrator.envelopes.register_envelope`:

```python
from popcornn.integrator.envelopes import register_envelope


@register_envelope("smoothstep")
def smoothstep(s, sharpness=1.0):
    """3 s^2 - 2 s^3, raised to sharpness."""
    if sharpness <= 0:
        raise ValueError(f"sharpness must be > 0; it is {sharpness}.")
    return (3 * s**2 - 2 * s**3) ** sharpness
```

```yaml
integrator_params:
  integration_envelope:
    name: smoothstep
    strength: 100.0
    sharpness: 2.0
    schedulers:
      strength: {name: anneal, end_value: 0.0, total_iters: 100}
```

Whenever the weight is built or evaluated, popcornn checks that the
envelope returns a tensor of the shape of `s` with $e(0) = 0$ and
$e(1) = 1$ (to $10^{-10}$), and raises `ValueError` if not; your envelope's
own `ValueError` for a parameter value, scheduled values included, reaches
you the same way. A parameter cannot be named `name`, `strength` or
`schedulers`, and an envelope cannot take `*args` or `**kwargs`. The
built-in envelopes are the functions `sine_envelope`, `poly_envelope`,
`gauss_envelope` and `sine_gauss_envelope`, one per file of
`popcornn/integrator/envelopes/`, and the name of the file is the name of the
envelope in a configuration.

(adding-your-own-potential)=
## Your own potential

A potential is a subclass of
{class}`~popcornn.potential.BasePotential` (a PyTorch
`nn.Module`) with a `forward` method. `forward` receives the positions of
`N` configurations, shape `[N, D]` (in Å, with `D = 3 * n_atoms` for
atoms), and returns a
{class}`~popcornn.potential.PotentialOutput` with
`energies` of shape `[N, 1]` and `forces` of shape `[N, D]`. The base class
stores the system's data from the images as attributes you can use:
`atomic_numbers`, `n_atoms`, `cell`, `pbc`, `tags`, `charge` and `spin`
(each None for bare-coordinate images, and `charge` and `spin` also when
the images do not set them), and `device` and `dtype`.

This example is a two-dimensional double well with minima at $(\pm 1, 0)$
and a saddle point at the origin:

```python
from popcornn.potential import BasePotential, PotentialOutput, register_potential


@register_potential("double_well")
class DoubleWell(BasePotential):
    """E = height * (x**2 - 1)**2 + y**2, unitless."""

    def __init__(self, height=1.0, **kwargs):
        # kwargs holds images, device and dtype; BasePotential stores them.
        super().__init__(**kwargs)
        self.height = height

    def forward(self, positions):
        x, y = positions[:, 0], positions[:, 1]
        energies = (self.height * (x**2 - 1) ** 2 + y**2).unsqueeze(-1)  # [N, 1]
        forces = self.calculate_conservative_forces(energies, positions)  # [N, D]
        return PotentialOutput(energies=energies, forces=forces)
```

`calculate_conservative_forces` computes $F = -\partial E/\partial x$ by
{term}`autograd`, so a potential that only computes an energy gets its
forces from it. Two rules keep the loss differentiable:

- Compute the energy from the `positions` tensor you are given, with
  PyTorch operations; popcornn passes positions that require gradients.
- The force-based losses (such as `pvre`) are differentiated through the
  forces, so the forces must themselves be differentiable with respect to
  the positions. `calculate_conservative_forces` keeps that dependence by
  default (`create_graph=True`). If you wrap an MLIP that computes its own
  forces, make sure it does the same, as the `uma` and `newtonnet` wrappers
  do.

A potential whose energy is a sum of terms can also return
`energies_decomposed` (`[N, K]`) and `forces_decomposed` (`[N, K, D]`),
which the `geodesic` loss needs;
`calculate_conservative_forces_decomposed` computes the latter.

The decorator {func}`~popcornn.potential.register_potential` makes the
class usable by name, as in the example above. Save the class in a file of
your own (here `my_potentials.py`), and import that file before building the
run, so that the decorator has run when the name is looked up:

```python
import my_potentials  # noqa: F401  (registers "double_well")
from popcornn import Popcornn

reaction_path = Popcornn(
    images="my_reaction.xyz", path_params={"name": "mlp"}, device="cpu"
)
reaction_path.optimize_path(
    {
        "potential_params": {"name": "double_well", "height": 2.0},
        "integrator_params": {
            "loss_names": "pvre",
            "max_batch": 1000,  # on a CPU, cap the points per call
            "trade_speed_for_memory": False,  # saves nothing on a CPU
        },
        "optimizer_params": {"optimizer": {"name": "adam", "lr": 1e-3}},
        "num_optimizer_iterations": 100,
    }
)
```

The keys of `potential_params` other than `name` are passed to the
constructor, so `height: 2.0` reaches `DoubleWell(height=2.0, ...)`. As for
the losses, a YAML file that names your potential fails in
`examples/run.py` with `Unknown potential 'double_well'`, because that script
does not import your file; use a copy of it that does, as in the script of
{ref}`custom-losses`. A built-in name (see
{ref}`built-in-analytic-potentials`) cannot be registered, and a class that
does not subclass `BasePotential` raises `TypeError`.

### Errors you may see

| Message (start) | Cause | Fix |
| --- | --- | --- |
| `register_potential: the constructor of X must accept the keywords images, device, dtype` | `__init__` accepts neither `**kwargs` nor parameters named `images`, `device` and `dtype`, so popcornn cannot pass them. | Accept the three keywords, for example with `def __init__(self, ..., **kwargs)` and `super().__init__(**kwargs)`. |
| `Potential X returned energies of shape (N,)` | `forward` returned the energies as `[N]`, or with more than one column, not `[N, 1]`. | Return one energy per configuration with shape `[N, 1]`, for example `energies.unsqueeze(-1)`. |
| `Potential X returned forces of shape (...)` | The forces do not have the shape of the positions, `[N, D]`. | Return the force on every coordinate of every configuration. |
| `Potential X returned forces that do not require gradients` (or `energies`) | `forward` detached its output, or computed the forces with `calculate_conservative_forces(..., create_graph=False)`. The loss would be differentiated along a wrong gradient. | Return outputs that are differentiable functions of the positions: no `.detach()`, `.item()` or numpy, and `create_graph=True` (the default). |
| `register_potential: X must define forward` | The class does not define `forward`. | Implement `forward(self, positions)`. |
| `register_potential: 'name' is a built-in potential's name` | The name is taken by a built-in potential. | Choose another name. |
| `Unknown potential 'name'` | The name was never registered, or was registered after the run was built. | Import the file that defines the class before building the run. |

(adding-your-own-path-representation)=
## Your own path

A path representation is a subclass of
{class}`~popcornn.path.BasePath` that implements
`get_positions(time)`. It receives `time`, a tensor of shape `[N, 1]` with
values of `t` in $[0, 1]$, and returns configurations of shape `[N, D]`.
This example adds a trainable parabolic bend to the straight line:

```python
import torch

from popcornn.path import BasePath, register_path


@register_path("bend")
class Bend(BasePath):
    """The straight line plus a trainable parabolic bend, zero at both ends."""

    def __init__(self, **kwargs):
        # kwargs holds images, device and dtype; BasePath stores the
        # reactant and product as self.initial_position and self.final_position.
        super().__init__(**kwargs)
        # One trainable vector of D numbers, on the path's device and dtype.
        self.bend = torch.nn.Parameter(torch.zeros_like(self.initial_position))

    def get_positions(self, time):
        # time: [N, 1] values of t in [0, 1]; returns [N, D].
        line = self.initial_position + time * (
            self.final_position - self.initial_position
        )
        bend = self.bend.masked_fill(self.fix_positions, 0.0)  # fixed atoms get no bend
        return line + 4 * time * (1 - time) * bend
```

A representation must:

- return exactly the reactant at $t = 0$ and the product at $t = 1$, for
  any parameter values;
- hold its trainable parameters as `torch.nn.Parameter`s or `torch.nn`
  layers, created in the path's `dtype` and moved to its `device`;
- leave the coordinates of fixed atoms on the straight line, using the
  boolean mask `self.fix_positions` (shape `[D]`), since `BasePath` does not
  do this for you.

The decorator {func}`~popcornn.path.register_path` makes the class usable by
name, as in the example above. Save the class
in a file of your own (here `my_paths.py`), and import that file before
building `Popcornn`, so that the decorator has run when the name is looked
up:

```python
import my_paths  # noqa: F401  (registers "bend")
from popcornn import Popcornn

reaction_path = Popcornn(
    images=[[-0.558, 1.442], [0.623, 0.028]],
    path_params={"name": "bend"},
    device="cpu",
)
reaction_path.optimize_path(
    {
        "potential_params": {"name": "muller_brown"},
        "integrator_params": {
            "loss_names": "pvre",
            "max_batch": 1000,  # on a CPU, cap the points per call
            "trade_speed_for_memory": False,  # saves nothing on a CPU
        },
        "optimizer_params": {"optimizer": {"name": "adam", "lr": 0.01}},
        "num_optimizer_iterations": 5,
    }
)
```

The keys of `path_params` other than `name` are passed to the constructor.
As for potentials, a YAML file that names your path fails in
`examples/run.py` with `Unknown path 'bend'`, because that script does not
import your file. A built-in name (see {ref}`available-representations`)
cannot be registered, and a class that does not subclass `BasePath` raises
`TypeError`.

`BasePath` provides the rest: `forward` evaluates the path at any `t` and,
on request, its {term}`velocity` $\mathrm{d}x/\mathrm{d}t$ (by autograd)
and the attached potential's energies and forces; positions are wrapped
into the cell for periodic systems; and `ts_search` locates the transition
state. After a search it sets `ts_time`, `ts_energy`, `ts_force`,
`ts_force_mag`, `barrier` and `endpoint_energies` on the path (all None
when the path has no TS) and `n_peaks`; the progress table, the TS losses
and `Popcornn.get_ts()` read these fields. See {ref}`how-the-ts-is-found`.

### Errors you may see

| Message (start) | Cause | Fix |
| --- | --- | --- |
| `register_path: X must define get_positions` | The class does not define `get_positions`, so it inherits the placeholder of `BasePath`. | Implement `get_positions(self, time)`. |
| `register_path: the constructor of X must accept the keywords images, device, dtype` | `__init__` accepts neither `**kwargs` nor parameters named `images`, `device` and `dtype`, so popcornn cannot pass them. | Accept the three keywords, for example with `def __init__(self, ..., **kwargs)` and `super().__init__(**kwargs)`. |
| `Path X: the loss does not depend on the parameter(s) [...]` | The path defines a parameter that `get_positions` never uses, so it gets no gradient. | Use the parameter in `get_positions`, remove it, or set `requires_grad=False`. |
| `path_params (path 'name'): unknown key ...` or `missing required key(s) ...` | `path_params` does not fit the constructor of your class. | Use the keys that the message lists. |
| `Path X: get_positions must return the reactant at t = 0 and the product at t = 1` | The positions at `t = 0` or `t = 1`, with the path's parameters as built, differ from the first and last image by more than rounding (ten times the machine epsilon of the dtype, relative to each coordinate and to the largest coordinate). The message shows the expected and the actual positions. Without this check the run would report the barrier between other endpoints. The check runs once, when the path is built. | Make `get_positions` return `self.initial_position` at `t = 0` and `self.final_position` at `t = 1`, as in the example above. |
| `register_path: 'name' is a built-in path's name` | The name is taken by a built-in path. | Choose another name. |
| `Unknown path 'name'` | The name was never registered, or was registered after the run was built. | Import the file that defines the class before building `Popcornn`. |
