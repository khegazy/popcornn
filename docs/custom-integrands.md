# Custom integrands

An **integrand** is a quantity $\ell\big(x(t)\big)$ evaluated at one
point of the path, for example the energy $E$ or the force magnitude
$|F|$. Here $t$ is the path parameter, a number from 0 (reactant) to 1
(product) that labels points along the path; it is not physical time.
The integral of the integrand over $t$ is the loss that popcornn
minimizes. popcornn ships the integrands listed in
[Loss functions](loss-functions.md). This page shows how to write your
own, and where you can use it. Schedulers and integration envelopes can be
your own too, registered the same way: see
[Custom schedulers](advanced.md#custom-schedulers) and
[Custom envelopes](advanced.md#custom-envelopes).

## Where an integrand is used

The same integrand can be used in three places. Each one is a list of
names with weights $w_j$, constant unless
[scheduled](advanced.md#schedulers):

| Place | Setting | What it computes |
| --- | --- | --- |
| The path integral | `integrator_params.path_integrand_names` | $\displaystyle\sum_j w_j \int_0^1 \ell_j\big(x(t)\big)\,\mathrm{d}t$ |
| The TS loss | `optimizer_params.ts_time_loss.names` | $\displaystyle\sum_j w_j\, \ell_j\big(x(t_\text{TS})\big)$ |
| The TS region loss | `optimizer_params.ts_region_loss.names` | $\displaystyle\sum_j w_j \int_{t_i}^{t_f} \ell_j\big(x(t)\big)\,\mathrm{d}t$ |

Here $t_\text{TS}$ is the path parameter of the transition state (TS)
that each iteration's TS search finds, and $[t_i, t_f]$ is a window around
it. The TS loss and the TS region loss are Eqs. B47 and B48 of Hegazy et
al., 2026, [arXiv:2611.22272](https://arxiv.org/abs/2611.22272),
Supplementary Note B.5, which write each with a single integrand; see
[Transition-state losses](advanced.md#transition-state-losses) for their
settings.

## The class you write

An integrand is a subclass of `PathIntegrand` with two parts:

- `requires`: a tuple of the names of the variables it reads (see
  [The variables](#the-variables)). A single name still needs the comma, `("positions",)`;
  `("positions")` is a string and raises `ValueError`. The constructor may
  set `self.requires` instead, for example to depend on an argument.
- `evaluate(self, variables)`: computes the value from `variables`, a
  dict that holds exactly the variables named in `requires`.

Settings of the integrand, such as atom indices or a target value, are
arguments of `__init__`. A complete example, the squared deviation of the
distance between atoms $i$ and $j$ from a target length $r_0$:

```python
import torch

from popcornn.tools import PathIntegrand, register_integrand


class BondLength(PathIntegrand):
    """(|x_i - x_j| - r0)^2 for atoms i and j."""

    requires = ("positions",)

    def __init__(self, i, j, r0):
        self.i, self.j, self.r0 = i, j, r0

    def evaluate(self, variables):
        x = variables["positions"].unflatten(-1, (-1, 3))  # [N, n_atoms, 3]
        r = torch.linalg.norm(x[:, self.i] - x[:, self.j], dim=-1, keepdim=True)
        return (r - self.r0) ** 2  # [N, 1]


register_integrand("bond_length", BondLength)
```

## The variables

`N` is the number of points of the path evaluated at once. It varies
from call to call in the integrals, and it is 1 in the TS loss. `D` is the
number of coordinates: 3 times the number of atoms for a molecule, 2 for
the two-dimensional analytic potentials such as Müller–Brown. `K` is the
number of terms of a decomposed potential (a potential that also reports
its energy split into a sum of terms): one per pair of atoms,
$n(n-1)/2$ for $n$ atoms, for the pair potentials, and `D` for
`schwefel`. Units are ASE's for atomic systems (Å, eV, eV/Å); the
analytic two-dimensional potentials are unitless.

| Variable | Shape | Meaning | Where it is available |
| --- | --- | --- | --- |
| `time` | `[N, 1]` | The path parameters $t$ of the points | Everywhere |
| `positions` | `[N, D]` | The coordinates $x(t)$ (Å), including fixed atoms. For a periodic cell they are wrapped into the cell. | Everywhere |
| `velocities` | `[N, D]` | $\mathrm{d}x/\mathrm{d}t$ (Å per unit $t$), of the path before wrapping | Everywhere |
| `energies` | `[N, 1]` | The potential energy $E\big(x(t)\big)$ (eV) | Everywhere |
| `forces` | `[N, D]` | The potential's forces (eV/Å): $-\partial E/\partial x$ for the analytic potentials, and the model's force output for the machine-learned ones (`orb` predicts forces directly unless `use_autograd: true`). Not zeroed on fixed atoms. | Everywhere |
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

## Rules for `evaluate`

- **Return shape `[N, 1]`**: one value per point.
- **Each row depends only on its own point.** Do not sum, average or index
  across the `N` rows. The integrators evaluate arbitrary batches of
  points, and with `integrate_gradient: true` (the default) they
  differentiate all rows at once.
- **Use differentiable PyTorch operations.** popcornn moves the path with
  the gradient of the loss, which PyTorch's automatic differentiation
  (autograd) computes through the operations of `evaluate`. `.item()`, `.numpy()`,
  `float(...)` or `.detach()` on part of the computation silently remove
  that part from the gradient, so it no longer moves the path. A fully
  detached output (one with no gradient at all) raises a `RuntimeError`
  ("does not require grad") only when it is the sole integrand of the TS
  loss, or of an integral with `integrate_gradient: true`. Next to other
  integrands, or in an integral with `integrate_gradient: false`, it
  silently adds no gradient.
- **Use operations that support batched gradients.** With
  `integrate_gradient: true`, the gradients of all rows are computed in one
  vectorized backward pass (`torch.autograd.grad` with
  `is_grads_batched=True`). Standard PyTorch math supports it; popcornn's
  tests run the `BondLength` example above in both gradient modes.
- **Create constants on the variables' device and in their dtype**, for
  example `torch.as_tensor(r0, dtype=x.dtype, device=x.device)`.
  `torch.tensor(r0)` is float32 on the CPU.
- **For a periodic cell, apply the minimum-image convention yourself.**
  `positions` are wrapped into the cell, so a distance computed directly,
  as in `BondLength`, is wrong across a cell boundary.
- **Each variable costs work.** `energies` and `forces` cost a potential
  evaluation, and the `_decomposed` ones need a potential that provides
  them. `evaluate` receives only the variables in `requires`.

## Registering and using it

Call `register_integrand(name, cls)` in your run script before
`Popcornn.optimize_path`. The name then works in all three places, with
constructor arguments under `path_integrand_kwargs` (the path integral) or
`kwargs` (the TS losses):

```yaml
integrator_params:
  path_integrand_names: [pvre_pseudo_huber]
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

A built-in name cannot be registered. Registering one of your own names
again (for example by running a notebook cell twice) replaces the earlier
class and logs a warning.

A second example, a TS loss on the forward barrier, which uses a variable
only the TS loss has:

```python
class ForwardBarrier(PathIntegrand):
    """E - E_reactant at the TS."""

    requires = ("energies", "reactant_energy")

    def evaluate(self, variables):
        return variables["energies"] - variables["reactant_energy"]


register_integrand("forward_barrier", ForwardBarrier)
```

```yaml
optimizer_params:
  ts_time_loss: {names: [forward_barrier]}
```

## Errors you may see

| Message (start) | Cause | Fix |
| --- | --- | --- |
| `register_integrand: 'E' is a built-in integrand's name` | The name is taken by a built-in integrand. | Choose another name. |
| `register_integrand: integrand_class must be a subclass of PathIntegrand` | An instance, or a class that does not subclass `PathIntegrand`, was passed. | Pass the class itself, `register_integrand("name", MyClass)`. |
| `Unknown integrand 'name'` | The name was never registered, or was registered after the stage was built. | Call `register_integrand` before `optimize_path`. |
| `Integrand 'name' requires 'x', which is not available here` | `requires` names a variable that does not exist, or one that this place does not provide (for example `reactant_energy` outside the TS loss). | Fix `requires`; see the table above. |
| `Integrand 'name': requires must be a tuple of variable names` | `requires` is a string, as in `("positions")`. | Add the comma: `("positions",)`. |
| `KeyError: 'x'` inside `evaluate` | `evaluate` reads a variable missing from `requires`. | Add it to `requires`. |
| `Integrand 'name' returned shape (...)` | The output is not `[N, 1]`. | Keep the last dimension, for example with `keepdim=True`. |

## Checking your integrand

1. Evaluate the path at a few points and compute the value by hand, for
   example with `out = path(t, return_energies=True, return_forces=True)`
   for `t` of shape `[N, 1]`, and compare with `MyClass(...).evaluate(...)`
   on a dict of the same variables.
2. Run a few iterations with `log_path` set (see
   [Logging per-iteration state](advanced.md#logging-per-iteration-state))
   and watch `ts_loss` or `tsr_loss` in the metrics file (`tsr_loss` needs
   `track_loss: true`): it should change from iteration to iteration and,
   with a positive weight, tend to decrease.
