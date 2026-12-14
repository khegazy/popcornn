# The transition state

How popcornn finds the transition state (TS) on the path, what the reported
barrier means, why a run can end without a TS, and the optional TS losses
that act on the TS directly. Read it when you interpret a TS, when a run
reports none, or before you add a TS loss.

(how-the-ts-is-found)=
## How the TS is found

The TS search ({meth}`path.ts_search <popcornn.path.BasePath.ts_search>`, run at every iteration and at the end of
each stage while {confval}`optimization_params.track_ts` is on) follows
Hegazy et al., 2026, [arXiv:2611.22272](https://arxiv.org/abs/2611.22272),
Sec. 4.1.5, with three small differences that the docstring of
{meth}`~popcornn.path.BasePath.ts_search` lists. It reads the
energy and its slope $\mathrm{d}E/\mathrm{d}t$ at the points where the
integrator already evaluated the path (the quadrature points), so it adds
only one small evaluation of the path. It finds every **peak** of the
energy strictly between the endpoints (where $\mathrm{d}E/\mathrm{d}t$ goes
from positive to zero or negative between two neighboring points),
interpolates $t$ linearly to $\mathrm{d}E/\mathrm{d}t = 0$ inside each,
evaluates the path and potential again at every peak and at both endpoints
in one call, and keeps the peak with the highest of these energies.
Consequences:

- On a path with several peaks, the peaks are ranked by their energies
  evaluated again at the interpolated $t$, not by the sampled energies, so
  the highest barrier is the one reported. Dips (energy minima) are never
  candidates.
- An endpoint is never the TS. The TS must be strictly higher in energy
  than both the reactant ($t = 0$) and the product ($t = 1$). A path with
  no peak, or whose highest peak is not higher than both endpoints, has
  **no TS**. Between two distinct relaxed minima every path has such a
  peak, so no TS usually means an endpoint is not a minimum of the
  potential used (see {ref}`endpoints-must-be-minima`) or the last stage
  ran with `track_ts: false` (see {ref}`when-there-is-no-ts`).
- Samples at exactly $t = 0$ or $t = 1$ are not scanned: an endpoint cannot
  be the TS, and at an endpoint that is a minimum of the potential, as it
  should be, $\mathrm{d}E/\mathrm{d}t$ is zero up to rounding, so its sign
  is noise.

The search stores its result as `path.ts`, a {class}`~popcornn.path.TSResult`.
`path.ts.found` is True when there is a TS, and then these fields hold it
(each a detached tensor):

| Field | Meaning | Shape, device |
| --- | --- | --- |
| `path.ts.time` | The TS's $t$. | `[]`, the path's device |
| `path.ts.positions` | The configuration at the TS (Å for atoms). | `[D]`, CPU |
| `path.ts.velocities` | $\mathrm{d}x/\mathrm{d}t$ at the TS. | `[D]`, CPU |
| `path.ts.energy` | The energy at the TS (eV). | `[1]`, CPU |
| `path.ts.force` | The potential's force (eV/Å) on every coordinate, fixed atoms included. | `[D]`, CPU |
| `path.ts.force_mag` | For atomic systems the largest force on any one free atom, often called fmax, which is what NEB and Sella usually stop on; for the analytic potentials the norm of the whole force. Not the `force` column. | `[]`, CPU |
| `path.ts.force_norm` | The Euclidean norm of the force over the coordinates of the free atoms: the `force` column (see {ref}`force-norm`). | `[]`, CPU |
| `path.ts.barrier` | $E_\text{TS} - E_R$, positive (eV). | `[1]`, CPU |
| `path.ts.endpoint_energies` | The energies at $t = 0$ and $t = 1$ that the TS was compared with. | `[2, 1]`, CPU |

Without a TS, `path.ts.found` is False, these fields are `None`, and
{meth}`~popcornn.Popcornn.ts_to_atoms` raises `ValueError`. Every search also
sets `path.ts.n_peaks`, the number of peaks found. The extra evaluation has
$2 + n_\text{peaks}$ points, usually 3. {meth}`path.ts.metrics()
<popcornn.path.TSResult.metrics>` returns the values of the progress table
and the metrics file. A stage with `track_ts` off resets `path.ts`;
`path.ts = TSResult()` does the same by hand.

### Searching a path that was not integrated

`path.ts_search(time=t)` runs the same search on a path that no integrator
has evaluated, for example one that you loaded from a file, using
the potential attached to the path. `t` is a one-dimensional tensor of at
least two values of $t$ in $[0, 1]$, in any order, and the search evaluates
the path and the potential at those points (in batches of at most
`max_batch`), computes $\mathrm{d}E/\mathrm{d}t = -F \cdot
\mathrm{d}x/\mathrm{d}t$ there, and continues as above. The points should
be dense enough to resolve each peak, since a peak lying between two points
whose slopes are both positive is missed. For example, to search on the points
of an integral, evaluated again from the path (the result matches the search
on `integral.samples` itself up to rounding):

```python
integral = integrator.integrate_path(path)  # an integrator built with track_ts=True
ts = path.ts_search(
    time=integral.samples.time, max_batch=500
)  # evaluates every point again
print(ts.found, ts.time, ts.barrier)  # ts is path.ts
```

Give exactly one of `samples` (the integrator's `integral.samples`, which
needs only the evaluation at the peaks) and `time`.

At the end of each stage with `track_ts` on, after the last iteration,
popcornn integrates the path once more and runs one more TS search, so that
the stage-end line and `path.ts` describe the final path. That integral
uses the stage's `rtol` and `atol`, unless the stage sets
{confval}`optimization_params.ts_search_rtol` or
{confval}`optimization_params.ts_search_atol`. A stage with `track_ts` off
skips this and clears any TS found by an earlier stage.

(what-the-barrier-is)=
## What the barrier is

The `barrier` that popcornn reports is $E_\text{TS} - E_\text{reactant}$:

- a difference of **potential energies** on the potential of the last
  stage, so its accuracy is that potential's;
- measured from the reactant **exactly as you gave it**, so it is
  meaningful only if the reactant is a minimum of that potential (see
  {ref}`endpoints-must-be-minima`);
- measured to the highest point of the path, an **unrefined** TS, whose
  energy can differ from that of the saddle point found by a saddle-point
  optimizer (see {ref}`refine-the-ts`);
- without **zero-point, thermal or entropy corrections**.

It is therefore not directly comparable with a measured activation energy
or with a free energy of activation. Those need at least the refined saddle
point and the reactant minimum, and their vibrational frequencies.

(when-there-is-no-ts)=
## When there is no TS

A run without a TS ends its last stage with `barrier=—` and
`ts_force_norm=—`, and `examples/run.py` warns with `No transition state
found: the path has no peak between its endpoints
...`. That message repeats the error of `ts_to_atoms()`, which lists every
possible reason; it does not say which one applies. After `optimize_path`
has run, only two can:

1. **The last stage had `track_ts: false`.** Its rows show "—" in `barrier`
   and `peaks` throughout. Remove the setting from the stage that should
   find the TS; `track_ts: false` belongs only in an interpolation stage
   that is followed by another stage.
2. **The final path has no energy peak higher than both the reactant and
   the product.** The `peaks` column shows 0, or a peak that is not higher
   than both endpoints. The usual cause for a real reaction is a reactant
   or product that is not a minimum of the stage's potential (see
   {ref}`endpoints-must-be-minima`). Check the forces at the endpoints on
   the last stage's potential:

   ```python
   import numpy as np
   import torch

   t = torch.tensor([0.0, 1.0], device=reaction_path.device, dtype=reaction_path.dtype)
   out = reaction_path.path(
       t, return_energies=True, return_forces=True
   )  # the last stage's potential
   forces = out.forces.detach().cpu().numpy().reshape(2, -1, 3)  # [endpoint, atom, xyz]
   print("energies:", out.energies.detach().cpu().numpy().ravel())
   print("fmax:", np.linalg.norm(forces, axis=2).max(axis=1))  # reactant, product
   ```

   An fmax well above your relaxation threshold (0.01 eV/Å in
   {ref}`relax-the-endpoints`) means that the endpoint is not relaxed on
   this potential: relax both endpoints as shown there and run again. If
   both are minima and there is still no TS, look at the energy profile
   along the path (see {ref}`output-structures`) and check that the
   reactant and product did not relax into the same minimum; if they did
   not, please report the case as a
   [GitHub issue](https://github.com/khegazy/popcornn/issues).

`converged` being True for every stage does not rule out either case: for a
path whose energy only rises from the reactant to the product, the `pvre`
loss does not depend on the path's shape, so its gradient is zero and the
convergence check stops the stage as soon as the path takes that shape.

(transition-state-losses)=
## Transition-state losses

The **TS loss** is an extra loss evaluated at the path parameter
$t_\text{TS}$ of the TS that each iteration's TS search finds (Hegazy et
al., 2026, Supplementary Note B.5, Eq. B47, with one path loss; popcornn
allows a weighted sum):

$$L_\text{TS} = \sum_j w_j\, \ell_j\big(x(t_\text{TS})\big),$$

where $\ell_j$ are path losses, built-in ({ref}`loss-functions`) or
{ref}`your own <custom-losses>`, and $w_j$ their weights (constant
unless scheduled). Set them with {confval}`optimizer_params.ts_time_loss`,
a dict with `names` and, optionally, `scales`, `kwargs` (constructor
arguments per name) and `schedulers` (a scheduler per name; see
{ref}`schedulers`):

```yaml
optimizer_params:
  optimizer: {name: adam, lr: 5.0e-3}
  ts_time_loss:
    names: [F_mag]  # or [E], or [E, F_mag]
    scales: [1.0]
```

The TS loss's path losses can also read `reactant_energy` and
`product_energy`, the energies at $t = 0$ and $t = 1$ from the TS search, so
a loss on the barrier is possible; see {ref}`the-variables`.

`F_mag` lowers the force magnitude at the TS; `E` lowers the energy there.
Each iteration, $t_\text{TS}$ comes from that iteration's TS search and is
held fixed, so no gradient flows through the search. The gradient of
$L_\text{TS}$ is added to the path integral's gradient before the optimizer
step. The paper reports that in its tests the TS losses made the path
converge faster but to worse paths, often of multi-step reactions, so it
did not use them, and suggests turning them on near the end of the
optimization (Supplementary Notes B.5 and D; the `sequentiallr` example in
{ref}`scheduler-examples` does this). Details:

- **Convergence ignores it.** The `threshold` check reads only the path
  integral's gradient norm. At the optimum of the combined loss, that norm
  equals the norm of the TS loss's gradient, which is generally not zero,
  so a large TS weight can keep a stage from converging. This is most
  likely with `F_mag`: $|F|$ has a corner at the saddle, so its gradient
  need not shrink as the path approaches the saddle.
- **It needs `track_ts`** on in the stage; otherwise building the stage
  raises `ValueError`.
- **No TS, no loss.** On an iteration whose path has no TS, the TS loss is
  skipped. The first skip of a stage logs a warning; every skip is counted
  in the metrics field `ts_loss_skips`.
- **Weights can be scheduled** with `schedulers`, keyed by name (see
  {ref}`schedulers`). On an iteration where every weight is 0, the loss is
  not evaluated.

The classes behind the two TS losses are
{class}`~popcornn.loss.TSTimeLoss` and
{class}`~popcornn.loss.TSRegionLoss`; the table in {ref}`ts-loss-classes` lists
which setting selects which, with their settings.

(ts-region-loss)=
### TS region loss

The **TS region loss** integrates the path losses over a window
$[t_i, t_f]$ around $t_\text{TS}$, instead of evaluating them at one point
(Hegazy et al., 2026, Supplementary Note B.5, Eq. B48, with one path loss):

$$L_\text{TSR} = \sum_j w_j \int_{t_i}^{t_f} \ell_j\big(x(t)\big)\,\mathrm{d}t, \qquad t_i < t_\text{TS} < t_f.$$

The paper suggests `E` (to lower the energy of the highest stretch of the
path, so that the TS stands out from nearby structures of similar energy)
and `F_mag`, and does not say how wide the window is. Popcornn offers four
window definitions; a stage picks one with the required `window` of its
{confval}`optimizer_params.ts_region_loss` dict, which also takes `names`,
`scales`, `kwargs` and `schedulers` as the TS loss does, and its own `rtol`
and `atol`:

```yaml
optimizer_params:
  optimizer: {name: adam, lr: 5.0e-3}
  ts_region_loss:
    names: [E]  # or [F_mag], or [E, F_mag]
    window: {name: fixed, half_width: 0.02}
```

Its path losses, built-in or {ref}`your own <custom-losses>`, read the
same variables as the path integral's. The window names are in the table
below; {ref}`ts-loss-classes` lists the class and the other settings.

| `name` | Parameter | Window |
| --- | --- | --- |
| `fixed` | `half_width` $h > 0$ | $[t_\text{TS} - h,\ t_\text{TS} + h]$, clipped to $[0, 1]$. |
| `samples` | `n_samples` $k \ge 1$, an integer | From the $k$-th quadrature node of the iteration's path integral below $t_\text{TS}$ to the $k$-th above it. A side with fewer than $k$ nodes ends at its endpoint. |
| `energy` | `delta_energy` $\Delta E > 0$ | The stretch around $t_\text{TS}$ where $E \ge E_\text{TS} - \Delta E$. On each side, the bound is where the energy, interpolated linearly from $t_\text{TS}$ through the iteration's quadrature nodes, first drops below $E_\text{TS} - \Delta E$; a side with no node below it ends at its endpoint. |
| `barrier_fraction` | `fraction` $\alpha$, with $0 < \alpha \le 1$ | As `energy`, with $\Delta E = \alpha\,\big(E_\text{TS} - \max(E_R, E_P)\big)$: a fraction of the smaller of the two barriers. With $\alpha < 1$, $E_\text{TS} - \Delta E$ is then above both endpoint energies, so the window ends before an endpoint whenever a node on that side is below it. |

Details:

- **The window is held fixed** within an iteration. It comes from that
  iteration's TS search, and no gradient flows through it. A second
  integrator, with the stage's integrator settings but the region's own
  path losses and tolerances, integrates the gradient over the window and
  adds it to the path integral's gradient before the optimizer step. It
  uses the batch size the stage's integrator found (see {ref}`max-batch`),
  and no integration envelope.
- **Tolerances.** As in the path integral, they are tested on each panel
  (see {ref}`integrator-tolerances`). The region's default `rtol` (0.01) is
  tighter than the path integral's (1). In the developers' tests on a
  converged Müller–Brown path, with `F_mag` and a `fixed` window of
  half-width 0.02, the region gradient was off by up to 19% at `rtol` 1 and
  by up to 2.3% at 0.01. A smaller `rtol` did not help: the corner of $|F|$
  at the TS, inside the window, limits the accuracy, because `max_iter`
  caps how often a quadrature panel is split. With
  `integrate_gradient: false` the error reached 16%, since padaquad then
  checks the error of the loss integral, not of its gradient. In the same
  tests, the region integral took 7 to 77 extra quadrature points per
  iteration, against about 77 for the path integral.
- **Convergence ignores it**, as it ignores the TS loss, so a large weight,
  especially with `F_mag`, can keep a stage from converging.
- **The loss grows with the window's width**, since it is an integral.
  With the adaptive windows (`samples`, `energy`, `barrier_fraction`), the
  width, and so the effective weight, changes between iterations.
- **The window can jump.** The `samples` bounds move whenever the
  quadrature mesh changes, and every window follows $t_\text{TS}$, which
  can switch between two peaks of nearly equal energy.
- **It needs `track_ts`** on in the stage; otherwise building the stage
  raises `ValueError`. On an iteration whose path has no TS, both TS losses
  are skipped, and the skip is counted once in `ts_loss_skips`.
- Weights can be scheduled with `schedulers`, keyed by name (see
  {ref}`schedulers`); on an iteration where every weight is 0, the loss is
  not evaluated.
