# Loss functions

popcornn moves the path to lower a *loss*: the integral, along the path,
of a quantity $\ell$ evaluated at each point,

$$\text{loss}(\theta) = \int_0^1 \ell\big(x(t; \theta)\big) \, \mathrm{d}t .
\tag{1}$$

Here $x(t; \theta)$ is the configuration at path parameter $t$ (0 at the
reactant, 1 at the product; not physical time), and $\theta$ are the
trainable parameters of the path (the weights of its neural network).
$\ell$ is the *integrand*. It is set by
`integrator_params.path_integrand_names`: a single name (the common case),
or a list of names whose sum, weighted by `path_integrand_scales`, is
integrated. The names are the built-in integrands below, or
[your own](custom-integrands.md).

The example configurations use `pvre`:

```yaml
integrator_params:
  path_integrand_names: pvre
  rtol: 1.0
```

A weighted sum of two integrands (from `examples/configs/loss_example.yaml`):

```yaml
integrator_params:
  path_integrand_names: [pvre, vre]
  path_integrand_scales: [1.0, 0.1]
```

## Available terms

The integrands are built from the quantities of the path at one point: the
positions $x$, the velocity $\mathbf{v} = \mathrm{d}x/\mathrm{d}t$ (the
direction and speed of the path in $t$, not an atomic velocity), the
energy $E$ and the forces $\mathbf{F} = -\partial E/\partial x$. popcornn
computes only the quantities an integrand needs. Below,
$s = \mathbf{v}\cdot\mathbf{F}$, which equals $-\mathrm{d}E/\mathrm{d}t$,
the rate at which the energy falls along the path. For atomic systems
$s$ is in eV per unit $t$.

### `pvre` (pVRE)

$$\ell_{\text{pVRE}} = \big| \mathbf{v}(t) \cdot \mathbf{F}(t) \big|
= \left|\frac{\mathrm{d}E}{\mathrm{d}t}\right|$$

The projected variational reaction energy (pVRE) of Birkholz and
Schlegel, 2015, *J. Chem. Phys.* 143, 244101,
[doi:10.1063/1.4937764](https://doi.org/10.1063/1.4937764), which
popcornn uses as a path-integral loss for a neural-network path in the
form of Hegazy et al., 2026,
[arXiv:2611.22272](https://arxiv.org/abs/2611.22272), Sec. 2.1, Eq. 4.
Its integral is the sum of all climbs and descents in energy along the
path, which is $2E_\text{TS} - E_R - E_P$ for a path with one barrier. Minimizing it therefore looks for the path over the
lowest barrier, and so targets the TS, while it is indifferent to the path
elsewhere: moving along a line of constant energy costs nothing. This is
the integrand of the paper and of all the example configurations, and the
one the convergence recipe on [Convergence](convergence.md) is derived for.

The absolute value has a corner (its slope with respect to $s$ jumps
from $-1$ to $+1$) wherever $s$ changes sign, that is, at every peak and
dip of the energy along the path. That slope is $\pm 1$ however small
$s$ is; the total gradient of the loss still goes to zero as the path
converges, since it is set by the force at the TS (see
[Derivation](derivation.md), Eq. 6). The adaptive quadrature (numerical integration that
places more points where the integrand changes quickly) refines around
those corners, up to `max_iter` splits per panel. The smooth variants
below avoid the corner.

### `pvre_pseudo_huber`

$$\ell_\delta = \delta^2 \left(\sqrt{1 + (s/\delta)^2} - 1\right)$$

A smooth version of `pvre`, with no corner at the peaks and dips of the
energy. It behaves like $s^2/2$ for $|s| \ll \delta$ and like
$\delta\,|s|$ (pVRE scaled by $\delta$) for $|s| \gg \delta$. Set
$\delta$, in the units of $s$, with
`path_integrand_kwargs: {pvre_pseudo_huber: {delta: 0.05}}`; the default
is 1.0. Not recommended: no convergence threshold for it is validated.
popcornn's own estimate (a gradient about $\delta$ times pVRE's) holds
only when $|s| \gg \delta$ along most of the path, and failed at the
default $\delta$ in the developers' test; see
[Convergence](convergence.md#a-smooth-alternative-pvre_pseudo_huber). The
example configurations do not use it.

### `pvre_huber`

$$
\ell = \begin{cases}
\tfrac{1}{2} s^2
  & \text{if } |s| \le \delta \\
\delta \, \big(|s| - \tfrac{1}{2}\delta\big)
  & \text{otherwise}
\end{cases}
$$

The Huber loss of $s$: quadratic below $\delta$, linear above it. It has
the same limits as `pvre_pseudo_huber` (half of `pvre_squared` as
$\delta \to \infty$, $\delta$ times `pvre` as $\delta \to 0$). Its slope
is continuous at $|s| = \delta$, but its curvature jumps there, which
`pvre_pseudo_huber` avoids. `delta` defaults to 1.0.

### `pvre_squared` (pVRE²)

$$\ell = \big( \mathbf{v}(t) \cdot \mathbf{F}(t) \big)^2$$

Zero exactly where `pvre` is, and smooth everywhere. Its slope with
respect to $s$ is $2s$, which fades as $s \to 0$, unlike the $\pm 1$ of
`pvre`, so the push on the path weakens as it approaches its optimum and
progress slows near the end.

### `pvre_mag`

$$\ell = \big\| \mathbf{v}(t) \odot \mathbf{F}(t) \big\|_2$$

Each coordinate of the velocity is multiplied by the same coordinate of
the force, and the Euclidean norm of these $D$ products is taken ($D$ is
the number of coordinates, $3 n_\text{atoms}$ for a molecule). Unlike
`pvre`, products of opposite sign do not cancel, so it is zero only where
every coordinate's product is zero. popcornn gives no source or tested
use case for it; its value depends on the
orientation of the coordinate axes, which `pvre` does not.

### `vre` (VRE)

$$\ell_{\text{VRE}} = \|\mathbf{F}\|_2 \, \|\mathbf{v}\|_2$$

The variational reaction energy (VRE) of Crehuet and Bofill, 2005,
*J. Chem. Phys.* 122, 234105,
[doi:10.1063/1.1927521](https://doi.org/10.1063/1.1927521), which
popcornn uses as a path-integral loss in the form of Hegazy et al., 2026,
Sec. 2.1, Eq. 3. Minimizing it gives a minimum-energy
path (MEP), the path that NEB and the growing string method also look for.
On a surface with many stationary points it can converge to the steepest
descent path from a higher-order saddle point or a maximum instead of the
TS (Hegazy et al., 2026, Supplementary Note B.1, shown there on the
Wolfe–Schlegel surface). On the Müller–Brown surface the paper's `vre` run took about 500
iterations to converge, against about 150 for `pvre` (Sec. 2.1, Fig. 2).

### `vre_error`

$$\ell = \ell_{\text{VRE}} - \ell_{\text{pVRE}}$$

The variational error (Hegazy et al., 2026, Supplementary Note B.3,
Eq. B40). It is zero wherever the force is parallel or antiparallel to
the path and positive otherwise. Every path that follows the force toward
any stationary point makes it zero, so on its own it does not select the
right TS.

### `geodesic`

$$\ell_{\text{geo}} = \Big\| \big(\mathbf{F}^{(k)} \cdot \mathbf{v}\big)_{k=1}^{K} \Big\|_2$$

For each of the $K$ terms $k$ of a decomposed potential (with `repel`,
one term per pair of atoms), the projection of that term's force
$\mathbf{F}^{(k)}$ on the velocity is taken, and the Euclidean norm of the
$K$ projections is returned. With `potential_params.name: repel` this is
the geodesic interpolation of Zhu, Thompson and Martínez, 2019,
*J. Chem. Phys.* 150, 164103,
[doi:10.1063/1.5090303](https://doi.org/10.1063/1.5090303), in the form
of Hegazy et al., 2026, Sec. 4.1.3, Eq. 7. Use it in a first stage to
remove atom clashes from the starting path, as `examples/configs/gg3.yaml`
does. It needs a potential that provides decomposed forces (`repel`,
`morse`, `harmonic`, `lennard_jones` or `schwefel`).

### `F_mag`

$$\ell = \|\mathbf{F}\|_2$$

The force magnitude, over all coordinates (eV/Å for atomic systems). It is
mainly useful as a TS loss, evaluated at the TS, or as a TS region loss,
integrated over a window around it (see
[Transition-state losses](advanced.md#transition-state-losses)); a
saddle point has zero force.

### `E`

$$\ell = E\big(x(t)\big)$$

The potential energy (eV for atomic systems). As a path integrand it
lowers the average energy along the whole path. As a TS loss or a TS
region loss it lowers the energy at or around the TS (see
[Transition-state losses](advanced.md#transition-state-losses)).

### `E_mean`

The mean of the `energies` tensor over its last dimension. That dimension
has length 1 (`energies` has shape `[N, 1]`, one energy per point), so
`E_mean` gives the same values as `E`, and there is no reason to prefer
it.

## Picking a loss

| What you want | Integrand |
| --- | --- |
| Remove atom clashes from the starting path (first stage) | `geodesic` with `potential_params.name: repel` |
| Find the TS | `pvre`, as in the example configurations and the paper |
| Find the minimum-energy path | `vre` |
| Find the TS, with a path that also passes through intermediate minima | `pvre`, with `vre` added near the end of the stage (Hegazy et al., 2026, Supplementary Note D; example in [Schedulers](advanced.md#examples)) |
| Lower the energy at the TS | `E` as a TS loss (see [Transition-state losses](advanced.md#transition-state-losses)) |
| Lower the force at the TS | `F_mag` as a TS loss |

If you are not sure, start with `pvre` and the settings of the example
configurations. The convergence threshold of those settings is derived
for `pvre` alone; for a weighted or mixed loss see
[When Eq. (2) does not apply](convergence.md#when-eq-2-does-not-apply).

## Combining terms with schedulers

`examples/configs/loss_example.yaml` combines `pvre` and `vre` with fixed
weights (`path_integrand_scales: [1.0, 0.1]`). `path_integrand_schedulers`
changes the weights during a stage, for example to add `vre` near its end,
and `integration_envelope` weights the integral in `t`, for example to work
on the ends of the path first. See [Schedulers](advanced.md#schedulers)
and [Integration envelope](advanced.md#integration-envelope).
