# Derivation of the recipe chain

This page derives the convergence recipe of the example configurations,

$$\text{threshold} = 2\,\sigma_{\min}(J) \cdot F_2^{\text{target}}, \qquad
\text{atol} = 0, \qquad \text{rtol} = 1,
\tag{1}$$

which [Convergence](convergence.md) explains how to use. Read this page
when you change the path representation, the integrand, or the quantity
you want to bound, and need to derive the constants again.

It has two parts:

1. [Part A](#part-a-pvre) follows the derivation for the `pvre` integrand
   in Hegazy et al., 2026, [arXiv:2611.22272](https://arxiv.org/abs/2611.22272),
   Supplementary Notes B.2 and C. This is the recipe the example
   configurations use.
2. [Part B](#part-b-pseudo-huber) extends it to the smooth
   [`pvre_pseudo_huber`](loss-functions.md#pvre_pseudo_huber) integrand.
   This extension is popcornn's own; it is not in the paper.

## Setup

- $x(t; \theta) \in \mathbb{R}^{D}$: the configuration at path parameter
  $t \in [0, 1]$ (0 at the reactant, 1 at the product; not physical
  time). $D$ is the number of coordinates, $3 n_\text{atoms}$ for a
  molecule. $\theta$ are the $P$ trainable parameters of the path's
  neural network.
- $E(x)$ and $\mathbf{F}(x) = -\nabla_x E(x)$: the potential energy and
  the forces.
- $E(t) \equiv E\big(x(t;\theta)\big)$: the energy profile along the path,
  and $\dot E = \mathrm{d}E/\mathrm{d}t = -\mathbf{F}\cdot\mathbf{v}$, with
  $\mathbf{v} = \partial_t x$ the velocity of the path in $t$ (Hegazy et
  al., 2026, Eq. B29).
- $J(t) = \partial x(t;\theta)/\partial\theta \in \mathbb{R}^{D \times P}$:
  the path Jacobian, how the configuration at $t$ moves when each
  parameter changes.
- $F_2^{\text{target}}$: the Euclidean norm of the force at the transition
  state (TS) that you accept. It is the recipe's only physical input.

The default `mlp` path is
$x(t) = x_\text{line}(t) + t(1-t)\,\text{MLP}(2t - 1;\theta)$, a straight
line from reactant to product plus a learned correction that vanishes at
$t = 0$ and $t = 1$ (see [Paths](paths.md)). The endpoints therefore do
not move:

$$\frac{\partial E(0)}{\partial\theta} = \frac{\partial E(1)}{\partial\theta} = 0 .
\tag{2}$$

## Part A: pVRE

`pvre` integrates the absolute value of $\dot E$:

$$\mathcal{L}_{\text{pVRE}}(\theta) = \int_0^1 \big|\dot E(t;\theta)\big| \, \mathrm{d}t .
\tag{3}$$

### A1: the gradient

Differentiating under the integral, and using
$\partial_\theta \dot E = \frac{\mathrm{d}}{\mathrm{d}t}\,\partial_\theta E$
(the order of the derivatives can be swapped):

$$\nabla_\theta \mathcal{L}_{\text{pVRE}}
= \int_0^1 \operatorname{sgn}\!\big(\dot E\big)\,
\frac{\mathrm{d}}{\mathrm{d}t}\frac{\partial E}{\partial\theta}\,\mathrm{d}t
= -\int_0^1 \left[\frac{\mathrm{d}}{\mathrm{d}t}\operatorname{sgn}\!\big(\dot E\big)\right]
\frac{\partial E}{\partial\theta}\,\mathrm{d}t .
\tag{4}$$

The second form is an integration by parts in $t$; its boundary terms
vanish by Eq. (2). The sign of $\dot E$ is constant except at the
stationary points $t_a$ of the energy profile ($\dot E = 0$), where it
jumps by $\pm 2$, so its derivative is a sum of Dirac deltas: $-2$ at a
peak, $+2$ at a dip. The gradient therefore collects contributions only
from the stationary points (Hegazy et al., 2026, Supplementary Note B.2):

$$\nabla_\theta \mathcal{L}_{\text{pVRE}}
= 2 \sum_{\text{peaks } a} \frac{\partial E(t_a)}{\partial\theta}
- 2 \sum_{\text{dips } b} \frac{\partial E(t_b)}{\partial\theta}.
\tag{5}$$

With one barrier there is one peak, the TS at $t^\ast$, and no dip. Using
$\partial E/\partial\theta = J^\top \nabla_x E = -J^\top\mathbf{F}$:

$$\nabla_\theta \mathcal{L}_{\text{pVRE}} = -2\, J(t^\ast)^\top \mathbf{F}(t^\ast)
\tag{6}$$

(Hegazy et al., 2026, Eq. B39).

### A2: the singular-value bound

For any force vector, $\|J^\top \mathbf{F}\|_2 \geq \sigma_{\min}(J)\,\|\mathbf{F}\|_2$,
where $\sigma_{\min}(J)$ is the smallest of the $D$ singular values of $J$
(this needs $P \geq D$; the `mlp` path has $P = 2W + D(W + 1)$ for
width $W$ and the default depth). With Eq. (6):

$$\big\|\nabla_\theta \mathcal{L}_{\text{pVRE}}\big\|_2
\geq 2\,\sigma_{\min}\big(J(t^\ast)\big)\,\big\|\mathbf{F}(t^\ast)\big\|_2 .
\tag{7}$$

### A3: the threshold

If the gradient norm is below `threshold`, Eq. (7) gives
$\|\mathbf{F}(t^\ast)\|_2 < \text{threshold} / (2\sigma_{\min})$. Asking
for this to be $F_2^{\text{target}}$:

$$\boxed{\text{threshold}_{\text{pVRE}} = 2\,\sigma_{\min}(J) \cdot F_2^{\text{target}}}
\tag{8}$$

(Hegazy et al., 2026, Supplementary Note C). For the default `mlp` path
(`width: 128`, `depth: 2`, GELU), $\sigma_{\min}(J) \approx 0.93$ at the
midpoint of a new network (Hegazy et al., 2026, Eq. A28; measured values
near 0.90 are on [Paths](paths.md)). With $\sigma_{\min} \approx 1$ and
$F_2^{\text{target}} = 0.05$ eV/Å, $\text{threshold} \approx 0.1$.

### A4: the integrator tolerances

The adaptive quadrature accepts a panel once its error estimate is below
$\max(\text{atol},\ \text{rtol}\cdot g)$, with $g$ the norm of the whole
gradient integral. At convergence $g \approx$ `threshold`. The paper sets
$\text{atol} = 0$, so that the tolerance follows the gradient, and
$\text{rtol} = 1$, so that the tolerance equals the threshold at
convergence (Hegazy et al., 2026, Supplementary Note C).

## Part B: pseudo-Huber

*This part is popcornn's own derivation; it is not in the paper.*

`pvre_pseudo_huber` replaces $|\dot E|$ by

$$\ell_\delta(\dot E) = \delta^2\left(\sqrt{1 + (\dot E/\delta)^2} - 1\right),
\qquad
\ell_\delta'(\dot E) = \frac{\dot E}{\sqrt{1 + (\dot E/\delta)^2}} .
\tag{9}$$

$\ell_\delta$ is even, so it does not matter that the code applies it to
$s = \mathbf{v}\cdot\mathbf{F} = -\dot E$. Its slope $\ell_\delta'$ runs
smoothly from $-\delta$ to $+\delta$; it is close to $\pm\delta$ where
$|\dot E| \gg \delta$ and close to $\dot E$ where $|\dot E| \ll \delta$.

### B1: the gradient

The integration by parts of Eq. (4) holds with $\operatorname{sgn}$
replaced by $\ell_\delta'$:

$$\nabla_\theta \mathcal{L}_\delta
= -\int_0^1 \left[\frac{\mathrm{d}}{\mathrm{d}t}\,\ell_\delta'\big(\dot E\big)\right]
\frac{\partial E}{\partial\theta}\,\mathrm{d}t .
\tag{10}$$

The bracket is no longer a delta, but it is concentrated where
$|\dot E| \lesssim \delta$, around the stationary points. Across the TS,
$\ell_\delta'$ falls from $\ell_\delta'(\dot E_-)$ to
$\ell_\delta'(\dot E_+)$, where $\dot E_- > 0$ and $\dot E_+ < 0$ are the
slopes just outside that region. If $\partial E/\partial\theta$ changes
little across it, and the path has one barrier:

$$\nabla_\theta \mathcal{L}_\delta \approx
\big[\ell_\delta'(\dot E_-) - \ell_\delta'(\dot E_+)\big]\,
\frac{\partial E(t^\ast)}{\partial\theta}
\approx -2\delta\, J(t^\ast)^\top \mathbf{F}(t^\ast)
\quad \text{when } |\dot E_\pm| \gg \delta .
\tag{11}$$

The bracket is at most $2\delta$; it is smaller when the energy profile is
flat on either side of the TS compared with $\delta$. Unlike pVRE,
stretches of the path where $|\dot E| \lesssim \delta$ away from the TS
also contribute.

### B2: the threshold

With the bound of A2, the same steps as A3 give

$$\boxed{\text{threshold}_{\delta} \approx 2\,\delta\,\sigma_{\min}(J) \cdot F_2^{\text{target}}}
\tag{12}$$

When the bracket of Eq. (11) is below $2\delta$, the gradient is smaller
than Eq. (12) assumes and the check fires before the force reaches
$F_2^{\text{target}}$: the recipe is then not conservative. For
$\delta = 0.05$ eV per unit $t$, $\sigma_{\min} \approx 1$ and
$F_2^{\text{target}} = 0.05$ eV/Å, $\text{threshold} \approx 5 \times 10^{-3}$.

### B3: choosing δ

Eq. (11) needs $|\dot E| \gg \delta$ on both sides of the TS. Along the
path, $|\dot E| = |\mathbf{v}\cdot\mathbf{F}|$, and $\|\mathbf{v}\|$ is of
the order of the reactant-to-product distance $\|\Delta x_{R\to P}\|$ for
a path that is close to a straight line. A suggested choice, which sets $\delta$ to
the $|\dot E|$ that a force of $F_2^{\text{target}}$ along a straight path
would give, is

$$\delta = F_2^{\text{target}} \cdot \|\Delta x_{R \to P}\| ,
\tag{13}$$

with $\|\Delta x_{R \to P}\|$ in Å, rounded down to 1 Å when unknown. This
choice is a heuristic and has not been validated on this page; a $\delta$
smaller than Eq. (13) keeps Eq. (11) valid over more of the path but
brings back the sharp turn of pVRE near the stationary points.

The tolerance argument of A4 is unchanged: `rtol: 1.0` and `atol: 0.0`
tie the tolerance to the threshold whatever its value.

## What is left empirical

- $\sigma_{\min}(J)$: Eq. A28 of the paper estimates it at the midpoint of
  a newly initialized network, while Eq. (7) needs it at the TS during
  optimization. [Paths](paths.md) lists the measured values at
  initialization.
- $F_2^{\text{target}} = 0.05$ eV/Å: the paper calls it a common target
  (Supplementary Note C); it is a choice, not a derived value.
- Part B, as a whole, is a first-order estimate (Eq. 11) and a heuristic
  (Eq. 13).
