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
   This extension is popcornn's own; it is not in the paper, it is not
   validated, and it fails at the default $\delta$ in the developers'
   Müller–Brown test, so it is not recommended.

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
  state (TS) that you accept, over all $D$ coordinates (all atoms
  together; not fmax, the largest force on one atom; see
  [force norm](glossary.md#force-norm)). It is the recipe's only
  physical input.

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
vanish by Eq. (2). The sign of $\dot E$ is constant except at the peaks
and dips $t_a$ of the energy profile, where $\dot E$ changes sign and its
sign jumps by $\pm 2$; a shoulder, where $\dot E = 0$ without a change
of sign, gives no jump. The derivative of the sign is therefore a sum of
Dirac deltas, $-2$ at a peak and $+2$ at a dip, and the gradient collects
contributions only from the peaks and dips (Hegazy et al., 2026,
Supplementary Note B.2):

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

Rounding $\sigma_{\min}$ up to 1 errs toward a larger force: a gradient
norm below `threshold` then guarantees only
$\|\mathbf{F}(t^\ast)\|_2 < F_2^{\text{target}} / \sigma_{\min}$. In
the developers' Müller–Brown test, $\sigma_{\min}$ at the TS of a
converged path was 0.82, which gives 0.061 instead of 0.05 (see
[Convergence](convergence.md#1-threshold)).

### A4: the integrator tolerances

The adaptive quadrature accepts a panel once its error estimate is below
$\max(\text{atol},\ \text{rtol}\cdot g)$, with $g$ the norm of the
current estimate of the whole gradient integral. At convergence
$g \approx$ `threshold`. The paper sets $\text{atol} = 0$, so that the
tolerance follows the gradient, and $\text{rtol} = 1$, so that the
tolerance equals the threshold at convergence (Hegazy et al., 2026,
Supplementary Note C).

The paper's argument treats this tolerance as a bound on the error of the
whole gradient, but padaquad applies it to each panel separately, and the
errors of the panels add up. With $\text{rtol} = 1$ the error of the
computed gradient norm can therefore be several times the gradient near
convergence, so the iteration at which the check fires is noisy.
[Convergence](convergence.md#integrator-tolerances) gives the developers'
measurements and what they mean in practice, and
[If a stage does not converge](convergence.md#if-a-stage-does-not-converge)
measures what a smaller `rtol` costs.

## Part B: pseudo-Huber

*This part is popcornn's own derivation; it is not in the paper and is not validated. Use `pvre` with the recipe of Part A.*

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
replaced by $\ell_\delta'$, and is exact:

$$\nabla_\theta \mathcal{L}_\delta
= -\int_0^1 \left[\frac{\mathrm{d}}{\mathrm{d}t}\,\ell_\delta'\big(\dot E\big)\right]
\frac{\partial E}{\partial\theta}\,\mathrm{d}t ,
\qquad
\frac{\mathrm{d}}{\mathrm{d}t}\,\ell_\delta'\big(\dot E\big)
= \frac{\ddot E}{\big(1 + (\dot E/\delta)^2\big)^{3/2}} .
\tag{10}$$

The bracket is no longer a delta. Its weight
$(1 + (\dot E/\delta)^2)^{-3/2}$ is 1 where $\dot E = 0$ and falls as
$(\delta/|\dot E|)^3$ where $|\dot E| \gg \delta$, so the bracket is
concentrated wherever $|\dot E| \lesssim \delta$ while $\dot E$ changes:
around the TS, but also around every other peak, dip and shoulder, and
along every stretch where the energy profile is nearly flat. Split
Eq. (10) into the region around the TS and the rest, $\mathbf{R}$. Across
the TS region, $\ell_\delta'$ falls from $\ell_\delta'(\dot E_-)$ to
$\ell_\delta'(\dot E_+)$, where $\dot E_- > 0$ and $\dot E_+ < 0$ are the
slopes just outside it. If $\partial E/\partial\theta$ changes little
across that region (assumption 1):

$$\nabla_\theta \mathcal{L}_\delta \approx
\big[\ell_\delta'(\dot E_-) - \ell_\delta'(\dot E_+)\big]\,
\frac{\partial E(t^\ast)}{\partial\theta} + \mathbf{R}
\approx -2\delta\, J(t^\ast)^\top \mathbf{F}(t^\ast) .
\tag{11}$$

The last step needs two more assumptions:

- **Assumption 2: $|\dot E_\pm| \gg \delta$,** so that the bracket is
  $2\delta$. Since $|\ell_\delta'| < \delta$, the bracket is never larger
  than $2\delta$. When this assumption fails, the TS term is *smaller*
  than Eq. (11) says.
- **Assumption 3: $\mathbf{R}$ is negligible.** Unlike pVRE, whose
  gradient comes only from the peaks and dips, here every stretch where
  $|\dot E| \lesssim \delta$ contributes to $\mathbf{R}$. pVRE does not
  penalize motion at constant energy, so paths converged with it usually
  have such flat stretches. When this assumption fails, $\mathbf{R}$ can
  make the gradient *larger* than Eq. (11) says, and point in another
  direction than $J^\top \mathbf{F}$.

### B2: the threshold

With the bound of A2, the same steps as A3 give

$$\boxed{\text{threshold}_{\delta} \approx 2\,\delta\,\sigma_{\min}(J) \cdot F_2^{\text{target}}}
\tag{12}$$

which holds only under assumptions 1 to 3. Each failure errs its own way:

- When assumption 2 fails, the gradient is smaller than Eq. (12)
  assumes, and the check can fire before the force at the TS reaches
  $F_2^{\text{target}}$: the recipe is then not conservative.
- When assumption 3 fails, the gradient can stay above the threshold even
  when the force at the TS is zero, so the check may never fire. And at the
  minimum of $\mathcal{L}_\delta$, where the whole gradient is zero, the
  TS term is balanced by $-\mathbf{R}$, so a small gradient does not
  imply a small force at the TS.

The developers tested assumption 3 on a Müller–Brown path converged with
`pvre` (seed 0, float64, force norm 0.0026 at the TS), integrating both
gradients accurately (`rtol` 1e-6). The ratio below is the norm of the
pseudo-Huber gradient divided by $\delta$ times the norm of the pVRE
gradient, which Eq. (11) predicts to be 1:

| $\delta$ | Ratio | Cosine of the angle between the two gradients |
| --- | --- | --- |
| 0.05 | 0.996 | 0.997 |
| 0.092 (Eq. 13 below) | 1.02 | 0.97 |
| 0.2 | 1.6 | 0.61 |
| 1.0 (the default) | 31 | 0.05 |
| 10 | 2241 | 0.04 |

Eq. (12) held at $\delta = 0.05$ and failed badly at the default
$\delta = 1.0$. On the starting path of the same run (before any
optimization), the ratio was 1.00 to 1.01 for $\delta$ = 0.05, 1 and 10, with a
cosine above 0.9999, so the failure is a property of the converged path;
that it comes from its flat stretches is the developers' reading of
Eq. (10), not a separate measurement. For $\delta = 0.05$ eV per unit $t$, $\sigma_{\min}
\approx 1$ and $F_2^{\text{target}} = 0.05$ eV/Å, Eq. (12) gives
$\text{threshold} \approx 5 \times 10^{-3}$.

### B3: choosing δ

Assumptions 2 and 3 both ask for $\delta$ small compared with
$|\dot E|$ along the path. Along the path, $|\dot E| =
|\mathbf{v}\cdot\mathbf{F}|$, and $\|\mathbf{v}\|$ is of the order of the
reactant-to-product distance $\|\Delta x_{R\to P}\|$ for a path that is
close to a straight line. A suggested choice, which sets $\delta$ to the
$|\dot E|$ that a force of $F_2^{\text{target}}$ along a straight path
would give, is

$$\delta = F_2^{\text{target}} \cdot \|\Delta x_{R \to P}\| ,
\tag{13}$$

with $\|\Delta x_{R \to P}\|$ in Å (unitless for the analytic
potentials; for the Müller–Brown test above, 1.84, so
$\delta = 0.092$). When the distance is unknown, use
1 Å, and err toward a smaller distance: a smaller $\delta$ gives a
smaller, more cautious threshold. This choice is a heuristic and has not
been validated. A $\delta$ smaller than Eq. (13) keeps assumptions 2 and
3 valid over more of the path, but brings back the sharp turn of pVRE
near the peaks and dips, which is what `pvre_pseudo_huber` was meant to
avoid.

The tolerance argument of A4 is unchanged by the factor $\delta$, and so
is its caveat: `rtol: 1.0` and `atol: 0.0` tie the tolerance of each
panel to the threshold whatever its value.

## What is left empirical

- $\sigma_{\min}(J)$: Eq. A28 of the paper estimates it at the midpoint of
  a newly initialized network, while Eq. (7) needs it at the TS during
  optimization, where it can be smaller (0.82 in the Müller–Brown test of
  A3). [Paths](paths.md) lists the measured values at initialization.
- $F_2^{\text{target}} = 0.05$ eV/Å: the paper calls it a common target
  (Supplementary Note C) and applies it to the Euclidean norm of the force
  over all coordinates, whereas codes that stop on fmax apply the same
  number to the largest force on one atom; it is a choice, not a derived
  value.
- The tolerances: A4's argument treats the per-panel tolerance as a
  bound on the whole gradient's error, which padaquad does not guarantee.
- Part B, as a whole, rests on three assumptions (Eq. 11) and a
  heuristic (Eq. 13), and is not validated; it is not recommended.
