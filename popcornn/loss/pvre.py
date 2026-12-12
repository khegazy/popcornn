"""The projected variational reaction energy (pVRE) loss and its smooth variants."""

from __future__ import annotations

import torch

from .base_loss import PathLoss, register_loss


@register_loss("pvre")
class pVRE(PathLoss):
    r"""The projected VRE (pVRE) loss, :math:`|\mathbf{v} \cdot \mathbf{F}|`.

    The absolute value of the force's projection on the velocity, which is
    :math:`|dE/dt|`, in eV per unit ``t`` for atomic systems. Its integral is the
    sum of the climbs and descents in energy along the path, so minimizing
    it targets the path over the lowest barrier, and so the TS. pVRE is due
    to Birkholz and Schlegel, 2015, *J. Chem. Phys.* 143, 244101,
    `doi:10.1063/1.4937764 <https://doi.org/10.1063/1.4937764>`__; popcornn
    uses it as a path-integral loss in the form of Hegazy et al., 2026,
    `arXiv:2611.22272 <https://arxiv.org/abs/2611.22272>`__, Sec. 2.1, Eq. 4.

    The slope of :math:`|s|` with respect to :math:`s = \mathbf{v} \cdot \mathbf{F}` is
    :math:`\pm 1`, so, unlike ``pvre_squared``, this loss's response does not
    fade as :math:`s \to 0`; the gradient of the path integral still goes to zero
    with the force at the TS as the path converges. The slope jumps from
    :math:`-1` to :math:`+1` wherever :math:`s` changes sign, a corner that makes the
    adaptive quadrature refine around those points. See
    :ref:`Loss functions <loss-functions>` for the smooth variants, which are not
    recommended.
    """

    requires = ("forces", "velocities")

    def evaluate(self, variables):
        overlap = torch.sum(
            variables["velocities"] * variables["forces"],
            dim=-1,
            keepdim=True,
        )
        return torch.abs(overlap)


@register_loss("pvre_mag")
class pVREMag(PathLoss):
    r"""The norm of the coordinate-wise product, :math:`\lVert \mathbf{v} \odot \mathbf{F} \rVert_2`.

    Each coordinate of the velocity is multiplied by the same coordinate of
    the force, and the Euclidean norm of the ``D`` products is returned.
    """

    requires = ("forces", "velocities")

    def evaluate(self, variables):
        return torch.linalg.norm(
            variables["velocities"] * variables["forces"],
            dim=-1,
            keepdim=True,
        )


@register_loss("pvre_squared")
class pVRESquared(PathLoss):
    r"""The squared pVRE loss, :math:`(\mathbf{v} \cdot \mathbf{F})^2`.

    Zero exactly where ``pvre`` is (where the force is perpendicular to the
    path), but without its corner where :math:`s = \mathbf{v} \cdot \mathbf{F}`
    changes sign: the gradient of :math:`|s|` jumps there, while that of :math:`s^2`,
    proportional to :math:`s`, is continuous, so the adaptive quadrature does not
    have to refine around those points. Its slope :math:`2s` fades as :math:`s \to 0`,
    so progress slows near the end.
    """

    requires = ("forces", "velocities")

    def evaluate(self, variables):
        overlap = torch.sum(
            variables["velocities"] * variables["forces"],
            dim=-1,
            keepdim=True,
        )
        return overlap**2


@register_loss("pvre_huber")
class pVREHuber(PathLoss):
    r"""The Huber loss of :math:`s = \mathbf{v} \cdot \mathbf{F}`.

    .. math::

       \ell = \begin{cases} \tfrac{1}{2} s^2 & |s| \le \delta, \\
       \delta\,\big(|s| - \tfrac{1}{2}\delta\big) & \text{otherwise.} \end{cases}

    The Huber loss is quadratic near zero and linear beyond :math:`\delta`. Its
    slope is continuous at :math:`|s| = \delta`, so the adaptive quadrature does
    not keep refining around sign changes of :math:`s` as with ``pvre``, while beyond
    :math:`\delta` its slope stays at :math:`\pm\delta`, so large values of :math:`|s|` do not
    dominate the gradient as in ``pvre_squared``, whose slope :math:`2s` grows
    with :math:`|s|`. As :math:`\delta \to \infty` it becomes half of
    ``pvre_squared``, and as :math:`\delta \to 0` it becomes :math:`\delta` times
    ``pvre``. Its curvature still jumps at :math:`|s| = \delta`;
    ``pvre_pseudo_huber`` is smooth there.
    """

    requires = ("forces", "velocities")

    def __init__(self, delta=1.0):
        """Store ``delta``.

        Parameters
        ----------
        delta : float, default 1.0
            Where the loss turns from quadratic to linear, in the units of
            :math:`s` (eV per unit ``t`` for atomic systems).

        Raises
        ------
        ValueError
            If ``delta`` is not positive.
        """
        if delta <= 0:
            raise ValueError(f"pvre_huber delta must be positive, got {delta}.")
        self.delta = float(delta)

    def evaluate(self, variables):
        overlap = torch.sum(
            variables["velocities"] * variables["forces"],
            dim=-1,
            keepdim=True,
        )
        abs_overlap = overlap.abs()
        quadratic = 0.5 * overlap**2
        linear = self.delta * (abs_overlap - 0.5 * self.delta)
        return torch.where(abs_overlap <= self.delta, quadratic, linear)


@register_loss("pvre_pseudo_huber")
class pVREPseudoHuber(PathLoss):
    r"""The pseudo-Huber loss of :math:`s = \mathbf{v} \cdot \mathbf{F}`.

    .. math::

       \ell = \delta^2\big(\sqrt{1 + (s/\delta)^2} - 1\big)

    A smooth form of ``pvre_huber``, with the same limits: :math:`s^2/2` as
    :math:`\delta \to \infty` and :math:`\delta |s|` as :math:`\delta \to 0`. Its derivative
    :math:`s / \sqrt{1 + (s/\delta)^2}` is smooth and bounded by :math:`\delta`, so the
    adaptive quadrature has no corner to refine around. Not recommended: no
    convergence ``threshold`` for it is validated, and popcornn's own
    estimate of one (Eq. 5 of
    :ref:`A smooth alternative <a-smooth-alternative-pvre_pseudo_huber>`) does not
    hold at the default :math:`\delta`: in the developers' test on a converged
    Müller–Brown path, the gradient was 31 times the size that the estimate
    assumes, and nearly perpendicular to it. No example configuration uses
    it.
    """

    requires = ("forces", "velocities")

    def __init__(self, delta=1.0):
        """Store ``delta``.

        Parameters
        ----------
        delta : float, default 1.0
            The value of :math:`|s|` around which the loss turns from quadratic to
            linear, in the units of :math:`s` (eV per unit ``t`` for atomic
            systems).

        Raises
        ------
        ValueError
            If ``delta`` is not positive.
        """
        if delta <= 0:
            raise ValueError(f"pvre_pseudo_huber delta must be positive, got {delta}.")
        self.delta = float(delta)

    def evaluate(self, variables):
        overlap = torch.sum(
            variables["velocities"] * variables["forces"],
            dim=-1,
            keepdim=True,
        )
        return self.delta**2 * (torch.sqrt(1.0 + (overlap / self.delta) ** 2) - 1.0)
