"""The TS loss: weighted path losses evaluated at the transition state."""

from __future__ import annotations

import torch

from .terms import TSLossResult, _path_gradient, _TSLoss, evaluate_loss_sum


class TSTimeLoss(_TSLoss):
    r"""The TS loss: weighted path losses evaluated at the TS.

    The loss is

    .. math::

       L_\mathrm{TS} = \sum_j w_j\, \ell_j\big(x(t_\mathrm{TS})\big),

    where :math:`\ell_j` are path losses, :math:`w_j` their weights, and :math:`t_\mathrm{TS}`
    the path parameter ``t`` of the TS that each step's TS search found
    (Hegazy et al., 2026, `arXiv:2611.22272 <https://arxiv.org/abs/2611.22272>`__,
    Supplementary Note B.5, Eq. B47, with a single path loss). Set it with the
    ``optimizer_params`` key ``ts_time_loss``, a dict of the parameters
    below, for example ``{"names": ["F_mag"]}``; see
    :ref:`Transition-state losses <transition-state-losses>`.

    Its path losses can read two variables beyond ``LOSS_VARIABLES``:
    ``reactant_energy`` and ``product_energy``, the energies (eV for atomic
    systems) at ``t = 0`` and ``t = 1`` that the step's TS search compared
    the TS with, each of shape ``[1, 1]``. They are constants (no gradient
    flows through them), so for example ``energies - reactant_energy`` is a
    loss on the forward barrier (see :ref:`The variables <the-variables>`).

    Parameters
    ----------
    names : str or list of str
        The path losses, by their names in ``LOSSES``: built-in
        names (for example ``"E"`` or ``"F_mag"``) or names added with
        :func:`~popcornn.loss.register_loss`.
    scales : float or list of float, optional
        The starting weight of each name; default all 1.
    kwargs : dict, optional
        Constructor arguments per name, for example
        ``{"pvre_huber": {"delta": 0.5}}``.
    schedulers : dict, optional
        A scheduler of the weight per name (see :ref:`Schedulers <schedulers>`);
        each starts from the name's scale.

    Raises
    ------
    ValueError
        If the names, scales, kwargs or schedulers are rejected, or an
        path loss requires a variable that is not available.
    """

    KEY = "ts_time_loss"
    EXTRA_VARIABLES = ("reactant_energy", "product_energy")

    # samples is unused: both losses share add_gradient's signature.
    def add_gradient(self, path, integrator, samples):  # noqa: ARG002
        """Evaluate the loss at the TS and add its gradient to the parameters' ``.grad``."""
        # ts_search stores the endpoint energies detached and on the CPU:
        # move them to the path's device and dtype, one [1, 1] tensor each.
        endpoint_energies = path.endpoint_energies.to(path.t_init).split(1)
        value, _ = evaluate_loss_sum(
            self.terms,
            path.ts_time.detach().reshape(1, 1),
            path,
            extra_variables=dict(
                zip(self.EXTRA_VARIABLES, endpoint_energies, strict=True)
            ),
        )
        # The same parameters the integrator differentiates (frozen potential
        # weights excluded).
        params = [p for p in path.parameters() if p.requires_grad]
        grads = _path_gradient(path, value.sum(), params)
        for p, g in zip(params, grads, strict=True):
            # Out of place: with integrate_gradient=True, p.grad is a view of
            # integral_output.grad_integral, which must keep the path
            # integral's own gradient.
            p.grad = g if p.grad is None else p.grad + g
        return TSLossResult(
            value=value.detach().reshape(()),
            grad_norm=integrator._vector_norm(
                torch.cat([g.reshape(-1) for g in grads])
            ),
        )
