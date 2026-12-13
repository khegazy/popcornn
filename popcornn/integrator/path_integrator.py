"""The path integrator: the loss and its gradient by adaptive quadrature.

The total loss is assembled in two places: ``build_loss_terms`` in
``popcornn.loss.terms`` builds the weighted terms, which ``PathIntegrator``
holds, and ``evaluate_loss_sum`` in the same module evaluates their sum at the
points the quadrature asks for.
"""

from __future__ import annotations

import functools
import math
import numbers
from dataclasses import dataclass
from typing import ClassVar

import torch
from padaquad import adaptive_quadrature

from popcornn.loss.terms import _path_gradient, build_loss_terms, evaluate_loss_sum
from popcornn.tools.registry import _call_with_config

from .envelopes import IntegrationEnvelope


@dataclass(frozen=True)
class SamplesCache:
    """The energy and its derivative along the path at the points of an integral.

    ``PathIntegrator.integrate_path`` records them, with ``track_ts`` on,
    from the same evaluations of the path and potential that gave the
    gradient, so the TS search (``BasePath.ts_search``) that reads them
    costs no extra evaluation. They are the points of the quadrature panels
    the integral accepted, sorted by ``t``; points of panels it split are
    not kept. With the Gauss–Kronrod methods every point lies inside its
    panel, so ``t = 0`` and ``t = 1`` are not among them.

    Parameters
    ----------
    time : torch.Tensor
        The path parameter ``t`` of each point, shape ``[N]``.
    energies : torch.Tensor
        The energy at each point, shape ``[N, 1]`` (eV for atomic systems).
    dEdt : torch.Tensor
        The derivative of the energy along the path,
        ``dE/dt = -F · dx/dt`` summed over coordinates, shape ``[N]`` (eV
        per unit ``t``).

    Notes
    -----
    When the integral kept no points, all three are empty tensors of shape
    ``[0]``.
    """

    time: torch.Tensor
    energies: torch.Tensor
    dEdt: torch.Tensor


class PathIntegrator:
    r"""Integrate the loss along the path and write its gradient into the path's parameters.

    The loss is the path integral :math:`\int_{t_0}^{t_1} L(t)\,dt` of the
    weighted sum :math:`L` of the path losses, over the path parameter ``t``
    (usually from 0 to 1). The optimizer needs its gradient with respect to
    the path's parameters :math:`\theta`,

    .. math::

       \frac{\partial}{\partial\theta}\int_{t_0}^{t_1} L\,dt
       = \int_{t_0}^{t_1} \frac{\partial L}{\partial\theta}\,dt

    (Hegazy et al., 2026, `arXiv:2611.22272 <https://arxiv.org/abs/2611.22272>`__,
    Sec. 2.1, Eq. 5). ``integrate_path`` computes it with adaptive
    quadrature (numerical integration that places more evaluation points
    where the integrated function changes quickly), from the
    `padaquad <https://github.com/khegazy/padaquad>`__ package, and writes it
    into each parameter's ``.grad``, ready for the optimizer's step.

    - **Warm start.** Each call starts from the points (the mesh of
      quadrature panels) and the batch size that the previous call ended
      with, so that little refinement is left to do when the integrated
      function changes only slightly between optimizer steps, and the batch size is
      found only once per integrator.
    - **Optional extras.** With ``track_loss`` it also integrates the loss
      itself, for monitoring. With ``track_ts`` it records the energy and
      its derivative at the points of the integral for the TS search.
    - **Scheduled values.** The weights of its terms and its integration
      envelope (a weight on the integral that depends on ``t``) can change
      once per optimizer step; ``PathOptimizer`` advances them.

    ``Popcornn`` builds one per stage from the stage's ``integrator_params``
    (see :ref:`integrator_params <integrator_params>`).
    """

    # The key of a stage that sets this class, for error messages.
    KEY: ClassVar[str] = "integrator_params"

    def __init__(
        self,
        method="gk7",
        integrate_gradient=True,
        loss_names=None,
        loss_scales=None,
        loss_kwargs=None,
        rtol=1.0,
        atol=0.0,
        norm="2",
        max_batch=None,
        trade_speed_for_memory=True,
        evaluation_buffer=5 * 2**30,
        result_device="cpu",
        record_evaluations=True,
        runtime_checks=False,
        max_iter=5,
        track_loss=False,
        loss_rtol=0.0,
        loss_atol=0.0001,
        track_ts=False,
        device=None,
        dtype=None,
        initial_mesh=None,
        loss_schedulers=None,
        integration_envelope=None,
    ):
        r"""Build the quadrature solvers and the weighted path losses.

        Parameters
        ----------
        method : str, default "gk7"
            The quadrature rule of each panel, a method name of padaquad.
            ``"gk7"`` is the adaptive Gauss–Kronrod rule with 7 points per
            panel, whose error estimate comes from the 3-point Gauss rule
            on the same points. padaquad also offers ``"gk15"``, ``"gk21"``
            and ``"gk31"``, which have more points per panel, and the
            Clenshaw–Curtis (``"cc5"`` to ``"cc65"``) and Runge–Kutta
            (``"adaptive_heun"``, ``"fehlberg2"``, ``"bosh3"``,
            ``"dopri5"``) rules. The example configurations all use
            ``"gk7"``.
        integrate_gradient : bool, default True
            How the gradient is computed. Both give the same gradient
            :math:`\int \partial L/\partial\theta\,dt`, up to the integration
            error.

            - True: integrate the gradient. At each point the integrated function
              is the gradient :math:`\partial L/\partial\theta` itself, computed with
              autograd (PyTorch's automatic differentiation) for a batch of
              points at once, and padaquad integrates that vector. The
              points are then placed where the gradient changes quickly.
              The loss itself needs a separate integral (``track_loss``).
            - False: differentiate the integral. padaquad integrates the
              loss :math:`L` and backpropagates through its integral to the
              parameters, so the points are placed where the loss changes
              quickly, and the loss comes with the gradient at no extra
              cost (``track_loss`` is then free). It needs much less memory
              per call, but ``rtol`` and ``atol`` then bound the error of
              the loss, not of the gradient; see
              :ref:`What one call costs <what-one-call-costs>`.
        loss_names : str or list of str, optional
            The path loss, or a list of path losses whose weighted
            sum is integrated, by their names in
            :data:`~popcornn.loss.base_loss.LOSSES`: the built-in
            ``"pvre"``, ``"pvre_pseudo_huber"``, ``"pvre_huber"``,
            ``"pvre_squared"``, ``"pvre_mag"``, ``"vre"``, ``"vre_error"``,
            ``"geodesic"``, ``"E"`` and ``"F_mag"`` (see
            :ref:`Loss functions <loss-functions>`), or names added with
            :func:`~popcornn.loss.register_loss` (see
            :ref:`Custom losses <custom-losses>`). Each name may
            appear once. Required in practice: an integrator built without
            them is accepted, but its ``integrate_path`` raises
            ``ValueError``, so a stage without them fails at its first
            iteration.
        loss_scales : float or list of float, optional
            The starting weight of each path loss, one per name; None gives
            all 1.
        loss_kwargs : dict, optional
            Constructor arguments per loss name, for example
            ``{"pvre_pseudo_huber": {"delta": 0.05}}``. Only path losses that
            take arguments need an entry. A key that is not in
            ``loss_names`` raises ``ValueError``.
        rtol : float, default 1.0
            The relative tolerance of the gradient integral. Each panel is
            accepted on its own once the norm of its error estimate is below
            the larger of ``atol`` and ``rtol`` times the norm of the
            current estimate of the whole integral (both norms taken with
            ``norm``), so the error of the whole integral can be several
            times that. At ``rtol=1.0`` the gradient norm that the
            convergence check reads is therefore noisy near convergence. A
            smaller value costs more points per iteration (about 1.7 times
            at ``rtol=0.1`` in a Müller–Brown test) and did not make the
            stopping iteration less variable there. See
            :ref:`Integrator tolerances <integrator-tolerances>` for why the
            default is 1, and
            :ref:`If a stage does not converge <if-a-stage-does-not-converge>`.
        atol : float, default 0.0
            The absolute tolerance of the gradient integral; see ``rtol``.
        norm : {"2", "max"}, default "2"
            The vector norm used for the gradient: ``"2"`` is the Euclidean
            (L2) norm and ``"max"`` the largest absolute entry (L∞ norm). It
            is used both in padaquad's accept test above and to reduce the
            gradient to ``grad_norm``, the number the convergence check
            compares with :confval:`optimizer_params.threshold`. It is a
            string: in YAML, quote it (``norm: '2'``). Any other value, the
            number 2 included, raises ``ValueError``.
        max_batch : int, optional
            The most points passed to the path and potential in one call.
            It is the setting that bounds the memory of one call, which with
            ``integrate_gradient=True`` grows with the square of the number
            of points (see :ref:`What one call costs <what-one-call-costs>`).
            With ``integrate_gradient=True``, and in the ``track_loss``
            integral, it limits the memory of each call, not the total:
            padaquad evaluates every pending panel before accepting or
            splitting any, and ``trade_speed_for_memory`` sets how many of
            their outputs it holds at once. With ``integrate_gradient=False``
            it also bounds the working memory, and must be at least the
            number of points per panel (7 for ``gk7``), else padaquad raises
            ``ValueError``. None lets padaquad choose the size on the first
            call: it tries calls of 10, 100 and 1,000 points, grows the
            batch by factors of 10 while more points are waiting, until a
            call runs out of memory, and retries that call at 0.75 times its
            size (0.5 times for a test call of 10 points or fewer) until it
            fits. After
            an out-of-memory error padaquad shrinks the batch and keeps the
            smaller size for the rest of this integrator's life; a new
            stage builds a new integrator and starts again. On a CPU, set
            it: there a call that does not fit can get the process killed
            instead of raising an error. See :ref:`Memory options <memory-options>`.
        trade_speed_for_memory : bool, default True
            Compute the quadrature once ``evaluation_buffer`` bytes of
            values of the integrated function are waiting, and move those values to
            ``result_device``, so that the device holds at most the buffer
            plus one call's values instead of a whole refinement pass's
            (padaquad's default is False). It never changes the points, the
            mesh or the integral. It matters when each point's output is
            large: with ``integrate_gradient=True`` the output is the
            gradient, one entry per parameter of the path, which grows with
            the number of atoms. It does not lower the memory of one call
            (that is ``max_batch``'s role). Ignored with
            ``integrate_gradient=False``. On a CPU, where ``result_device``
            is the integration device, it saves nothing, and padaquad warns
            so at the first integral of each solver; set it to False there.
            See :ref:`Memory options <memory-options>`.
        evaluation_buffer : int or None, default 5368709120
            The bytes of values of the integrated function (5 GiB by default) that may wait
            on the device before their quadrature is computed; None computes
            it after every call (padaquad's default). A pass whose values
            fit in the buffer is integrated at once, so the buffer costs time
            only for passes larger than it. Used only with
            ``trade_speed_for_memory=True`` and ``integrate_gradient=True``.
        result_device : str or None, default "cpu"
            Where the values of accepted panels and the per-panel results
            are kept; None keeps them on the integration device, where
            ``trade_speed_for_memory`` then saves little memory.
        record_evaluations : bool, default True
            Keep the values of the integrated function at accepted panels. popcornn does not
            read them, so False saves their memory, but padaquad then builds
            the next call's mesh with its ``"power_law"`` merge rule and
            warns. They are always kept while ``track_ts`` is on, because
            the TS samples are read from them.
        runtime_checks : bool, default False
            padaquad's checks while integrating (padaquad's default is
            True): raise ``ValueError`` naming the points where the
            integrated function is NaN or infinite, and check padaquad's own
            bookkeeping once per call. False skips them, which saves time
            and temporary memory as large as a call's output; a NaN or
            infinite value then reaches the gradient. Turn it on to locate
            where a path or potential gives NaN or infinite values.
        max_iter : int, default 5
            The most times any one panel may be split (padaquad's
            ``max_adaptive_splits``), after which it is accepted even if it
            fails the tolerance. This bounds the refinement of an integrated function
            whose error never falls below the tolerance, for example an
            integral near zero with ``atol=0``, or the corners of ``pvre``
            (where :math:`\mathbf{v} \cdot \mathbf{F}` changes sign).
        track_loss : bool, default False
            Also integrate the loss :math:`\int L\,dt` itself, without gradient,
            for monitoring; ``integrate_path`` then returns it as ``loss``.
            With ``integrate_gradient=True`` this is a second integral, on
            its own solver with its own tolerances; with
            ``integrate_gradient=False`` it comes at no extra cost.
        loss_rtol : float, default 0.0
            The relative tolerance of the ``track_loss`` integral,
            independent of ``rtol``; see ``loss_atol``.
        loss_atol : float, default 1e-4
            The absolute tolerance of the ``track_loss`` integral,
            independent of ``atol``. The two loss tolerances are usually
            tighter than the gradient's, so this
            integral can use more points than the gradient integral. With
            the defaults, padaquad often logs "The integral did not
            converge" for this integral, because ``max_iter`` stops its
            refinement (5 times in 20 Müller–Brown steps, measured on a CPU
            in float32). The warning concerns only the reported ``loss``,
            not the gradient the optimizer uses. A larger ``loss_atol``
            (1e-2 there) or ``max_iter`` (10 there; it also applies to the
            gradient integral) removed it.
        track_ts : bool, default False
            Record the energy and ``dE/dt`` at the points of the integral
            for the TS search; ``integrate_path`` then returns them as
            ``samples``. This makes every call compute the energies, forces
            and velocities even if the path losses do not need them.
        device : torch.device or str, optional
            The device of the integration and its results. It must be the
            path's device (for example ``reaction_path.device`` for a ``Popcornn``
            object ``reaction_path``), or ``integrate_path`` raises ``ValueError``.
            None leaves the choice to padaquad, which then uses a
            GPU when one is available, so on a machine with a GPU a path on
            the CPU needs ``device="cpu"``.
        dtype : torch.dtype, optional
            The floating-point type of the integration bounds, the mesh and
            hence the integral. It must be the path's dtype (for example
            ``reaction_path.dtype``), or ``integrate_path`` raises ``ValueError``. None
            runs the integral in torch's default dtype (float32 unless
            changed), which suits a path in float32 only.
        initial_mesh : torch.Tensor or sequence, optional
            The starting panel boundaries of each solver's first call:
            increasing values of ``t``, shape ``[M, 1]`` for ``M``
            boundaries (a list is converted; for example
            ``[[0.0], [0.3], [0.7], [1.0]]``), cut or extended by padaquad
            to the integration bounds. Later calls start from the previous
            call's mesh as usual. None lets padaquad draw a random starting
            mesh from torch's global random number generator, so results
            then depend on its state; a fixed mesh removes that dependence.
            padaquad raises ``ValueError`` for a malformed mesh. It is
            copied, in ``dtype``.
        loss_schedulers : dict, optional
            A scheduler of the weight per loss name, for example
            ``{"vre": {"name": "anneal", "end_value": 1.0, "total_iters":
            100}}``, each a :ref:`scheduler dict <scheduler-dict>`; each
            starts from the loss's scale. A key that is not in
            ``loss_names`` raises ``ValueError``. See
            :ref:`Schedulers <schedulers>`.
        integration_envelope : dict, optional
            The integration envelope, a weight :math:`w(t)` on the path
            integral that depends on ``t``, used to emphasize the ends of the
            path early in a stage. Its keys are the arguments of
            :class:`~popcornn.integrator.envelopes.IntegrationEnvelope`: ``name``
            (``"sine"``, ``"poly"``, ``"gauss"``, ``"sine_gauss"``, or a
            name added with :func:`~popcornn.integrator.envelopes.register_envelope`),
            ``strength``, the envelope's own parameters (``order`` for
            ``"poly"``, ``variance`` for ``"gauss"`` and ``"sine_gauss"``)
            and ``schedulers`` of these, keyed by parameter; for example
            ``{"name": "sine", "strength": 1000.0}``. None weights every
            ``t`` by 1. See :ref:`Integration envelope <integration-envelope>`.

        Raises
        ------
        ValueError
            If the loss names, scales, kwargs or schedulers, or the
            integration envelope, are rejected (see
            :func:`~popcornn.loss.build_loss_terms`), if ``loss_scales``,
            ``loss_kwargs`` or ``loss_schedulers`` is given without
            ``loss_names``,
            if ``norm`` is not the string ``"2"`` or ``"max"``, if
            ``rtol``, ``atol``, ``loss_rtol`` or ``loss_atol`` is not a
            finite number >= 0, or if padaquad rejects a setting.
        TypeError
            If a path loss does not take an argument given for it in
            ``loss_kwargs`` (for example ``{"pvre": {"delta":
            1.0}}``), or ``integration_envelope`` lacks ``name`` or
            ``strength``.
        """
        if norm not in ("2", "max"):
            raise ValueError(f"norm must be the string '2' or 'max'; got {norm!r}.")
        # Checked here because padaquad also accepts a bool or a numeric string.
        for key, tol in (
            ("rtol", rtol),
            ("atol", atol),
            ("loss_rtol", loss_rtol),
            ("loss_atol", loss_atol),
        ):
            if isinstance(tol, bool) or not (
                isinstance(tol, numbers.Real) and math.isfinite(tol) and tol >= 0
            ):
                raise ValueError(f"{key} must be a finite number >= 0; got {tol!r}.")
        self.method = method
        self.integrate_gradient = integrate_gradient
        self.atol = atol
        self.rtol = rtol
        self.norm = norm
        # The loss integral is for monitoring; it runs at its own tolerances
        # (loss_rtol, loss_atol), independent of the gradient's.
        self.track_loss = track_loss
        self.loss_rtol = loss_rtol
        self.loss_atol = loss_atol
        self.track_ts = track_ts
        # The solvers read max_batch only here, at construction; the TS region
        # loss copies it into its own integrator.
        self.max_batch = max_batch
        self.max_iter = max_iter
        self.trade_speed_for_memory = trade_speed_for_memory
        self.evaluation_buffer = evaluation_buffer
        self.result_device = result_device
        self.record_evaluations = record_evaluations
        self.runtime_checks = runtime_checks
        self.device = device
        self.dtype = dtype
        self.initial_mesh = (
            None
            if initial_mesh is None
            # A copy, in the dtype of the bounds: integrate_path builds the bounds
            # in self.dtype, which torch.as_tensor turns into the default dtype
            # when it is None.
            else torch.as_tensor(
                initial_mesh,
                dtype=dtype if dtype is not None else torch.get_default_dtype(),
                device=device,
            ).clone()
        )
        # The number of integrate_path calls so far.
        self._n_integrals = 0
        # The last result of integrate_path, and the IntegrationState (mesh and
        # batch size) that the main and loss solvers returned last. Each call
        # starts from its solver's state, since padaquad keeps nothing between
        # calls.
        self.integral_output = None
        self._state = None
        self._loss_state = None

        # The weighted loss terms. Public, because the TS region loss sets
        # its integrator's terms to its own (see TSRegionLoss.__init__).
        if loss_names is None:
            ignored = [
                key
                for key, value in (
                    ("loss_scales", loss_scales),
                    ("loss_kwargs", loss_kwargs),
                    ("loss_schedulers", loss_schedulers),
                )
                if value is not None
            ]
            if ignored:
                raise ValueError(
                    f"{self.KEY} has {', '.join(ignored)} but no loss_names, "
                    "so they would be ignored. Set loss_names, or remove them."
                )
            self.terms = []
        else:
            self.terms = build_loss_terms(
                loss_names,
                loss_scales,
                loss_kwargs,
                schedulers=loss_schedulers,
                where=(f"{self.KEY}.loss_kwargs", f"{self.KEY}.loss_schedulers"),
            )
        self.integration_envelope = (
            None
            if integration_envelope is None
            else _call_with_config(
                IntegrationEnvelope,
                integration_envelope,
                f"{self.KEY}.integration_envelope",
            )
        )

        # padaquad rejects dtype=None, so use float64 then. On each call
        # padaquad switches to the dtype of the mesh passed (of the bounds on
        # the first call). The device is passed unchanged, so that a GPU index
        # such as cuda:1 is kept.
        solver_dtype = self.dtype if self.dtype is not None else torch.float64

        # The solvers are built once and reused by every integrate_path call.
        # padaquad keeps no warm-start state: each call starts from the state
        # its solver returned last, self._state (main solver) and
        # self._loss_state (loss solver).
        self._solver = adaptive_quadrature(
            sampling_type="uniform",  # The same node fractions on every panel.
            method=self.method,
            atol=self.atol,
            rtol=self.rtol,
            max_batch=max_batch,
            max_adaptive_splits=self.max_iter,  # The most splits of any one panel.
            runtime_checks=self.runtime_checks,
            dtype=solver_dtype,
            device=self.device,
        )

        # The detached loss integral runs on its own solver, so that it has its
        # own tolerances and its own warm start (self._loss_state). It is needed
        # only with integrate_gradient=True: otherwise the main integral is the
        # loss integral, so .loss comes at no extra cost.
        if self.integrate_gradient:
            self._loss_solver = adaptive_quadrature(
                sampling_type="uniform",
                method=self.method,
                atol=self.loss_atol,
                rtol=self.loss_rtol,
                max_batch=max_batch,
                max_adaptive_splits=self.max_iter,
                runtime_checks=self.runtime_checks,
                dtype=solver_dtype,
                device=self.device,
            )

    def integrate_path(
        self,
        path,
        t_init=0.0,
        t_final=1.0,
        settings_from=None,
    ):
        r"""Integrate the loss's gradient along the path into the parameters' ``.grad``.

        Adds :math:`\int_{t_\mathrm{init}}^{t_\mathrm{final}} \partial L/\partial\theta\,dt`
        to the ``.grad`` of each trainable parameter of the path, so that
        several calls between two ``optimizer.zero_grad()`` calls add up.
        Parameters with ``requires_grad=False``, such as the frozen weights
        of a machine-learned potential, are left out. The call starts from
        the state (mesh and batch size) of this integrator's previous call.

        Parameters
        ----------
        path : BasePath
            The path (a :class:`~popcornn.path.BasePath`, for
            example ``Popcornn(...).path``), with its potential set, on this
            integrator's ``device`` and in its ``dtype``.
        t_init, t_final : float or torch.Tensor, default 0.0 and 1.0
            The bounds of the integral in the path parameter ``t``, with
            ``0 <= t_init < t_final <= 1`` (the path's ``t_init`` and
            ``t_final``). The previous call's mesh is cut to them, or
            extended if a bound lies outside it.
        settings_from : PathIntegrator, optional
            Another integrator whose run-time settings this call adopts:
            what it learned while integrating, as opposed to what it was
            built with. With padaquad, that is the batch size of its last
            call, after any reduction for lack of memory; it replaces this
            integrator's own in this call's gradient integral (the
            ``track_loss`` integral, whose points cost far less memory,
            keeps its own). Ignored when ``settings_from`` has not
            integrated yet. The TS region loss passes the stage's
            integrator.

        Returns
        -------
        padaquad.IntegrationResult
            padaquad's result of the main integral; its fields are
            described in `padaquad's documentation <https://khegazy.github.io/padaquad/>`__.
            Among them, ``integral`` is the integral and ``integral_error``
            its estimated error, and ``converged`` is True when every
            accepted panel meets the quadrature's tolerance: it concerns the
            numerical integral, not the convergence check of the
            optimization (``PathOptimizer.converged``). popcornn adds four
            fields:

            - ``grad_integral``: the gradient of this call alone, a
              ``torch.Tensor`` with one entry per trainable parameter of the
              path, in the order of ``path.parameters()``.
            - ``grad_norm``: the norm of ``grad_integral`` (``norm``), a 0-d
              tensor. For the main integral of a step, this is what the
              convergence check reads.
            - ``loss``: :math:`\int L\,dt`, a tensor of shape ``[1]``, when
              ``track_loss`` is on; None otherwise.
            - ``samples``: a ``SamplesCache`` of the energy and ``dE/dt`` at
              the points of the integral when ``track_ts`` is on; None
              otherwise.

            The result is also stored as ``self.integral_output``.

        Raises
        ------
        ValueError
            If the integrator has no path losses (it was built without
            ``loss_names``), if the path is not on this
            integrator's ``device`` or not in its ``dtype``, if the bounds do
            not satisfy ``0 <= t_init < t_final <= 1``, if a path loss
            returns the wrong shape, or if padaquad rejects the integral (for
            example a NaN or infinite path loss with ``runtime_checks`` on).
        """
        if not self.terms:
            raise ValueError(
                "The integrator has no path losses: set loss_names, "
                "for example to 'pvre', in integrator_params."
            )
        # padaquad resolves device=None to a device with an index (cuda:0), as
        # torch does for the path's tensors, so the two compare equal.
        dtype = self.dtype if self.dtype is not None else torch.get_default_dtype()
        if path.t_init.device != self._solver.device or path.t_init.dtype != dtype:
            raise ValueError(
                f"The path is on {path.t_init.device} in {path.t_init.dtype}, but "
                f"the integrator runs on {self._solver.device} in {dtype}: build "
                "PathIntegrator with device=path.device and dtype=path.dtype."
            )
        if not (
            float(path.t_init) <= float(t_init) < float(t_final) <= float(path.t_final)
        ):
            raise ValueError(
                f"The integration bounds must satisfy {float(path.t_init):g} <= "
                f"t_init < t_final <= {float(path.t_final):g}; got "
                f"t_init={float(t_init)}, t_final={float(t_final)}."
            )
        # padaquad wants the bounds as 1-D tensors of shape [1], not 0-d. On the
        # first call their dtype sets the solver's working precision; later
        # calls follow the mesh passed, which has that dtype (see __init__).
        t_init_1d = torch.as_tensor(
            t_init, dtype=self.dtype, device=self.device
        ).reshape(1)
        t_final_1d = torch.as_tensor(
            t_final, dtype=self.dtype, device=self.device
        ).reshape(1)

        # Leave out frozen parameters (requires_grad=False). set_potential
        # registers the potential as a submodule of the path, so its weights
        # appear in path.parameters(). A potential that freezes its weights
        # (for example NewtonNet, with model.requires_grad_(False)) would
        # otherwise make autograd.grad raise "One of the differentiated Tensors
        # does not require grad".
        params = [p for p in path.parameters() if p.requires_grad]
        sizes = [p.numel() for p in params]

        also_resolve = ("energies", "forces", "velocities") if self.track_ts else ()
        weight = (
            None
            if self.integration_envelope is None
            else functools.partial(
                self.integration_envelope, t_init=t_init_1d, t_final=t_final_1d
            )
        )

        def _loss_and_tracked(t):
            """Return the weighted loss sum at ``t`` and the tracked TS samples.

            ``t`` is padaquad's batch of points, shape ``[N, 1]``. The sum,
            shape ``[N, 1]``, keeps its autograd graph. With ``track_ts`` on,
            the second value is the tuple ``(energies, dE/dt)``, of shapes
            ``[N, 1]`` and ``[N]``, which padaquad returns at the accepted
            points; ``dE/dt = -(F · v)`` reuses the forces and velocities
            already computed for the path losses. Otherwise it is None.
            """
            loss, variables = evaluate_loss_sum(
                self.terms,
                t,
                path,
                also_resolve=also_resolve,
                weight=weight,
            )
            tracked = None
            if self.track_ts:
                dEdt = -torch.sum(variables["forces"] * variables["velocities"], dim=-1)
                tracked = (variables["energies"], dEdt)
            return loss, tracked

        if self.integrate_gradient:
            # Integrate the gradient: the integrated function returns the gradient dL/dθ
            # at each point, shape [N, n_params], and padaquad integrates it
            # with take_gradient=False (no autograd through the quadrature), so
            # result.integral is the flat gradient, written into .grad below.
            def f(t):
                l_per_t, tracked = _loss_and_tracked(t)
                n = l_per_t.shape[0]
                # The quadrature needs dL(t_i)/dθ at each point separately, since
                # it weights the points differently and estimates each panel's
                # error from them. outputs has one value per point, shape [n];
                # with is_grads_batched=True autograd runs one vectorized
                # backward pass per row of grad_outputs, and row i of the
                # identity selects point i alone, so row i of the result is
                # dL(t_i)/dθ. A grad_outputs row covering several points would
                # give the sum of their gradients instead, and a path loss
                # whose row i reads other points (the rule "each row depends
                # only on its own point" of docs/user_guide/extending.md) would
                # put their dependence into row i. Every one of the n
                # rows passes back through the graph of all n points, so the
                # memory of one call grows with n**2; this is why max_batch,
                # which bounds n, bounds the memory per call.
                grad_out = torch.eye(n, device=l_per_t.device, dtype=l_per_t.dtype)
                grads = _path_gradient(
                    path,
                    torch.sum(l_per_t, dim=-1),
                    params,
                    grad_outputs=grad_out,
                    is_grads_batched=True,
                )
                # Shape [N, n_params], one entry per trainable parameter.
                jac = torch.cat([g.reshape(n, -1) for g in grads], dim=-1)
                return jac, tracked

            take_gradient = False
        else:
            # Differentiate the integral: the integrated function returns the loss, shape
            # [N, 1], with its graph; padaquad integrates it with
            # take_gradient=True and calls .backward() on the loss integral of
            # each batch, which adds the gradient into .grad through autograd.
            def f(t):
                loss, tracked = _loss_and_tracked(t)
                return loss, tracked  # [N, 1], with its autograd graph

            take_gradient = True

        # padaquad's memory options, the same for both solvers (the loss solver
        # exists only with integrate_gradient=True). padaquad raises for
        # trade_speed_for_memory with take_gradient=True, and for
        # evaluation_buffer without trade_speed_for_memory, so each is passed
        # only where it applies. The TS samples are read from the recorded
        # tracked variables, so track_ts turns recording on.
        memory_options = {
            "result_device": self.result_device,
            "record_evaluations": self.record_evaluations or self.track_ts,
        }
        if self.integrate_gradient:
            memory_options["trade_speed_for_memory"] = self.trade_speed_for_memory
            if self.trade_speed_for_memory:
                memory_options["evaluation_buffer"] = self.evaluation_buffer

        # With integrate_gradient=False, padaquad's backward adds into
        # param.grad, which may already hold the gradients of earlier calls
        # since zero_grad (for example the path integral before the TS region
        # integral). Set them aside, so that grad_integral and grad_norm below
        # are this call's own; they are added back after the call, or put back
        # alone if padaquad raises, so that they are never lost.
        earlier_grads = None
        if not self.integrate_gradient:
            earlier_grads = [p.grad for p in params]
            for p in params:
                p.grad = None

        # Warm start: begin from the previous call's state, its refined and
        # merged mesh and its batch size (after any out-of-memory reduction),
        # so that the batch size is searched for only on the first call. The
        # first call (state None) starts from initial_mesh, or a random mesh
        # when it is None, and the constructor's max_batch (or padaquad's
        # growing batch size); padaquad takes mesh= or state=, never both.
        # parameters= lets padaquad restart after an out-of-memory error in a
        # backward pass (take_gradient=True) even if the potential uses a
        # custom autograd function.
        try:
            result, self._state = self._solver.integrate(
                f,
                state=self._state,
                mesh=self.initial_mesh if self._state is None else None,
                mesh_init=t_init_1d,
                mesh_final=t_final_1d,
                parameters=params,
                error_norm=self.norm,
                take_gradient=take_gradient,  # see integrate_gradient branch above
                # The warm start relies on padaquad's batch-size rules (read
                # from padaquad's AdaptiveQuadrature.integrate): a max_batch passed
                # here is used as given and never grown, though padaquad still
                # shrinks it within the call after an out-of-memory error. With
                # None it takes the state's batch size, which grows by factors
                # of 10 until a call runs out of memory and then stays; with no
                # state either, the constructor's max_batch, else its own test
                # calls. The returned state carries the size to the next call.
                max_batch=(
                    None
                    if settings_from is None or settings_from._state is None
                    else settings_from._state.max_batch
                ),
                **memory_options,
            )
        except BaseException:
            # Drop the partial gradient of this call; restore the earlier one.
            if earlier_grads is not None:
                for p, earlier in zip(params, earlier_grads, strict=True):
                    p.grad = earlier
            raise

        integral_output = result

        # Put this call's flat gradient into .grad (one entry per trainable
        # parameter). The optimizer reads .grad in both modes, but the source
        # differs.
        if self.integrate_gradient:
            # result.integral is the integrated gradient. Split it among the
            # parameters and add it to .grad (out of place), so that several
            # integrate_path calls between two zero_grad calls add up.
            flat = result.integral.detach()
            offset = 0
            for p, k in zip(params, sizes, strict=True):
                chunk = flat[offset : offset + k].reshape(p.shape)
                p.grad = chunk if p.grad is None else p.grad + chunk
                offset += k
        else:
            # padaquad already called .backward(), which put this call's
            # gradient into the emptied .grad. Gather it into one flat vector
            # for grad_integral and grad_norm (a parameter the loss does not
            # reach contributes zeros). Then add the earlier gradients back, out
            # of place, so that .grad holds the same sum autograd would have.
            flat = torch.cat(
                [
                    p.grad.reshape(-1)
                    if p.grad is not None
                    else p.new_zeros(k).reshape(-1)
                    for p, k in zip(params, sizes, strict=True)
                ]
            ).detach()
            for p, earlier in zip(params, earlier_grads, strict=True):
                if earlier is not None:
                    p.grad = earlier if p.grad is None else earlier + p.grad
        integral_output.grad_integral = flat

        # The norm of this call's gradient, which PathOptimizer's convergence
        # check reads.
        integral_output.grad_norm = self._vector_norm(flat)

        if self.track_ts:
            integral_output.samples = self._samples_from_result(result)
        else:
            integral_output.samples = None

        # .loss is the integral of L when track_loss is on, else None. padaquad
        # fills result.loss itself, so it is always overwritten here.
        if not self.track_loss:
            integral_output.loss = None
        elif self.integrate_gradient:
            # The main integral was of the gradient, not the loss, so run a
            # separate detached loss integral on the loss solver, at its own
            # tolerances.
            def fval(t):
                loss, _ = evaluate_loss_sum(self.terms, t, path, weight=weight)
                # Shape [N, 1], with no tracked values.
                return loss.reshape(t.shape[0], -1).detach()

            # Warm start from this solver's own state. Its first call finds its
            # own batch size rather than reusing the gradient solver's: the
            # gradient function (a batched Jacobian) needs far more memory per
            # point, and a size that ran out of memory never grows again.
            loss_result, self._loss_state = self._loss_solver.integrate(
                fval,
                state=self._loss_state,
                mesh=self.initial_mesh if self._loss_state is None else None,
                mesh_init=t_init_1d,
                mesh_final=t_final_1d,
                error_norm=self.norm,
                take_gradient=False,
                **memory_options,
            )
            integral_output.loss = loss_result.integral.detach()  # [1]
        else:
            # The main integral was the loss integral, so the loss is already known.
            integral_output.loss = result.integral.detach()  # [1]

        self.integral_output = integral_output
        self._n_integrals += 1
        return integral_output

    def _vector_norm(self, flat: torch.Tensor) -> torch.Tensor:
        """Reduce a flat gradient to one number with this integrator's ``norm``.

        ``"2"`` is the Euclidean (L2) norm and ``"max"`` the largest
        absolute entry (L∞ norm). The L2 norm of a gradient grows with the
        number of path parameters, roughly as its square root if the entries
        are of similar size, so a threshold on it depends on the network's
        size; the L∞ norm depends on it less. Used for ``grad_norm`` here and
        for the gradient norm of the TS loss, so that both are measured the
        same way.

        Parameters
        ----------
        flat : torch.Tensor
            The gradient, with one entry per trainable parameter of the path.

        Returns
        -------
        torch.Tensor
            The norm, a 0-d tensor.
        """
        if self.norm == "2":
            return flat.norm()
        return flat.abs().max()

    def _samples_from_result(self, result):
        """Build a ``SamplesCache`` from padaquad's result at the accepted points.

        ``result.nodes`` (shape ``[N, 1]``) gives the ``t`` of each point,
        and ``result.tracked_variables`` the ``(energies, dE/dt)`` that the
        function returned there, detached and in the same order. padaquad
        returns these for all accepted panels together, with a point shared
        by two panels once (the Gauss–Kronrod methods evaluate no panel
        boundary at all), and only for accepted panels: the evaluations of
        panels it split are not returned. They are moved to ``self.device``
        and sorted by ``t``, so that the TS search can scan them in order.
        """
        if result.tracked_variables is None or result.nodes.shape[0] == 0:
            empty = torch.empty(0, device=self.device, dtype=self.dtype)
            return SamplesCache(time=empty, energies=empty, dEdt=empty)
        energies, dEdt = result.tracked_variables  # [N, 1], [N]
        time = result.nodes[..., 0].to(self.device)  # [N]
        energies = energies.to(self.device)
        dEdt = dEdt.to(self.device)
        order = torch.argsort(time)
        return SamplesCache(
            time=time[order], energies=energies[order], dEdt=dEdt[order]
        )
