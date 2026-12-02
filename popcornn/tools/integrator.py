from __future__ import annotations

import functools
from dataclasses import dataclass

import torch
from padaquad import adaptive_quadrature

from .integrand import (
    IntegrationEnvelope,
    build_integrand_terms,
    evaluate_integrand_sum,
)


@dataclass(frozen=True)
class SamplesCache:
    """Per-quadrature-point energy + dE/dt samples harvested during integration.

    Shape contract (``P`` = total accepted quadrature points; padaquad returns
    its node-level outputs already flattened across panels, so there is no
    per-panel ``[N, K]`` layout to flatten on our side; with the Gauss–Kronrod
    methods every node is inside its panel, so ``t = 0`` and ``t = 1`` are not
    among the samples):
    - ``time``: ``[P]``, taken from ``IntegralOutput.nodes``'s ``[P, T]``.
    - ``energies``: ``[P, E]`` (typically ``E=1``; potentials may emit a
      decomposed energy tensor).
    - ``dEdt``: ``[P]``, scalar ``dE/dt = ∇E·ẋ = -(F·v).sum(-1)``
      precomputed inside the integrator from the same forces and
      velocities that were already resolved for the loss integrand —
      cached as a scalar so the consumer doesn't carry F (shape ``[D]``)
      around just to recompute the projection.

    The integrator populates this object from the same evaluations that
    produced the gradient integral, so consuming it for transition-state
    finding adds zero extra path-forward calls.
    """

    time: torch.Tensor
    energies: torch.Tensor
    dEdt: torch.Tensor


class PathIntegrator:
    """
    Adaptive-quadrature path integrator.

    Wraps a ``padaquad`` adaptive-quadrature solver with the parts of the
    popcornn API the optimizer uses:

    - the solver is built **once** in ``__init__`` and reused across every
      ``integrate_path`` call,
    - **warm-start**: every call passes the ``IntegrationState`` padaquad
      returned from the previous call (its pruned + refined mesh and batch
      size) back to padaquad, which skips most adaptive-refinement cost when
      the integrand changes only slightly between optimizer steps, and finds
      the batch size only once per integrator,
    - per-term scale schedulers and the integration envelope, whose values
      ``PathOptimizer`` steps once per optimizer step,
    - direct scatter of ``∂L/∂θ`` into ``path.parameters().grad``
      (no separate ``.backward()`` call — we integrate the gradient itself
      with ``take_gradient=False`` and write the result into ``.grad``),
    - a ``grad_integral`` alias on the returned object for the flat
      ``[D]`` integrated gradient, and a ``grad_norm`` field holding
      ``‖∫∇L dt‖`` (L2 or L∞ per ``norm``) used by the convergence check,
    - an optional detached pass that integrates the loss itself (on a
      second solver with its own tolerances), exposed as a ``loss`` field
      for monitoring,
    - an optional ``track_ts`` mode where the integrand emits
      per-quadrature-point ``(energies, dE/dt)`` as padaquad
      ``tracked_variables``, reassembled into a ``SamplesCache`` for
      transition-state finding without any extra path evaluations.
    """

    def __init__(
        self,
        method="gk7",
        integrate_gradient=True,
        path_integrand_names=None,
        path_integrand_scales=None,
        path_integrand_kwargs=None,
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
        path_integrand_schedulers=None,
        integration_envelope=None,
    ):
        """
        Parameters
        ----------
        method : str, default="gk7"
            padaquad quadrature rule. ``gk7`` is the adaptive
            Gauss–Kronrod 7-point rule; chosen as the popcornn default
            after the 2026-05-12 integrator sweep (gg3 NN pseudo-Huber)
            showed it's 30% faster than ``gk21`` at identical TS quality.
            Use ``gk21`` / ``gk31`` for tighter integration if the path
            is unusually rough; padaquad also offers ``gk15`` and
            Clenshaw–Curtis (``cc*``) / Runge–Kutta rules.
        integrate_gradient : bool, default=True
            Selects which of padaquad's two gradient modes to use.

            - ``True`` (integrate-the-gradient): the integrand itself
              computes ``∂L/∂θ`` (a batched Jacobian) and padaquad
              integrates that with ``take_gradient=False`` (no autograd
              through the quadrature). ``result.integral`` is the flat
              ``[D]`` gradient, scattered into ``param.grad`` directly.
              This is the current/default popcornn behavior.
            - ``False`` (gradient-of-the-integral): the integrand returns
              the scalar loss only, padaquad integrates it with
              ``take_gradient=True`` and calls ``.backward()`` on the loss
              integral per batch, accumulating ``∫∂L/∂θ dt`` into
              ``param.grad`` via autograd. This is the pre-fork behavior.

            Both yield the same path gradient ``∫∂L/∂θ dt`` (up to
            quadrature error); they differ in where the derivative is
            taken. ``True`` frees the autograd graph per batch (the
            Jacobian is computed and detached inside the integrand);
            ``False`` keeps the graph for padaquad's backward and lets the
            loss integral fall out for free (no separate ``track_loss``
            pass needed).
        path_integrand_names : str or list of str, optional
            Per-point integrand (or list of them) to integrate. Looked up
            by name in ``PATH_INTEGRANDS``. See ``docs/loss-functions.md``.
        path_integrand_scales : float or list, optional
            Weighting per term when ``path_integrand_names`` is a list.
        path_integrand_kwargs : dict[str, dict], optional
            Per-term constructor kwargs, keyed by integrand name. Only
            parameterized integrands (e.g. ``pvre_huber``'s ``delta``)
            need an entry; unparameterized terms ignore ``kwargs`` even
            when present.
        rtol, atol : float
            Adaptive-quadrature tolerances on the gradient integral.
        norm : str, default='2'
            Vector norm (``"2"`` / ``"max"`` select L2 / L∞) used for two
            things: it is passed to padaquad as ``error_norm``, which reduces
            each panel's ``[D]`` error vector for the accept/reject test
            against ``max(atol, rtol·‖integral‖)``, and it reduces the flat
            ``[D]`` gradient integral to the scalar ``grad_norm`` convergence
            signal read by ``PathOptimizer``.
        max_batch : int, optional
            Maximum number of quadrature points passed to the integrand in
            one call, used as given (it never grows). With
            ``integrate_gradient=True``, and in the ``track_loss`` integral,
            it limits each call's memory, not the total: padaquad evaluates
            every pending panel before accepting or splitting any, and
            ``trade_speed_for_memory`` sets how many of their outputs it holds
            on the device at once. With
            ``integrate_gradient=False`` padaquad evaluates at most
            ``max_batch // nodes-per-panel`` panels and backpropagates through
            them before evaluating more, so it also bounds the working memory;
            there it must be at least the nodes per panel (7 for ``gk7``, 21
            for ``gk21``), else padaquad raises ``ValueError``. Read only at
            construction.

            ``None`` lets padaquad find the size on the first
            ``integrate_path``: it calls the integrand on 10, 100 and 1,000
            copies of one point (fewer when the first pass is smaller), starts
            from the largest call that ran, then grows the batch by factors of
            10 until a call runs out of memory, and retries that call at 0.75
            times its size until it fits. Each solver (gradient and ``track_loss``) finds its own size
            once and passes it, with the mesh, to every later call.

            Out-of-memory errors: padaquad shrinks the batch and retries, and
            the smaller size is kept for the rest of this integrator's life
            (it never grows back). With ``integrate_gradient=False`` an error
            in a backward pass restarts the integral with smaller batches.
            The size does **not** carry across stages built by
            ``Popcornn._optimize`` (one fresh integrator per stage); that is
            intentional, since different stages typically use different
            potentials with different memory profiles.
        trade_speed_for_memory, evaluation_buffer, result_device, record_evaluations
            padaquad's memory options, passed to both solvers. They never
            change which points are evaluated, the mesh or the integral
            (padaquad user guide, "Devices and memory"). They matter when the
            integrand's output is large: with ``integrate_gradient=True`` each
            point's output is the ``[D]`` gradient (D = number of path
            parameters, which grows with the atom count), as in catalysis with
            many atoms kept in the path. See ``docs/memory-and-oom.md``.

            - ``trade_speed_for_memory`` (default True; padaquad's default is
              False): compute the quadrature once ``evaluation_buffer`` bytes
              of values are waiting and move them to ``result_device``, so the
              device holds at most the buffer plus one call's values instead
              of a whole pass's. Without a buffer this costs about 0.2 ms per
              call of the integrand on a GPU. Only with
              ``integrate_gradient=True`` (and in the ``track_loss``
              integral); ignored with ``integrate_gradient=False``, where
              padaquad already holds one call at a time.
            - ``evaluation_buffer`` (default ``5 * 2**30``, 5 GiB; padaquad's
              default is None): bytes of values that may wait on the device
              before their quadrature is computed; None computes it after
              every call. A pass whose values fit in the buffer is integrated
              once, as with ``trade_speed_for_memory=False``, so the buffer
              costs time only for passes larger than it. Ignored unless
              ``trade_speed_for_memory=True`` and ``integrate_gradient=True``.
            - ``result_device`` (default ``"cpu"``): where the values of
              accepted panels and the per-panel results go; None keeps them on
              the integration device, so ``trade_speed_for_memory`` then saves
              little.
            - ``record_evaluations`` (default True): keep the integrand values
              of accepted panels. popcornn does not read them, so False saves
              their copy and memory, but padaquad then builds the next call's
              mesh with ``merge_rule="power_law"`` (and warns). The values
              are recorded on every call with ``track_ts`` on, whatever this
              is, because the transition-state samples are read from them.
        runtime_checks : bool, default=False
            padaquad's ``runtime_checks`` (padaquad's default is True), passed
            to both solvers. True raises ``ValueError`` naming the points
            where the integrand returned NaN or Inf, and checks padaquad's own
            bookkeeping once at the end of each call. False skips these
            checks, which saves time and the temporary arrays the NaN check
            builds (as large as a call's output, the ``[D]`` gradient per
            point); a NaN
            or Inf value is then accepted and reaches the gradient. Turn it on
            to find where a path or potential produces NaN or Inf.
        max_iter : int, default=5
            Maximum adaptive-refinement depth, passed to padaquad as
            ``max_adaptive_splits``: the most times any single quadrature panel
            may be split, after which it is accepted even if it still fails the
            error tolerance. (padaquad has no global iteration count; this is a
            per-panel recursion-depth cap, so the same integer bounds local
            refinement at ~2^max_iter panels rather than total passes.) This
            bounds padaquad's otherwise-uncapped refinement: a *finite*
            integrand whose error never falls below
            ``max(atol, rtol·|integral|)`` (e.g. a near-zero integral against
            ``atol=0``) would otherwise split every panel forever, burning
            unbounded compute. The default of 5 leaves well-behaved integrals
            untouched (production runs converge well before depth 5; verified
            identical grad_norm at 5/10/20 on Müller-Brown). A panel where
            the integrand is NaN/Inf is accepted, not split, so it does not
            refine forever either; with ``runtime_checks=True`` padaquad
            raises a ``ValueError`` naming the offending ``t`` instead.
        track_loss : bool, default=False
            Run a separate detached integral of the scalar loss
            ``∫L(t) dt`` for monitoring. Costs an extra pass; when
            enabled the result is attached as ``IntegralOutput.loss``.
        loss_rtol, loss_atol : float, default=0.0, 1e-4
            Tolerances for the detached loss integral. These defaults are
            independent of ``rtol``/``atol`` and usually tighter, so the
            loss integral can use more nodes than the gradient integral.
        device : torch.device
        dtype : torch.dtype
        initial_mesh : torch.Tensor or sequence, optional
            Starting mesh of each solver's first ``integrate_path`` call:
            increasing times of shape ``[M, 1]`` (a list is converted), cut or
            extended by padaquad to ``t_init`` and ``t_final``. Later calls
            start from the state the solver returned, as without it. ``None``
            (default) lets padaquad draw a random starting mesh from torch's
            global generator, so results then depend on that generator's state
            and on how padaquad draws the mesh; a fixed mesh makes them
            independent of both (the tests use one). padaquad validates the
            mesh and raises ``ValueError`` for a malformed one. It is copied,
            in ``dtype`` (torch's default dtype when ``dtype`` is None, the
            dtype the bounds then get).
        path_integrand_schedulers : dict[str, dict], optional
            Per-term schedulers of the scales, keyed by integrand name, for
            example ``{"vre": {"name": "anneal", "end_value": 1.0,
            "total_iters": 100}}``; each starts from the term's scale. See
            ``popcornn.tools.scheduler`` and ``docs/advanced.md``.
        integration_envelope : dict, optional
            The integration envelope, a weight ``w(t)`` on the path integral:
            the arguments of ``IntegrationEnvelope``, for example
            ``{"name": "sine", "strength": 1000.0, "schedulers":
            {"strength": {"name": "anneal", "end_value": 0.0, "total_iters":
            100}}}``. ``None`` (default) weights every time by 1.
        """
        self.method = method
        self.integrate_gradient = integrate_gradient
        self.atol = atol
        self.rtol = rtol
        self.norm = norm
        # Loss integral is for monitoring; it runs at its own tolerances
        # (loss_rtol/loss_atol), independent of the gradient's.
        self.track_loss = track_loss
        self.loss_rtol = loss_rtol
        self.loss_atol = loss_atol
        self.track_ts = track_ts
        # Read by the solvers at construction only; the TS region loss copies it.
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
            # A copy, in the bounds' dtype: integrate_path builds the bounds in
            # self.dtype, which torch.as_tensor leaves as the default dtype when None.
            else torch.as_tensor(
                initial_mesh,
                dtype=dtype if dtype is not None else torch.get_default_dtype(),
                device=device,
            ).clone()
        )
        self.N_integrals = 0
        # Last result of integrate_path, and the IntegrationState (mesh and
        # batch size) the main and loss solvers returned last; each call starts
        # from its solver's state (padaquad keeps nothing between calls).
        self.integral_output = None
        self._state = None
        self._loss_state = None

        # The weighted integrand terms. Public: the TS region loss gives its
        # integrator its own terms (see TSRegionLoss.__init__).
        if path_integrand_names is None:
            self.terms = []
        else:
            self.terms = build_integrand_terms(
                path_integrand_names,
                path_integrand_scales,
                path_integrand_kwargs,
                schedulers=path_integrand_schedulers,
            )
        self.integration_envelope = (
            None
            if integration_envelope is None
            else IntegrationEnvelope(**integration_envelope)
        )

        # padaquad rejects dtype=None in _set_dtype — coalesce to float64 (on
        # each call, set_dtype_by_input then switches to the dtype of the mesh
        # passed, or of the bounds on the first call). The device is passed
        # unchanged so a GPU index (cuda:1) is kept.
        solver_dtype = self.dtype if self.dtype is not None else torch.float64

        # Build the adaptive-quadrature solver ONCE; reused across every
        # integrate_path call. padaquad keeps no warm-start state: each call
        # starts from the state its solver returned last, self._state (main
        # solver) and self._loss_state (loss solver).
        self._solver = adaptive_quadrature(
            sampling_type="uniform",  # str -> steps.ADAPTIVE_UNIFORM
            method=self.method,
            atol=self.atol,
            rtol=self.rtol,
            max_batch=max_batch,
            max_adaptive_splits=self.max_iter,  # per-panel split-depth cap; bounds refinement
            runtime_checks=self.runtime_checks,
            dtype=solver_dtype,
            device=self.device,
        )

        # Detached loss integral runs on its own solver so it can use its own
        # tolerances and its own warm start (self._loss_state). Only
        # needed in integrate_gradient mode; when integrate_gradient=False the
        # main pass already integrates the loss, so .loss comes for free.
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
        """
        Compute the path gradient and write it into ``param.grad``.

        Sets ``param.grad`` for each path parameter to the integrated
        gradient ``∫₀¹ ∂L/∂θ dt`` (accumulated, so multiple calls
        between ``optimizer.zero_grad()`` compose). Whether the derivative
        is taken inside the integrand (``integrate_gradient=True``) or by
        padaquad backpropagating through the loss integral
        (``integrate_gradient=False``) is set at construction; both land
        the same gradient in ``param.grad``. Also returns the underlying
        padaquad ``IntegrationResult`` enriched with popcornn-level fields:

        - ``.grad_integral``: the flat ``[D]`` gradient of this call alone
          (padaquad's ``.integral`` when ``integrate_gradient=True``; gathered
          from ``param.grad`` after padaquad's backward when ``False``, with
          the gradients of earlier calls set aside during the call and put
          back unchanged if padaquad raises).
        - ``.grad_norm``: ``‖∫∇L dt‖`` of this call alone (L2 or L∞ per
          ``norm``); for the main integral, the convergence trigger read by
          ``PathOptimizer``.
        - ``.loss``: scalar ``∫L(t) dt`` when ``track_loss=True``, else
          ``None``.
        - ``.samples``: ``SamplesCache`` (or ``None``) holding
          per-quadrature-point ``(t, E, dE/dt)`` when ``track_ts=True``.

        Parameters
        ----------
        path : BasePath
            Holds the trainable parameters and potential.
        t_init, t_final : float or torch.Tensor, default 0.0 and 1.0
            Integration bounds, in [0, 1]. Passed to padaquad as 1-D
            ``[1]`` mesh bounds, together with the previous call's state:
            bounds inside its mesh cut it, and a bound outside it extends it
            (padaquad >= 2.0.0).
        settings_from : PathIntegrator, optional
            Another integrator whose run-time settings this call adopts: the
            settings it learned while integrating, as opposed to those it was
            built with. With padaquad that is the batch size of its last call,
            after any out-of-memory reduction; it replaces this integrator's
            own in this call's integral (the ``track_loss`` integral, whose
            points cost far less memory, keeps its own). A future integration method keeps whatever it
            learns at run time in its state and adopts it here, so callers
            need not know what it is. Ignored when ``settings_from`` has not
            integrated yet. The TS region loss passes the stage's integrator.
        """
        # padaquad wants 1-D ``[T]`` mesh bounds (T=1 here), not 0-d. On the
        # first call their dtype sets the solver's working precision; later calls
        # follow the mesh passed, which has that dtype (see __init__).
        t_init_1d = torch.as_tensor(
            t_init, dtype=self.dtype, device=self.device
        ).reshape(1)
        t_final_1d = torch.as_tensor(
            t_final, dtype=self.dtype, device=self.device
        ).reshape(1)

        # Filter out frozen params (requires_grad=False). When a potential
        # is attached via set_potential, it's registered as an nn.Module
        # submodule of the path, so its params appear in path.parameters().
        # Potentials that freeze their weights (e.g. NewtonNet's
        # `model.requires_grad_(False)`) would otherwise trip
        # autograd.grad's "differentiated Tensors does not require grad".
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
            """Evaluate the graph-live weighted integrand sum (``[N]``) and,
            when track_ts is on, the ``(energies, dE/dt)`` tracked tuple
            padaquad carries to the accepted nodes. padaquad passes nodes as
            ``[N, 1]`` (already 2-D) — no unsqueeze. ``dE/dt = -(F·v).sum(-1)``
            reuses the forces/velocities already resolved for the loss."""
            loss, variables = evaluate_integrand_sum(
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
            # Integrate-the-gradient: the integrand returns the per-point
            # batched Jacobian ``∂L/∂θ`` as [N, D]; padaquad integrates it with
            # take_gradient=False (no autograd through the quadrature), so
            # ``result.integral`` is the flat [D] gradient scattered into
            # param.grad below.
            def f(t):
                l_per_t, tracked = _loss_and_tracked(t)
                n = l_per_t.shape[0]
                grad_out = torch.eye(n, device=l_per_t.device, dtype=l_per_t.dtype)
                grads = torch.autograd.grad(
                    outputs=torch.sum(
                        l_per_t, dim=-1
                    ),  # Reduce to scalar for taking gradient
                    inputs=params,
                    grad_outputs=grad_out,
                    is_grads_batched=True,
                )
                jac = torch.cat([g.reshape(n, -1) for g in grads], dim=-1)  # [N, D]
                return jac, tracked

            take_gradient = False
        else:
            # Gradient-of-the-integral: the integrand returns the scalar loss
            # [N, 1] with the graph live; padaquad integrates it with
            # take_gradient=True and calls .backward() on the loss integral
            # per batch, accumulating ``∫∂L/∂θ dt`` into param.grad via autograd.
            def f(t):
                loss, tracked = _loss_and_tracked(t)
                return loss, tracked  # [N, 1], graph live

            take_gradient = True

        # padaquad's memory options, the same for both solvers (the loss solver
        # exists only with integrate_gradient=True). trade_speed_for_memory
        # raises in padaquad with take_gradient=True, and evaluation_buffer
        # without trade_speed_for_memory, so each is passed only where it
        # applies. The TS samples are read from the recorded tracked
        # variables, so track_ts records them.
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

        # Warm start: start from the previous call's state, its mesh (pruned +
        # refined) and batch size (including any out-of-memory reduction), so
        # the batch size is found only on the first call. The first call
        # (state None) starts from initial_mesh, or a fresh random mesh when it
        # is None, and the constructor's max_batch (or padaquad's growing batch
        # size); padaquad takes mesh= or state=, never both. parameters= lets
        # padaquad restart after an out-of-memory error in a backward pass
        # (take_gradient=True) even if the potential uses a custom autograd
        # function.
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
                # settings_from's batch size, which padaquad uses as given;
                # after an out-of-memory error it still shrinks it in-call.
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

        # Recover the flat [D] path gradient into param.grad. In both modes the
        # optimizer reads it back off param.grad, but the source differs:
        if self.integrate_gradient:
            # ``result.integral`` IS the [D] integrated gradient. Scatter it
            # into param.grad, accumulating so multiple integrate_path calls
            # between optimizer.zero_grad() compose.
            flat = result.integral.detach()
            offset = 0
            for p, k in zip(params, sizes, strict=True):
                chunk = flat[offset : offset + k].reshape(p.shape)
                p.grad = chunk if p.grad is None else p.grad + chunk
                offset += k
        else:
            # padaquad already called .backward(), accumulating this call's
            # ∫∂L/∂θ dt into the emptied param.grad. Gather it into a flat [D]
            # vector for grad_norm and the grad_integral alias. (Frozen/untouched
            # params contribute zeros.) Then add the earlier gradients back, out
            # of place, so param.grad holds the same sum autograd would have.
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

        # Surface ‖∫∇L dt‖ as the convergence signal consumed by
        # PathOptimizer's threshold check.
        integral_output.grad_norm = self.vector_norm(flat)

        if self.track_ts:
            integral_output.samples = self._samples_from_result(result)
        else:
            integral_output.samples = None

        # ``.loss`` = scalar ∫L(t) dt when track_loss, else None. padaquad
        # pre-fills ``result.loss`` from its default loss_fxn, so always
        # overwrite it explicitly.
        if not self.track_loss:
            integral_output.loss = None
        elif self.integrate_gradient:
            # The main pass integrated the gradient, not the loss, so run a
            # separate detached loss integral on its own solver (own tolerances).
            def fval(t):
                loss, _ = evaluate_integrand_sum(self.terms, t, path, weight=weight)
                return loss.reshape(t.shape[0], -1).detach()  # [N, 1], bare tensor

            # Warm start from this solver's own state. Its first call finds its
            # own batch size rather than reusing the gradient solver's: the
            # gradient integrand (a batched Jacobian) needs far more memory per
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
            # The main pass already integrated the loss — it's free here.
            integral_output.loss = result.integral.detach()  # [1]

        self.integral_output = integral_output
        self.N_integrals += 1
        return integral_output

    def vector_norm(self, flat: torch.Tensor) -> torch.Tensor:
        """Reduce a flat ``[D]`` gradient to a scalar with this integrator's ``norm``.

        ``"2"`` is the L2 norm and ``"max"`` the L∞ norm. L∞ is closer to
        independent of the MLP's size than L2, which grows like √D and so
        forces the threshold to be retuned per parameter count. Used for
        ``grad_norm`` here and for the gradient norm of the TS loss in
        ``PathOptimizer``, so that both are measured the same way.

        Raises
        ------
        ValueError
            If ``norm`` is neither ``"2"`` nor ``"max"``.
        """
        if self.norm == "2":
            return flat.norm()
        if self.norm == "max":
            return flat.abs().max()
        raise ValueError(f"Unsupported norm {self.norm!r} (choose '2' or 'max').")

    def _samples_from_result(self, result):
        """Build a ``SamplesCache`` from padaquad's accepted-node output.

        ``result.nodes`` (``[P, T]``, T=1) gives the per-quadrature-point
        times; ``result.tracked_variables`` carries the ``(energies, dE/dt)``
        the integrand emitted, returned detached at the accepted nodes and
        aligned with ``nodes``. padaquad already returns these flattened across
        panels (``P`` total points; a mesh point shared by two panels appears
        once, and the Gauss–Kronrod methods evaluate no mesh point at all), so
        we just move them to ``device`` and sort by time, letting consumers
        (TS search) scan in order without an extra ``argsort``.

        Note: unlike the old byte-keyed stitch, these are the *accepted* mesh
        nodes only (rejected-refinement evals are not returned by padaquad).
        """
        if result.tracked_variables is None or result.nodes.shape[0] == 0:
            empty = torch.empty(0, device=self.device, dtype=self.dtype)
            return SamplesCache(time=empty, energies=empty, dEdt=empty)
        energies, dEdt = result.tracked_variables  # [P, E], [P]
        time = result.nodes[..., 0].to(self.device)  # [P]
        energies = energies.to(self.device)  # [P, E]
        dEdt = dEdt.to(self.device)  # [P]
        order = torch.argsort(time)
        return SamplesCache(
            time=time[order], energies=energies[order], dEdt=dEdt[order]
        )
