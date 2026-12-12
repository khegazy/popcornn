"""The TS region loss: weighted path losses integrated over a window around the transition state."""

from __future__ import annotations

import math
from typing import ClassVar

import torch

from .base_loss import TSLossResult, _TSLoss


class TSRegionLoss(_TSLoss):
    r"""The TS region loss: weighted path losses integrated over a window around the TS.

    The loss is

    .. math::

       L_\mathrm{TSR} = \sum_j w_j \int_{t_i}^{t_f} \ell_j\big(x(t)\big)\,dt,
       \qquad t_i < t_\mathrm{TS} < t_f,

    where :math:`[t_i, t_f]` is a window in the path parameter ``t`` around the TS
    that each step's TS search found (Hegazy et al., 2026,
    `arXiv:2611.22272 <https://arxiv.org/abs/2611.22272>`__, Supplementary Note
    B.5, Eq. B48, with a single path loss; the paper does not define the
    window, so the four window definitions are popcornn's own). Set it with
    the ``optimizer_params`` key ``ts_region_loss``, a dict of this class's
    arguments other than ``integrator``; see :ref:`TS region loss <ts-region-loss>`.

    A second integrator (the region integrator) integrates the loss's
    gradient over the window with adaptive quadrature (numerical integration
    that places more evaluation points where the loss changes quickly).
    """

    # The window definitions: name -> (its one parameter, the values that
    # parameter may take, as the error message words them).
    _WINDOWS: ClassVar[dict[str, tuple[str, str]]] = {
        "fixed": ("half_width", "a number > 0"),
        "samples": ("n_samples", "an integer >= 1"),
        "energy": ("delta_energy", "a number > 0"),
        "barrier_fraction": ("fraction", "a number in (0, 1]"),
    }

    def __init__(
        self,
        names,
        window,
        integrator,
        scales=None,
        kwargs=None,
        schedulers=None,
        rtol=1e-2,
        atol=0.0,
    ):
        r"""Check the window and build the region integrator.

        Parameters
        ----------
        names : str or list of str
            The path losses, by their names in ``LOSSES``: built-in
            names (for example ``"E"`` or ``"F_mag"``) or names added with
            :func:`~popcornn.loss.register_loss`.
        window : dict
            The window, required: ``{"name": <definition>, <parameter>:
            <value>}`` with one of

            - ``{"name": "fixed", "half_width": h}``: :math:`[t_\mathrm{TS} - h,
              t_\mathrm{TS} + h]`, cut at the path's ends :math:`t = 0` and
              :math:`t = 1`; ``h > 0``.
            - ``{"name": "samples", "n_samples": k}``: from the k-th
              quadrature point of the step's path integral below
              :math:`t_\mathrm{TS}` to the k-th above it, or to the path's end on a
              side with fewer than k points; ``k`` an integer >= 1.
            - ``{"name": "energy", "delta_energy": dE}``: the connected
              stretch around :math:`t_\mathrm{TS}` where
              :math:`E \geq E_\mathrm{TS} - \Delta E` (``dE`` in eV for atomic
              systems, > 0). On each side the bound is where the energy,
              interpolated linearly from the TS through the step's
              quadrature points, first drops below :math:`E_\mathrm{TS} - \Delta E`,
              or the path's end if no point on that side does.
            - ``{"name": "barrier_fraction", "fraction": a}``: as ``energy``,
              with :math:`\Delta E = a\,(E_\mathrm{TS} - \max(E_R, E_P))`, a
              fraction of the smaller of the two barriers; :math:`0 < a \leq 1`.
        integrator : PathIntegrator
            The stage's integrator, the one ``PathOptimizer`` holds. The
            region integrator takes every setting from it (device, dtype and
            ``max_batch`` included) except: its path losses, which are this
            loss's own ``terms`` (the same objects, so that a scheduled
            weight reaches both ``is_used`` and the integral); no
            integration envelope, which belongs to the path integral; its
            tolerances ``rtol`` and ``atol``; and ``track_ts``, which is
            False. At each step it also adopts the batch size the stage's
            integral used (see ``add_gradient``).
        scales : float or list of float, optional
            The starting weight of each name; default all 1.
        kwargs : dict, optional
            Constructor arguments per name, for example
            ``{"pvre_huber": {"delta": 0.5}}``.
        schedulers : dict, optional
            A scheduler of the weight per name (see :ref:`Schedulers <schedulers>`);
            each starts from the name's scale.
        rtol, atol : float, default 1e-2 and 0.0
            The relative and absolute tolerances of the region integral.
            As in the path integral (see ``rtol`` of
            :class:`~popcornn.integrator.PathIntegrator`),
            each panel is accepted on its own once the norm of its error
            estimate is below the larger of ``atol`` and ``rtol`` times the
            norm of the current estimate of the whole integral, so the
            error of the whole integral can be several times that. The
            default ``rtol`` is tighter than the path integral's default of
            1.0; :ref:`TS region loss <ts-region-loss>` gives the errors measured
            with each.

        Raises
        ------
        ValueError
            If the names, scales, kwargs or schedulers are rejected, if
            ``window`` is not one of the forms above, or if a tolerance is
            not a finite number >= 0.
        """
        super().__init__(names, scales, kwargs, schedulers)
        forms = ", ".join(
            f"{{'name': {name!r}, {parameter!r}: {values}}}"
            for name, (parameter, values) in self._WINDOWS.items()
        )
        if (
            not isinstance(window, dict)
            or not isinstance(window.get("name"), str)
            or window["name"] not in self._WINDOWS
            or set(window) != {"name", self._WINDOWS[window["name"]][0]}
        ):
            raise ValueError(
                f"ts_region_loss.window must be one of {forms}; got {window!r}."
            )
        parameter, values = self._WINDOWS[window["name"]]
        value = window[parameter]
        if isinstance(value, bool):  # a bool is an int to Python
            valid = False
        elif parameter == "n_samples":
            valid = isinstance(value, int) and value >= 1
        else:
            valid = (
                isinstance(value, int | float)
                and math.isfinite(value)
                and value > 0
                and (parameter != "fraction" or value <= 1)
            )
        if not valid:
            raise ValueError(
                f"The {window['name']!r} TS region window needs {parameter} "
                f"to be {values}; got {value!r}."
            )
        self.window = window
        # The region integrator: the stage integrator's settings, with no
        # loss names, since its terms are this loss's own (set below).
        # Imported here: the integrator module imports this package.
        from popcornn.integrator import PathIntegrator  # noqa: PLC0415

        self.integrator = PathIntegrator(
            method=integrator.method,
            integrate_gradient=integrator.integrate_gradient,
            rtol=rtol,
            atol=atol,
            norm=integrator.norm,
            max_batch=integrator.max_batch,
            trade_speed_for_memory=integrator.trade_speed_for_memory,
            evaluation_buffer=integrator.evaluation_buffer,
            result_device=integrator.result_device,
            record_evaluations=integrator.record_evaluations,
            runtime_checks=integrator.runtime_checks,
            max_iter=integrator.max_iter,
            track_loss=integrator.track_loss,
            loss_rtol=integrator.loss_rtol,
            loss_atol=integrator.loss_atol,
            track_ts=False,
            device=integrator.device,
            dtype=integrator.dtype,
            initial_mesh=integrator.initial_mesh,
        )
        # This loss's terms themselves, not a second set built from the same
        # names, scales and kwargs: one set of loss objects, each
        # constructed once.
        self.integrator.terms = self.terms

    def add_gradient(self, path, integrator, samples):
        """Integrate the loss's gradient over the window into the parameters' ``.grad``.

        The region integrator adopts the run-time settings of ``integrator``,
        the stage's integrator, which has just integrated the path: with
        padaquad, the batch size that integral used, after any reduction for
        lack of memory (see ``settings_from`` of
        :meth:`PathIntegrator.integrate_path <popcornn.integrator.PathIntegrator.integrate_path>`).
        It adds its gradient to ``.grad`` out of place, and reports the norm
        of that gradient alone.

        Returns
        -------
        TSLossResult
            The loss (None unless ``track_loss`` is on), the norm of its
            gradient, and the window's bounds.

        Raises
        ------
        ValueError
            If the window's bounds are not increasing.
        """
        t_i, t_f = self._bounds(path, samples)
        if not bool(t_i < t_f):
            raise ValueError(
                f"The TS region window {self.window!r} gave the bounds "
                f"[{float(t_i)}, {float(t_f)}], which are not increasing."
            )
        region_integral = self.integrator.integrate_path(
            path, t_init=t_i, t_final=t_f, settings_from=integrator
        )
        return TSLossResult(
            value=None
            if region_integral.loss is None
            else region_integral.loss.reshape(()),
            grad_norm=region_integral.grad_norm,
            bounds=(t_i, t_f),
        )

    def _bounds(self, path, samples) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the bounds ``(t_i, t_f)`` of the window around ``path.ts_time``.

        Implements the definitions of ``window`` (see ``__init__``). It
        reads this step's TS fields (set by the step's one ``ts_search``)
        and samples, and never searches for a TS itself. Every definition
        gives ``t_init <= t_i < ts_time < t_f <= t_final``, with ``t_init``
        and ``t_final`` the path's ends, which ``ts_search`` uses too.

        Parameters
        ----------
        path : BasePath
            The path, with a TS (``path.ts_time`` is not None).
        samples : SamplesCache
            This step's samples, sorted by ``t``.

        Returns
        -------
        tuple of torch.Tensor
            ``t_i`` and ``t_f``, detached 0-d tensors.
        """
        window = self.window
        ts_time = path.ts_time.detach()
        ends = (path.t_init.reshape(()), path.t_final.reshape(()))
        if window["name"] == "fixed":
            h = window["half_width"]
            return (
                torch.maximum(ts_time - h, ends[0]),
                torch.minimum(ts_time + h, ends[1]),
            )

        # The sample times on each side of the TS, ordered outward from it.
        # Samples exactly at the TS time belong to neither side.
        below, above = samples.time < ts_time, samples.time > ts_time
        times = (samples.time[below].flip(0), samples.time[above])
        if window["name"] == "samples":
            k = window["n_samples"]
            return tuple(
                side[k - 1] if side.numel() >= k else end
                for side, end in zip(times, ends, strict=True)
            )

        # "energy" and "barrier_fraction": the connected stretch around the TS
        # where E >= E* = E_TS - dE, resolved at the samples. The samples'
        # energies have shape [N, 1] (ts_search allows one energy column).
        energy = samples.energies[:, 0]
        energies = (energy[below].flip(0), energy[above])
        ts_energy = path.ts_energy.to(energy)
        if window["name"] == "energy":
            delta = window["delta_energy"]
        else:
            # The smaller of the two barriers, from the energies ts_search
            # compared the TS with; positive since the TS is above both.
            gap = path.ts_energy - path.endpoint_energies.max()
            delta = window["fraction"] * gap.to(energy)
        threshold = ts_energy - delta
        bounds = []
        for side_times, side_energies, end in zip(times, energies, ends, strict=True):
            # Points ordered outward: the TS first, then this side's samples.
            t = torch.cat([ts_time.reshape(1), side_times])
            e = torch.cat([ts_energy, side_energies])
            low = (e < threshold).nonzero().flatten()
            if low.numel() == 0:
                bounds.append(end)
                continue
            # The first point below E* is j; point j - 1 (the TS when j = 1)
            # is at or above it. Interpolate t linearly to E* between them.
            j = int(low[0])
            fraction = (threshold - e[j - 1]) / (e[j] - e[j - 1])
            bounds.append((t[j - 1] + fraction * (t[j] - t[j - 1])).reshape(()))
        return bounds[0], bounds[1]
