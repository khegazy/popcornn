"""The transition state (TS) search on a path, and its result.

:class:`~popcornn.path.TSSearch` is the base class of
:class:`~popcornn.path.BasePath` that locates the TS and stores it as a
:class:`~popcornn.path.TSResult` in ``path.ts``.
:class:`~popcornn.path.SamplesCache` holds the energies and energy slopes
along the path that the search reads.
"""

from __future__ import annotations

import numbers
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class SamplesCache:
    """The energy and its derivative along the path at a set of points.

    ``PathIntegrator.integrate_path`` records them, with ``track_ts`` on,
    from the same evaluations of the path and potential that gave the
    gradient, so the TS search (``BasePath.ts_search``) that reads them
    costs no extra evaluation. They are the points of the quadrature panels
    the integral accepted, sorted by ``t``; points of panels it split are
    not kept. With the Gauss–Kronrod methods every point lies inside its
    panel, so ``t = 0`` and ``t = 1`` are not among them.
    ``BasePath.ts_search`` builds the same from any points ``t`` that it is
    given with its ``time`` argument.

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

    @staticmethod
    def energy_slope(forces: torch.Tensor, velocities: torch.Tensor) -> torch.Tensor:
        """Return ``dE/dt = -F · dx/dt``, the energy's derivative along the path.

        The integrator and ``BasePath.ts_search`` both compute the ``dEdt`` of
        a ``SamplesCache`` with this one formula.

        Parameters
        ----------
        forces : torch.Tensor
            The potential's forces, shape ``[N, D]``.
        velocities : torch.Tensor
            The path's velocities ``dx/dt``, shape ``[N, D]``.

        Returns
        -------
        torch.Tensor
            ``dE/dt`` at each point, shape ``[N]``.
        """
        return -torch.sum(forces * velocities, dim=-1)


@dataclass(eq=False)
class TSResult:
    """The transition state (TS) that ``BasePath.ts_search`` found on a path, or the fact that it found none.

    The path holds the latest one as ``path.ts``. Every tensor is detached.
    Without a TS (``found`` is False), every field except ``n_peaks`` is
    None, and ``n_peaks`` is None too when no search ran. Two results are
    equal only if they are the same object (``eq=False``), since comparing
    tensors field by field has no single truth value; compare the fields.

    Attributes
    ----------
    found : bool
        True when the path has a TS: a peak of the energy strictly between
        the endpoints that is higher than both.
    time : torch.Tensor or None
        The TS's path parameter ``t``, a 0-dimensional tensor on the path's
        device.
    positions : torch.Tensor or None
        The configuration at the TS, shape ``[D]``, on the CPU (Å for
        atomistic systems; wrapped into the cell for periodic systems).
    velocities : torch.Tensor or None
        The derivative of the configuration with respect to ``t`` at the
        TS, ``dx/dt``, shape ``[D]``, on the CPU.
    energy : torch.Tensor or None
        The energy at the TS, shape ``[1]``, on the CPU, in the potential's
        units (eV for most atomistic potentials).
    force : torch.Tensor or None
        The potential's force on every coordinate at the TS, fixed atoms
        included, shape ``[D]``, on the CPU (eV/Å for most atomistic
        potentials).
    force_mag : torch.Tensor or None
        For atomistic systems the largest force on any one free atom,
        :math:`\\max_i \\lVert F_i \\rVert` (often called fmax), with the
        atoms fixed by ``FixAtoms`` left out, as in ASE's fmax; for the
        analytic potentials, which have no atoms, the Euclidean norm of the
        whole force. A 0-dimensional tensor on the CPU.
    force_norm : torch.Tensor or None
        The Euclidean norm of ``force`` over the coordinates of the free
        atoms (not fmax; see :ref:`force norm and fmax <force-norm>`). A
        0-dimensional tensor on the CPU. It is stored because the norm
        excludes the fixed atoms and a ``TSResult`` does not know the
        fixed-atom mask, so a ``TSResult`` that you build by hand without it
        gives ``metrics()["ts_force_norm"] = None``.
    barrier : torch.Tensor or None
        :math:`E_\\text{TS} - E_\\text{reactant}`, positive, shape ``[1]``, on
        the CPU.
    endpoint_energies : torch.Tensor or None
        The energies at ``t = 0`` and ``t = 1`` that the TS was compared
        with, reactant first, shape ``[2, 1]``, on the CPU.
    n_peaks : int or None
        The number of peaks of the energy that the search found, whether or
        not one became the TS; None when no search ran.
    """

    found: bool = False
    time: torch.Tensor | None = None
    positions: torch.Tensor | None = None
    velocities: torch.Tensor | None = None
    energy: torch.Tensor | None = None
    force: torch.Tensor | None = None
    force_mag: torch.Tensor | None = None
    force_norm: torch.Tensor | None = None
    barrier: torch.Tensor | None = None
    endpoint_energies: torch.Tensor | None = None
    n_peaks: int | None = None

    def metrics(self) -> dict[str, float | int | None]:
        """Return the TS values that the progress table and the metrics file report.

        Returns
        -------
        dict
            ``barrier`` (in the potential's energy units, eV for most
            atomistic potentials), ``ts_force_norm`` (``force_norm``) and
            ``ts_time`` (``time``) as Python floats, and ``n_peaks`` as an
            int. Each is None when its field is None.
        """
        return {
            "barrier": None if self.barrier is None else self.barrier.item(),
            "ts_force_norm": None
            if self.force_norm is None
            else self.force_norm.item(),
            "ts_time": None if self.time is None else self.time.item(),
            "n_peaks": self.n_peaks,
        }


class TSSearch:
    """The base class of :class:`~popcornn.path.BasePath` that locates the transition state (TS) on the path.

    It uses what ``BasePath`` provides: the attached ``potential``, ``forward``,
    ``calculate_velocities``, the endpoints ``t_init`` and ``t_final``, the
    ``device`` and ``dtype``, and ``fix_positions``. The result of the latest
    search is ``self.ts``, a :class:`~popcornn.path.TSResult`.
    """

    def ts_search(
        self,
        samples: SamplesCache | None = None,
        *,
        time: torch.Tensor | None = None,
        max_batch: int | None = None,
    ) -> TSResult:
        r"""Locate the transition state (TS): the highest energy peak strictly between the endpoints, if it is higher than both.

        The search needs the energies and energy slopes :math:`dE/dt` at a
        set of points along the path. Give them as ``samples``, the ones the
        integrator already computed at its quadrature points (the points
        where numerical integration evaluates the path), so that the search
        needs only one extra evaluation of the path; or give ``time``, the
        values of ``t`` at which to evaluate the path and the attached
        potential, for a path that was not integrated, for example one
        loaded from a file, or for points of your own choosing. The search
        follows the TS search of Hegazy et al., 2026,
        `arXiv:2611.22272 <https://arxiv.org/abs/2611.22272>`__,
        Sec. 4.1.5 and Algorithm 5 (Supplementary Note G.5), with three
        differences:

        - Algorithm 5 brackets every sign change of :math:`dE/dt`, dips included;
          popcornn brackets only peaks (step 1 below).
        - Algorithm 5 skips the first and last samples, which in the paper
          lie at ``t = 0`` and ``t = 1``; popcornn skips only samples lying
          exactly at ``t = 0`` or ``t = 1`` (step 3).
        - Algorithm 5 keeps ``t = 0`` and ``t = 1`` as candidates; popcornn
          never reports an endpoint as the TS (step 4).

        The steps:

        1. A TS is a stationary point of the energy along the path
           (:math:`dE/dt = 0`). Find the peaks, where :math:`dE/dt` goes from positive to
           zero or negative between consecutive samples, and interpolate
           ``t`` linearly to :math:`dE/dt = 0` inside each bracket. A sample lying
           exactly on a peak gives that sample's ``t``. Dips (``-`` to
           ``+``) are minima and never a TS.
        2. The rate-limiting point is the highest one. On a path with several
           peaks the sampled energies can rank them wrongly, so the path is
           evaluated again at every peak and at ``t = 0`` and ``t = 1``, in
           calls of at most ``max_batch`` points, and the highest peak is
           kept.
        3. The sign of :math:`dE/dt` at the reactant and product is not trusted:
           they are minima, where :math:`dE/dt` is zero up to rounding. Samples at
           exactly ``t = 0`` or ``t = 1`` (the Clenshaw-Curtis and
           Runge-Kutta methods place samples there) are not scanned. The
           Gauss-Kronrod methods place no sample there, so the segments
           between their first two and last two samples are scanned.
        4. An endpoint is never a TS, and a TS must be strictly higher in
           energy than both the reactant (``t = 0``) and the product
           (``t = 1``). A path with no peak, or whose highest peak is not
           higher than both, has no TS.

        See :ref:`how the TS is found <how-the-ts-is-found>`.

        With ``time``, the path is first evaluated at those points, in
        calls of at most ``max_batch`` points, for the velocities
        :math:`dx/dt` and forces that give :math:`dE/dt`
        (:meth:`SamplesCache.energy_slope`), the points are sorted by ``t``,
        and the steps above run on them. The points should be dense enough
        to resolve every peak: a peak between two points whose slopes
        both are positive is missed.

        Parameters
        ----------
        samples : SamplesCache, optional
            The path parameter, energies and :math:`dE/dt` at each quadrature
            point, sorted by ``t``, from
            :meth:`PathIntegrator.integrate_path <popcornn.integrator.PathIntegrator.integrate_path>`
            with ``track_ts=True`` (``integrator.integral.samples``). Give
            exactly one of ``samples`` and ``time``.
        time : torch.Tensor, optional
            One-dimensional values of the path parameter ``t``, at least two,
            all finite and in ``[t_init, t_final]`` (``[0, 1]``), in any
            order; for example ``integrator.integral.samples.time``, or
            ``torch.linspace(0, 1, 101)``. Give exactly one of ``samples`` and
            ``time``.
        max_batch : int, optional
            The most points evaluated in one call of the path and potential.
            popcornn passes the batch size padaquad found to fit in memory for
            the integrator (``IntegrationState.max_batch``). If None, all
            points are evaluated in one call. Otherwise an integer >= 1.

        Returns
        -------
        TSResult
            The result, also stored as ``self.ts``, which replaces the
            previous one. ``found`` is False, and every other field but
            ``n_peaks`` is None, when the path has no TS. See
            :class:`~popcornn.path.TSResult` for the fields, their shapes and
            devices.

        Raises
        ------
        ValueError
            If ``torch.inference_mode()`` is enabled (it makes the
            derivatives that give :math:`dx/dt` zero, so the search would
            find no TS without saying why); if
            no potential is attached (``set_potential``); if ``max_batch``
            is neither None nor an integer >= 1; if neither or
            both of ``samples`` and ``time`` are given; if ``time`` is not
            one-dimensional with at least two values, is not finite, or lies
            outside ``[t_init, t_final]``; if the fields of ``samples`` have
            different lengths; or if ``samples.dEdt`` or the freshly evaluated
            energies are not finite, since a NaN would otherwise hide a peak
            and read as "no TS". The previous ``self.ts`` is kept when it
            raises.

        Notes
        -----
        The extra evaluation has ``2 + n_peaks`` points: usually 3, but 20 or
        more on a path with many wiggles. It is split into calls of at most
        ``max_batch`` points.
        """
        if torch.is_inference_mode_enabled():
            raise ValueError(
                "ts_search cannot run under torch.inference_mode(), where the "
                "autograd derivative that gives the velocities returns zeros: "
                "call it outside inference mode."
            )
        if max_batch is not None and (
            isinstance(max_batch, bool)
            or not isinstance(max_batch, numbers.Integral)
            or max_batch < 1
        ):
            raise ValueError(
                "ts_search: max_batch must be None or an integer >= 1; "
                f"got {max_batch!r}."
            )
        if self.potential is None:
            raise ValueError(
                "ts_search needs the potential that gives the energies: attach it "
                "with path.set_potential(potential) first."
            )
        if (samples is None) == (time is None):
            raise ValueError(
                "ts_search takes exactly one of samples (the integrator's "
                "integral.samples) and time (the path parameter values at which "
                f"to evaluate the path); got {'both' if time is not None else 'neither'}."
            )
        if time is not None:
            grid = torch.as_tensor(time, device=self.device, dtype=self.dtype).detach()
            if grid.ndim != 1 or len(grid) < 2:
                raise ValueError(
                    "ts_search: time must be a 1-D tensor of at least 2 values of "
                    f"the path parameter, for example torch.linspace(0, 1, 101); "
                    f"got shape {tuple(grid.shape)}."
                )
            if not torch.isfinite(grid).all():
                raise ValueError("ts_search: time has NaN or inf values.")
            if grid.min() < self.t_init.item() or grid.max() > self.t_final.item():
                raise ValueError(
                    f"ts_search: time must lie in [{self.t_init.item():g}, "
                    f"{self.t_final.item():g}]; got values from {grid.min().item():g} "
                    f"to {grid.max().item():g}."
                )
            # dE/dt at each point from the forces and velocities, in batches,
            # sorted by t as the integrator's samples are.
            sample_time = grid.sort().values
            slopes = []
            for batch in sample_time.split(max_batch or len(sample_time)):
                batch_out = self.forward(
                    batch, return_velocities=True, return_forces=True
                )
                slopes.append(
                    SamplesCache.energy_slope(
                        batch_out.forces, batch_out.velocities
                    ).detach()
                )
            dEdt = torch.cat(slopes)
        else:
            if not len(samples.time) == len(samples.energies) == len(samples.dEdt):
                raise ValueError(
                    "ts_search: samples.time, samples.energies and samples.dEdt "
                    f"must have the same length; got {len(samples.time)}, "
                    f"{len(samples.energies)} and {len(samples.dEdt)}."
                )
            sample_time, dEdt = samples.time, samples.dEdt
        if not torch.isfinite(dEdt).all():
            raise ValueError("ts_search: samples.dEdt has NaN or inf values.")

        # Only samples strictly between the endpoints (logic step 3). Every
        # candidate below lies between two of these samples, so it can reach
        # an endpoint only by rounding, and the strict energy test below then
        # rejects it.
        interior = (sample_time > self.t_init.item()) & (
            sample_time < self.t_final.item()
        )
        sample_time = sample_time[interior]
        dEdt = dEdt[interior]

        # Peaks: dE/dt goes from positive to non-positive on a segment
        # [i, i+1]. ``<= 0`` keeps a sample lying exactly on the peak
        # (dE/dt = 0), for which the interpolation gives t = t_j; ``> 0``
        # excludes dips and the both-zero 0/0 case.
        peak = (dEdt[:-1] > 0) & (dEdt[1:] <= 0)
        i = peak.nonzero(as_tuple=False).flatten()
        t_i = sample_time[i]
        t_j = sample_time[i + 1]
        d_i = dEdt[i]
        d_j = dEdt[i + 1]
        # t_TS_k = t_i_k - d_i_k * (t_j_k - t_i_k) / (d_j_k - d_i_k)
        candidate_times = t_i - d_i * (t_j - t_i) / (d_j - d_i)
        n_peaks = int(candidate_times.numel())

        if n_peaks > 0:
            # A fresh forward at t=0, t=1 and every peak, in calls of at most
            # max_batch points. Rows 0 and 1 are the reactant and product
            # energies, not candidates.
            times = torch.cat(
                [
                    self.t_init.reshape(1),
                    self.t_final.reshape(1),
                    candidate_times.to(device=self.device, dtype=self.dtype),
                ],
                dim=0,
            )
            batch_positions, batch_energies, batch_forces = [], [], []
            for batch in times.split(max_batch or len(times)):
                batch_out = self.forward(
                    batch,
                    return_velocities=False,
                    return_energies=True,
                    return_forces=True,
                )
                batch_positions.append(batch_out.positions.detach().cpu())
                batch_energies.append(batch_out.energies.detach().cpu())
                batch_forces.append(batch_out.forces.detach().cpu())
            positions = torch.cat(batch_positions)
            energies = torch.cat(batch_energies)
            forces = torch.cat(batch_forces)
            if not torch.isfinite(energies).all():
                raise ValueError(
                    "ts_search: the energy at t=0, t=1 or a peak is NaN or inf."
                )
            winner = 2 + int(torch.argmax(energies[2:]).item())

        # No TS when there is no peak, or when the highest peak is not
        # strictly higher than both the reactant and the product. The result
        # is built whole and stored last, so a failure above leaves the
        # previous self.ts as it was.
        if n_peaks == 0 or not energies[winner] > energies[:2].max():
            self.ts = TSResult(n_peaks=n_peaks)
            return self.ts

        ts_time = times[winner]
        force = forces[winner]
        self.ts = TSResult(
            found=True,
            time=ts_time,
            positions=positions[winner],
            # dx/dt at the TS alone: one point, no potential call.
            velocities=self.calculate_velocities(
                ts_time.reshape(1, 1), create_graph=False
            )
            .detach()
            .cpu()[0],
            energy=energies[winner],
            force=force,
            force_mag=self._ts_fmax(force),
            force_norm=self._free_force(force).norm(),
            barrier=energies[winner] - energies[0],
            endpoint_energies=energies[:2],
            n_peaks=n_peaks,
        )
        return self.ts

    def _free_force(self, force: torch.Tensor) -> torch.Tensor:
        """Return ``force`` (``[D]``) with the coordinates of fixed atoms set to zero.

        This is the force that ASE's ``get_forces()`` returns for a structure
        with ``FixAtoms``, and the one ASE, NEB and Sella compare with their
        targets. The path cannot move fixed atoms, so the force on them can
        stay large however well the path is converged.
        """
        if self.fix_positions is None:
            return force
        fixed = self.fix_positions.to(force.device).reshape(force.shape)
        return torch.where(fixed, torch.zeros_like(force), force)

    def _ts_fmax(self, force: torch.Tensor) -> torch.Tensor:
        """Return the largest per-atom force norm for atomistic systems, or the force's Euclidean norm otherwise.

        Fixed atoms are left out (their force is set to zero by
        ``_free_force``). An atomistic force of ``3 * n_atoms`` coordinates
        is reshaped to ``[n_atoms, 3]``, and the largest of the atoms' force
        norms is returned. When the potential has no ``n_atoms`` (the
        analytic surfaces, such as Müller-Brown), the norm of the whole
        force vector is returned.
        """
        f = self._free_force(force).reshape(-1)
        n_atoms = getattr(self.potential, "n_atoms", None)
        if n_atoms is None:
            return torch.linalg.norm(f)
        return torch.linalg.norm(f.reshape(n_atoms, 3), dim=-1).max()
