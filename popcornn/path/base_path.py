"""The base class of every path representation, and the container for a path evaluation.

A path is the continuous curve of configurations from the reactant to the
product that popcornn optimizes. :class:`~popcornn.path.BasePath`
evaluates it, attaches a potential to it and locates the transition state
on it; subclasses only say how a configuration is computed from the path
parameter. ``PATHS`` holds the path classes by name; ``register_path`` adds a
user's own, and registers the built-in ones too.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from popcornn.potential import CONSTRUCTOR_KEYWORDS, BasePotential, PotentialOutput
from popcornn.tools import Images, wrap_positions
from popcornn.tools.registry import _builtin_names, _register_by_decorator

if TYPE_CHECKING:
    from popcornn.integrator import SamplesCache

logger = logging.getLogger(__name__)


@dataclass
class PathOutput:
    """The configurations, and optionally energies and forces, of a path at a set of points.

    Fields that were not requested from
    :meth:`BasePath.forward <popcornn.path.BasePath.forward>` are None.
    The shapes below are for the usual input of ``N`` values of the path
    parameter; a three-dimensional input ``[B, C, 1]`` gives ``[B, C, ...]``
    instead of ``[N, ...]``.

    Attributes
    ----------
    time : torch.Tensor
        The path parameter ``t`` of each point, shape ``[N, 1]``. It runs
        from 0 at the reactant to 1 at the product; it is a label along the
        path, not physical time.
    positions : torch.Tensor
        The configuration at each point, shape ``[N, D]``, in Å for atomistic
        systems. For periodic systems the positions are wrapped into the cell.
    velocities : torch.Tensor or None
        The derivative of the configuration with respect to ``t``,
        shape ``[N, D]``, in Å per unit of ``t``.
    energies : torch.Tensor or None
        Energy at each point, shape ``[N, 1]``, in the potential's units
        (eV for most atomistic potentials; see :ref:`Units <units>`).
    energies_decomposed : torch.Tensor or None
        The energy split into the potential's ``K`` terms, shape ``[N, K]``.
    forces : torch.Tensor or None
        Force at each point, shape ``[N, D]``, in the potential's units
        (eV/Å for most atomistic potentials).
    forces_decomposed : torch.Tensor or None
        The force from each energy term, shape ``[N, K, D]``.
    """

    time: torch.Tensor
    positions: torch.Tensor
    velocities: torch.Tensor = None
    energies: torch.Tensor = None
    energies_decomposed: torch.Tensor = None
    forces: torch.Tensor = None
    forces_decomposed: torch.Tensor = None

    def __len__(self):
        """Return the number of points along the path, the first dimension of ``positions``."""
        return len(self.positions)


class BasePath(torch.nn.Module):
    """Base class for path representations: a differentiable curve from reactant to product.

    A path maps the path parameter ``t`` in ``[0, 1]`` (a label along the
    path, not physical time) to a configuration :math:`x(t)`, with :math:`x(0)` the
    reactant and :math:`x(1)` the product, the first and last of the images. A
    subclass implements ``get_positions``, which computes :math:`x(t)` from its
    trainable parameters, and must make it return the reactant and product
    at ``t = 0`` and ``t = 1``. This base class provides the rest:

    - ``forward`` evaluates the path at any ``t`` and, on request, the
      velocities :math:`dx/dt` (by autograd, PyTorch's automatic differentiation)
      and the energies and forces of the attached potential;
    - positions are wrapped into the cell for periodic systems;
    - ``ts_search`` locates the transition state (TS) on the path.

    Paths are built by :func:`~popcornn.path.get_path`. See
    :ref:`adding your own path representation <adding-your-own-path-representation>`
    to write one.

    Attributes
    ----------
    initial_position : torch.Tensor
        The reactant configuration, shape ``[D]``.
    final_position : torch.Tensor
        The product configuration, shape ``[D]``.
    """

    initial_position: torch.Tensor
    final_position: torch.Tensor

    def __init__(
        self,
        images: Images,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        """Store the endpoints and the system's metadata.

        Parameters
        ----------
        images : Images
            The processed input structures. The first image becomes the
            reactant (``initial_position``) and the last the product
            (``final_position``); intermediate images are not used here
            (:class:`~popcornn.Popcornn` fits the path through
            them afterwards). The cell and periodic boundary conditions, and
            the mask of fixed atoms, are also taken from the images.
        device : torch.device
            Device on which the path is evaluated.
        dtype : torch.dtype
            Floating-point precision of the path (``torch.float32`` or
            ``torch.float64``).
        """
        super().__init__()
        self.potential = None
        self.initial_position = images.positions[0]
        self.final_position = images.positions[-1]
        self._inp_reshaped = None
        if images.pbc is not None and images.pbc.any():

            def transform(positions, **kwargs):
                return wrap_positions(positions, images.cell, images.pbc, **kwargs)

            self.transform = transform
        else:
            self.transform = None
        self.fix_positions = images.fix_positions
        self.device = device
        self.dtype = dtype
        self.t_init = torch.tensor([[0]], dtype=self.dtype, device=self.device)
        self.t_final = torch.tensor([[1]], dtype=self.dtype, device=self.device)
        self.clear_ts()

    def clear_ts(self) -> None:
        """Set the seven TS fields to None, meaning that no TS is known for this path.

        The fields are ``ts_time``, ``ts_energy``, ``ts_force``,
        ``ts_force_mag``, ``barrier``, ``endpoint_energies`` and ``n_peaks``.
        ``ts_search`` sets them; this method is the one place that lists them
        all. It is called by ``__init__``, by ``ts_search`` before it stores a
        new result, and by :class:`~popcornn.Popcornn` at the
        start of a stage that does not track the TS.
        """
        self.ts_time = None
        self.ts_energy = None
        self.ts_force = None
        self.ts_force_mag = None
        self.barrier = None
        self.endpoint_energies = None
        self.n_peaks = None

    def ts_metrics(self) -> dict[str, float | int | None]:
        """Return the TS values that the progress table and the metrics file report.

        Returns
        -------
        dict
            ``barrier`` (in the potential's energy units, eV for most
            atomistic potentials), ``ts_force_norm`` (the Euclidean norm of
            ``ts_force`` over the coordinates of the free atoms, since
            atoms fixed by ``FixAtoms`` are left out as ASE's
            ``get_forces()`` leaves them out; not fmax; see
            :ref:`force norm and fmax <force-norm>`) and
            ``ts_time`` as Python floats, and ``n_peaks`` as an int. Each is
            None when its field is None.
        """
        return {
            "barrier": None if self.barrier is None else self.barrier.item(),
            "ts_force_norm": (
                None
                if self.ts_force is None
                else self._free_force(self.ts_force).norm().item()
            ),
            "ts_time": None if self.ts_time is None else self.ts_time.item(),
            "n_peaks": self.n_peaks,
        }

    def set_potential(
        self,
        potential: BasePotential,
    ) -> None:
        """Attach the potential that gives energies and forces along the path.

        Each optimization stage builds its own potential and attaches it with
        this method, replacing the previous one.

        Parameters
        ----------
        potential : BasePotential
            The potential, for example from
            :func:`~popcornn.potential.get_potential`.
        """
        # TODO: assigning potential as a submodule causes its parameters
        # to leak into path.state_dict() — e.g., a NewtonNet potential
        # adds ~40 keys (potential.model.embedding_layer..., interaction_layers...,
        # scalers..., etc.) that bloat MLP checkpoints and force callers to
        # use load_state_dict(..., strict=False). The path's "saveable"
        # parameters are just the MLP weights, not the (typically frozen,
        # externally-loaded) potential network. Exclude potential parameters
        # from state_dict — either register as non-module attribute
        # (object.__setattr__ or store via a wrapper) or override
        # _save_to_state_dict / state_dict to skip the 'potential.' prefix.
        self.potential = potential

    def get_positions(
        self,
        time: torch.Tensor,
    ) -> torch.Tensor:
        """Compute the configuration at each value of the path parameter; every subclass overrides this.

        Parameters
        ----------
        time : torch.Tensor
            Values of the path parameter ``t`` in ``[0, 1]``, shape
            ``[N, 1]``.

        Returns
        -------
        torch.Tensor
            Configurations of shape ``[N, D]``, equal to the reactant at
            ``t = 0`` and the product at ``t = 1``.

        Raises
        ------
        NotImplementedError
            Always, in the base class.
        """
        raise NotImplementedError

    def _check_endpoints(self) -> None:
        """Raise ``ValueError`` unless ``get_positions`` returns the reactant at ``t = 0`` and the product at ``t = 1``.

        The positions are evaluated once, with the path's parameters as built
        and without autograd, and compared with ``initial_position`` and
        ``final_position`` (in the dtype and on the device of the
        endpoints). The tolerance is ten times the machine epsilon of the
        path's dtype, relative to each coordinate and absolute at that fraction
        of the largest endpoint coordinate (at least 1), which allows for the
        rounding of ``x0 + t * (x1 - x0)`` in the straight-line path, up to
        half a unit in the last place of ``x0``. A path that starts or ends
        elsewhere would report the barrier between other endpoints than the
        ones given.
        """
        with torch.no_grad():
            actual = self.get_positions(torch.cat([self.t_init, self.t_final]))
        expected = torch.stack([self.initial_position, self.final_position])
        tolerance = 10 * torch.finfo(self.dtype).eps
        if actual.shape != expected.shape or not torch.allclose(
            actual.to(expected),
            expected,
            rtol=tolerance,
            atol=tolerance * expected.abs().max().clamp(min=1),
        ):
            raise ValueError(
                f"Path {type(self).__name__}: get_positions must return the reactant "
                "at t = 0 and the product at t = 1 (checked with the path's "
                "parameters as built), but it returned different positions "
                f"(tolerance {tolerance:.1e}).\n"
                f"Expected, at t = 0 and t = 1:\n{expected}\nActual:\n{actual}"
            )

    def calculate_velocities(self, t, create_graph=True):
        """Compute the path's velocity :math:`dx/dt` at each point by autograd.

        The velocity is the derivative of the configuration from
        ``get_positions`` with respect to the path parameter, before any
        wrapping into the periodic cell.

        Parameters
        ----------
        t : torch.Tensor
            Values of the path parameter, shape ``[N, 1]``.
        create_graph : bool, default True
            Keep the graph of the derivative, so that a loss built from the
            velocities can be differentiated with respect to the path's
            parameters.

        Returns
        -------
        torch.Tensor
            Velocities of shape ``[N, D]``, in Å per unit of ``t`` for
            atomistic systems.
        """
        # Point n's configuration depends only on t_n, so the Jacobian of the
        # sum over points, d(sum_n x_n)/dt_m, equals dx_m/dt_m: one vectorized
        # Jacobian call gives every point's velocity. Its [D, N, 1] result is
        # reordered to [N, D].
        return torch.autograd.functional.jacobian(
            lambda t: torch.sum(self.get_positions(t), axis=0),
            t,
            create_graph=create_graph,
            vectorize=True,
        ).transpose(0, 1)[:, :, 0]

    def _check_output(
        self,
        potential_output,
        positions: torch.Tensor,
        return_energies: bool,
        return_energies_decomposed: bool,
        return_forces: bool,
        return_forces_decomposed: bool,
    ):
        """Raise ``ValueError`` if the attached potential did not return a requested field, returned the energies or forces in the wrong shape, or returned a requested field that is not differentiable.

        Not every potential fills every field of ``PotentialOutput`` (most
        have no decomposed energies or forces), so the missing field is
        reported here, where the request was made, rather than as a failure
        later in the loss. For the same reason, energies that are not of shape
        ``[N, 1]`` (for example ``[N]``) and forces that are not of the shape
        of ``positions`` are reported here, not as a failure in the TS search.
        With autograd enabled, a requested field that does not require
        gradients (the potential detached it, or computed forces with
        ``create_graph=False``) is reported here too, since the loss cannot be
        differentiated through it: it would move the path along a wrong
        gradient without any message.
        """
        name = type(self.potential).__name__
        if return_energies and potential_output.energies is None:
            raise ValueError(f"Potential {name} cannot calculate energies")
        if return_energies_decomposed and potential_output.energies_decomposed is None:
            raise ValueError(f"Potential {name} cannot calculate energies_decomposed")
        if return_forces and potential_output.forces is None:
            raise ValueError(f"Potential {name} cannot calculate forces")
        if return_forces_decomposed and potential_output.forces_decomposed is None:
            raise ValueError(f"Potential {name} cannot calculate forces_decomposed")
        if return_energies and potential_output.energies.shape != (len(positions), 1):
            raise ValueError(
                f"Potential {name} returned energies of shape "
                f"{tuple(potential_output.energies.shape)}; they must have shape "
                f"[N, 1] = {(len(positions), 1)}, one energy per configuration "
                "(for example energies.unsqueeze(-1))."
            )
        if return_forces and potential_output.forces.shape != positions.shape:
            raise ValueError(
                f"Potential {name} returned forces of shape "
                f"{tuple(potential_output.forces.shape)}; they must have shape "
                f"[N, D] = {tuple(positions.shape)}, the shape of the positions."
            )
        if torch.is_grad_enabled() and positions.requires_grad:
            for field, requested in (
                ("energies", return_energies),
                ("energies_decomposed", return_energies_decomposed),
                ("forces", return_forces),
                ("forces_decomposed", return_forces_decomposed),
            ):
                if requested and not getattr(potential_output, field).requires_grad:
                    # Forces of an energy that is linear in the positions are
                    # constant, so they carry no graph and are right as they are.
                    energies = potential_output.energies
                    if (
                        field == "forces"
                        and energies is not None
                        and energies.requires_grad
                    ):
                        try:
                            gradient = torch.autograd.grad(
                                energies.sum(), positions, create_graph=True
                            )[0]
                        except RuntimeError:
                            # The potential freed the graph (create_graph=False).
                            gradient = positions
                        if not gradient.requires_grad:
                            continue
                    raise ValueError(
                        f"Potential {name} returned {field} that do not require "
                        "gradients, so the loss cannot be differentiated through "
                        f"them. The {field} must be differentiable functions of "
                        "the positions: no .detach(), .item() or numpy, and "
                        "calculate_conservative_forces with create_graph=True (the "
                        "default)."
                    )

    def forward(
        self,
        time: torch.Tensor = None,
        return_velocities: bool = False,
        return_energies: bool = False,
        return_energies_decomposed: bool = False,
        return_forces: bool = False,
        return_forces_decomposed: bool = False,
    ) -> PathOutput:
        """Evaluate the path, and optionally the potential on it, at given values of the path parameter.

        Parameters
        ----------
        time : torch.Tensor or None, default None
            Values of the path parameter ``t`` in ``[0, 1]``, of shape
            ``[N]``, ``[N, 1]`` or ``[B, C, 1]``. A one-dimensional input is
            treated as ``[N, 1]``; a three-dimensional input is evaluated as
            ``B * C`` points and the outputs are given the leading shape
            ``[B, C]``. If None, 101 evenly spaced points from 0 to 1 are
            used.
        return_velocities : bool, default False
            Compute the velocities :math:`dx/dt`.
        return_energies : bool, default False
            Evaluate the attached potential and return its energies.
        return_energies_decomposed : bool, default False
            Return the potential's decomposed energies.
        return_forces : bool, default False
            Return the potential's forces.
        return_forces_decomposed : bool, default False
            Return the potential's decomposed forces.

        Returns
        -------
        PathOutput
            ``time`` and ``positions`` always, and each requested field. The
            potential is evaluated only when an energy or force field is
            requested. ``time`` need not require gradients: positions that
            do not (those of the ``linear`` path) are given to the potential
            as a tensor that does, so forces computed by autograd work on
            every path.

        Raises
        ------
        AssertionError
            If an energy or force is requested before ``set_potential`` was
            called.
        ValueError
            If ``time`` has more than three dimensions, the potential does
            not provide a requested field (for example decomposed forces), or,
            with autograd enabled, a requested field does not require
            gradients (a potential that detached its output).
        """
        time = self._reshape_in(time)

        positions = self.get_positions(time)
        if self.transform is not None:
            positions = self.transform(positions)
        if (
            return_energies
            or return_energies_decomposed
            or return_forces
            or return_forces_decomposed
        ):
            assert self.potential is not None, (
                "Potential must be set by 'set_potential' before calling 'forward'"
            )
            # Positions that depend on nothing requiring gradients (the linear
            # path, at a t that does not require them) reach the potential as
            # a leaf that does, so that forces computed by autograd work.
            # Positions that already require gradients, as those of every
            # trainable path do, are passed unchanged.
            potential_positions = (
                positions
                if positions.requires_grad
                else positions.detach().requires_grad_(True)
            )
            potential_output = self.potential(potential_positions)
            self._check_output(
                potential_output,
                potential_positions,
                return_energies=return_energies,
                return_energies_decomposed=return_energies_decomposed,
                return_forces=return_forces,
                return_forces_decomposed=return_forces_decomposed,
            )
        else:
            potential_output = PotentialOutput()

        velocities = self.calculate_velocities(time) if return_velocities else None

        return PathOutput(
            time=self._reshape_out(time),
            positions=self._reshape_out(positions),
            velocities=self._reshape_out(velocities),
            energies=self._reshape_out(potential_output.energies),
            energies_decomposed=self._reshape_out(potential_output.energies_decomposed),
            forces=self._reshape_out(potential_output.forces),
            forces_decomposed=self._reshape_out(potential_output.forces_decomposed),
        )

    def _reshape_in(self, time):
        """Bring the input path parameter to the two-dimensional shape ``[N, T]`` that ``get_positions`` takes.

        None becomes 101 evenly spaced points from ``t_init`` to ``t_final``,
        ``[N]`` becomes ``[N, 1]`` and ``[B, C, T]`` is flattened to
        ``[B * C, T]``; ``T`` is 1 in practice. The three-dimensional input
        shape is stored so that ``_reshape_out`` can restore it on the
        outputs. Raises ``ValueError`` for any other number of dimensions.
        """
        if time is None:
            time = torch.linspace(
                self.t_init.item(),
                self.t_final.item(),
                101,
                device=self.device,
                dtype=self.dtype,
            )

        if len(time.shape) == 3:
            self._inp_reshaped = True
            self._inp_shape = time.shape
            time = time.flatten(0, 1)  # [B, C, T] -> [B*C, T]
        elif len(time.shape) == 2:
            self._inp_reshaped = False
        elif len(time.shape) == 1:
            self._inp_reshaped = False
            time = torch.unsqueeze(time, -1)
        else:
            raise ValueError(
                f"Input path time must be of dimensions [B, C, T], [B, T], or [B] where T is the time dimsion and is generally 1: instead got {time.shape}"
            )

        return time

    def _reshape_out(self, result):
        """Give an output the leading ``[B, C]`` shape of a three-dimensional input; other outputs pass through unchanged."""
        if self._inp_reshaped is None:
            raise RuntimeError("Must call _reshape_in() before _reshape_out()")
        if self._inp_reshaped and result is not None:
            B, C, _ = self._inp_shape
            return result.unflatten(0, (B, C))  # [B*C, D] -> [B, C, D]
        return result

    def ts_search(
        self,
        samples: SamplesCache,
        max_batch: int | None = None,
    ) -> None:
        r"""Locate the transition state (TS): the highest energy peak strictly between the endpoints, if it is higher than both.

        The search uses the energies and energy slopes :math:`dE/dt` that the
        integrator already computed at its quadrature points (the points
        where numerical integration evaluates the path), so it needs only one
        extra evaluation of the path. It follows the TS search of Hegazy et
        al., 2026, `arXiv:2611.22272 <https://arxiv.org/abs/2611.22272>`__,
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

        Parameters
        ----------
        samples : SamplesCache
            The path parameter, energies and :math:`dE/dt` at each quadrature
            point, sorted by ``t``, from
            :meth:`PathIntegrator.integrate_path <popcornn.integrator.PathIntegrator.integrate_path>`
            with ``track_ts=True``.
        max_batch : int, optional
            The most points evaluated in one call of the path and potential.
            popcornn passes the batch size padaquad found to fit in memory for
            the integrator (``IntegrationState.max_batch``). If None, all
            points are evaluated in one call.

        Raises
        ------
        ValueError
            If ``samples.dEdt`` or the freshly evaluated energies are not
            finite, since a NaN would otherwise hide a peak and read as "no
            TS".

        Notes
        -----
        Sets ``self.n_peaks``, the number of peaks found, on every call. With
        a TS, it also sets:

        - ``self.ts_time``: the TS's path parameter, a 0-dimensional tensor
          on the path's device;
        - ``self.ts_energy`` and ``self.ts_force`` (``[D]``), in the
          potential's units (eV and eV/Å for most atomistic potentials);
          ``ts_force`` is the potential's force on every coordinate, fixed
          atoms included;
        - ``self.ts_force_mag``: for atomistic systems the largest force on
          any one free atom, :math:`\max_i \lVert F_i \rVert` (often called
          fmax), with the atoms fixed by ``FixAtoms`` left out, as in ASE's
          fmax; for the analytic potentials, which have no atoms, the
          Euclidean norm of the whole force;
        - ``self.barrier``: :math:`E_\text{TS} - E_\text{reactant}`, positive;
        - ``self.endpoint_energies``: the energies at ``t = 0`` and
          ``t = 1`` that the TS was compared with, shape ``[2, 1]``,
          reactant first.

        All of these except ``ts_time`` are on the CPU. Without a TS, they are
        None.

        The extra evaluation has ``2 + n_peaks`` points: usually 3, but 20 or
        more on a path with many wiggles. It is split into calls of at most
        ``max_batch`` points.
        """
        time = samples.time
        dEdt = samples.dEdt
        if not torch.isfinite(dEdt).all():
            raise ValueError("ts_search: samples.dEdt has NaN or inf values.")

        # Only samples strictly between the endpoints (logic step 3). Every
        # candidate below lies between two of these samples, so it can reach
        # an endpoint only by rounding, and the strict energy test below then
        # rejects it.
        interior = (time > self.t_init.item()) & (time < self.t_final.item())
        time = time[interior]
        dEdt = dEdt[interior]

        # Peaks: dE/dt goes from positive to non-positive on a segment
        # [i, i+1]. ``<= 0`` keeps a sample lying exactly on the peak
        # (dE/dt = 0), for which the interpolation gives t = t_j; ``> 0``
        # excludes dips and the both-zero 0/0 case.
        peak = (dEdt[:-1] > 0) & (dEdt[1:] <= 0)
        i = peak.nonzero(as_tuple=False).flatten()
        t_i = time[i]
        t_j = time[i + 1]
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
            energies, forces = [], []
            for batch in times.split(max_batch or len(times)):
                batch_out = self.forward(
                    batch,
                    return_velocities=False,
                    return_energies=True,
                    return_forces=True,
                )
                energies.append(batch_out.energies.detach().cpu())
                forces.append(batch_out.forces.detach().cpu())
            energies = torch.cat(energies)
            forces = torch.cat(forces)
            if not torch.isfinite(energies).all():
                raise ValueError(
                    "ts_search: the energy at t=0, t=1 or a peak is NaN or inf."
                )
            winner = 2 + int(torch.argmax(energies[2:]).item())

        # Drop the previous TS; the number of peaks is set on every call.
        self.clear_ts()
        self.n_peaks = n_peaks

        # No TS when there is no peak, or when the highest peak is not
        # strictly higher than both the reactant and the product.
        if n_peaks == 0 or not energies[winner] > energies[:2].max():
            return

        self.ts_time = times[winner]
        self.ts_energy = energies[winner]
        self.ts_force = forces[winner]
        self.ts_force_mag = self._ts_fmax(self.ts_force)
        self.barrier = self.ts_energy - energies[0]
        self.endpoint_energies = energies[:2]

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
        n_atoms = (
            getattr(self.potential, "n_atoms", None)
            if self.potential is not None
            else None
        )
        if n_atoms is None:
            return torch.linalg.norm(f)
        return torch.linalg.norm(f.reshape(n_atoms, 3), dim=-1).max()


PATHS: dict[str, type[BasePath]] = {}
"""Every path class by its lower-case name in a config: the built-in ones, each added when its module is imported, and those added with ``register_path``."""
BUILTIN_PATHS = _builtin_names(__package__, {"base_path"})
"""The built-in paths, each name with the module that defines it, which ``register_path`` cannot replace.

A built-in path is named by its module in ``popcornn/path/``: ``mlp.py`` is ``"mlp"``."""


def register_path(name: str):
    r"""Make a path class usable by name, as a decorator.

    After registration, ``name`` works as ``path_params: {name: ...}`` and in
    :func:`~popcornn.path.get_path`. Import the
    file that defines the class before building the run that uses the name,
    since names are looked up then (with ``Popcornn``, when it is created).
    Registering a user name again replaces the earlier class and logs a
    warning, so that rerunning a notebook cell works. See :ref:`adding your
    own path <adding-your-own-path-representation>`.

    Parameters
    ----------
    name : str
        The path's name. It cannot be a built-in name (``BUILTIN_PATHS``),
        unless the class is that built-in's own, defined in the module of that
        name in ``popcornn/path/``; this is how the built-in paths register
        themselves.

    Returns
    -------
    callable
        A decorator that registers the class it is given under ``name`` and
        returns it unchanged.

    Raises
    ------
    TypeError
        If ``name`` is not a str (also when the decorator is written without
        the name, ``@register_path``), the decorated class is not a
        subclass of ``BasePath``, it does not define ``get_positions``, or its
        constructor does not accept the keywords ``images``, ``device`` and
        ``dtype`` (for example, give it a ``**kwargs`` parameter and pass it
        to ``super().__init__``).
    ValueError
        If ``name`` is a built-in path's name and the class is not that
        built-in's own.

    Examples
    --------
    The straight line plus a parabolic bend whose size is fixed, registered
    and built by name:

    >>> import torch
    >>> from popcornn.path import BasePath, get_path, register_path
    >>> from popcornn.tools import process_images
    >>> @register_path("bent_line")
    ... class BentLine(BasePath):
    ...     def get_positions(self, time):
    ...         line = self.initial_position + time * (
    ...             self.final_position - self.initial_position
    ...         )
    ...         return line + 4 * time * (1 - time)
    >>> cpu, dtype = torch.device("cpu"), torch.float64
    >>> images = process_images([[0.0, 0.0], [1.0, 0.0]], device=cpu, dtype=dtype)
    >>> path = get_path("bent_line", images=images, device=cpu, dtype=dtype)
    >>> path.get_positions(torch.tensor([[0.0], [0.5], [1.0]], dtype=dtype)).tolist()
    [[0.0, 0.0], [1.5, 1.0], [1.0, 0.0]]
    """
    return _register_by_decorator(
        name,
        kind="path",
        registry=PATHS,
        builtins=BUILTIN_PATHS,
        base=BasePath,
        logger=logger,
        overrides=("get_positions",),
        keywords=CONSTRUCTOR_KEYWORDS,
    )
