from __future__ import annotations

from dataclasses import dataclass

import torch

from popcornn.potentials.base_potential import BasePotential, PotentialOutput
from popcornn.tools import Images, SamplesCache, wrap_positions


@dataclass
class PathOutput:
    """
    Data class representing the output of a path computation.

    Attributes:
    -----------
    time : torch.Tensor
        The time at which the path was evaluated.
    positions : torch.Tensor
        The coordinates along the path.
    velocities : torch.Tensor, optional
        The velocities along the path (default is None).
    energies : torch.Tensor
        The potential energy along the path.
    forces : torch.Tensor, optional
        The force along the path (default is None).
    """

    time: torch.Tensor
    positions: torch.Tensor
    velocities: torch.Tensor = None
    energies: torch.Tensor = None
    energies_decomposed: torch.Tensor = None
    forces: torch.Tensor = None
    forces_decomposed: torch.Tensor = None

    def __len__(self):
        """
        Return the number of images.
        """
        return len(self.positions)


class BasePath(torch.nn.Module):
    """
    Base class for differentiable path representations.

    A path is a smooth mapping ``t -> x(t)`` from ``t in [0, 1]`` to a
    configuration, with ``x(0)`` pinned at the reactant and ``x(1)`` at
    the product. Subclasses implement ``get_positions``; this base
    class wires up

    - velocity computation via autograd (``calculate_velocities``),
    - periodic-cell wrapping (when ``images.pbc`` is set),
    - fixed-atom masking,
    - the ``forward`` interface that popcornn's optimizer drives,
    - the input/output reshaping that lets the integrator pass either
      ``[B, T]`` or ``[B, C, T]`` time tensors.

    Subclasses must populate trainable ``torch.nn.Parameter``\\s.
    """

    initial_position: torch.Tensor
    final_position: torch.Tensor

    def __init__(
        self,
        images: Images,
        device: torch.device,
        dtype: torch.dtype,
        find_ts: bool = True,
    ) -> None:
        """
        Initialize the path.

        Parameters
        ----------
        images : Images
            Processed images. The first frame's positions become
            ``self.initial_position``, the last frame's become
            ``self.final_position``. Periodic-cell info, fixed-atom
            masks, and tags are pulled from here.
        device : torch.device
        dtype : torch.dtype
        find_ts : bool, default=True
            Whether the optimization loop should run ``ts_search`` each
            iteration and populate ``ts_time`` / ``ts_energy`` /
            ``ts_force`` / ``ts_force_mag``. Set False to skip the
            sign-change + fresh-eval step entirely.
        """
        super().__init__()
        self.neval = 0
        self.find_ts = find_ts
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
        """Set the seven TS fields to ``None``: no TS is known for this path.

        The fields are ``ts_time``, ``ts_energy``, ``ts_force``,
        ``ts_force_mag``, ``barrier``, ``endpoint_energies`` and ``n_peaks``.
        ``ts_search`` sets them; this method is the one place that lists them
        all, used by ``__init__``, by ``ts_search`` when it finds no TS, and by
        ``Popcornn`` at the start of a stage with ``track_ts`` off.
        """
        self.ts_time = None
        self.ts_energy = None
        self.ts_force = None
        self.ts_force_mag = None
        self.barrier = None
        self.endpoint_energies = None
        self.n_peaks = None

    def ts_metrics(self) -> dict[str, float | int | None]:
        """The TS fields that the progress table and the metrics file report.

        Returns
        -------
        dict
            ``barrier``, ``ts_force_norm`` (``‖ts_force‖₂``, the vector norm
            over all coordinates) and ``ts_time`` as Python floats, and
            ``n_peaks`` as an int; each None when its field is None.
        """
        return {
            "barrier": None if self.barrier is None else self.barrier.item(),
            "ts_force_norm": (
                None if self.ts_force is None else self.ts_force.norm().item()
            ),
            "ts_time": None if self.ts_time is None else self.ts_time.item(),
            "n_peaks": self.n_peaks,
        }

    def set_potential(
        self,
        potential: BasePotential,
    ) -> None:
        """
        Attach a potential to evaluate energies/forces along the path.

        Each optimization stage constructs its own potential and calls
        this; the path holds onto the most recently set one.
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
        """
        Evaluate the geometric path at ``time``. Subclasses must override.

        Parameters
        ----------
        time : torch.Tensor
            Times in [0, 1]; shape ``[N, 1]``.

        Returns
        -------
        torch.Tensor
            Positions of shape ``[N, D]``.
        """
        raise NotImplementedError

    def calculate_velocities(self, t, create_graph=True):
        """
        Compute path velocities via autograd.

        Differentiates ``get_positions`` with respect to ``t``. The
        ``torch.sum`` over the leading axis is a vectorization trick:
        summing collapses the per-time outputs so a single jacobian
        call returns ``dx_i/dt_i`` for every i in one pass.
        """
        return torch.autograd.functional.jacobian(
            lambda t: torch.sum(self.get_positions(t), axis=0),
            t,
            create_graph=create_graph,
            vectorize=True,
        ).transpose(0, 1)[:, :, 0]

    def _check_output(
        self,
        potential_output,
        return_energies: bool,
        return_energies_decomposed: bool,
        return_forces: bool,
        return_forces_decomposed: bool,
    ):
        """
        Raise if the attached potential can't produce a requested field.

        Toy potentials skip force-decomposition; some MLIP wrappers
        skip energy-decomposition. Catch the missing field at the
        first call site rather than later in the loss layer.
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

    def forward(
        self,
        time: torch.Tensor = None,
        return_velocities: bool = False,
        return_energies: bool = False,
        return_energies_decomposed: bool = False,
        return_forces: bool = False,
        return_forces_decomposed: bool = False,
    ) -> PathOutput:
        """
        Evaluate the path (and optionally the potential) at given times.

        Parameters
        ----------
        time : torch.Tensor, optional
            Times in [0, 1]. Accepts shape ``[B]``, ``[B, T]`` or
            ``[B, C, T]``; the input shape is restored on the output.
            ``None`` defaults to 101 points linearly spaced over
            ``[t_init, t_final]``.
        return_velocities : bool, default=False
        return_energies : bool, default=False
        return_energies_decomposed : bool, default=False
        return_forces : bool, default=False
        return_forces_decomposed : bool, default=False
            Each toggles whether to populate the corresponding field
            on the returned ``PathOutput``. Disabled-by-default to
            avoid paying for autograd / potential evaluations the
            caller doesn't need.

        Returns
        -------
        PathOutput
            With ``time`` and ``positions`` always populated; other
            fields populated when the matching flag is set.
        """
        time = self._reshape_in(time)

        self.neval += time.numel()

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
            potential_output = self.potential(positions)
            self._check_output(
                potential_output,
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
        """
        Flatten an arbitrary-shape time tensor to ``[N, T]`` for batched
        evaluation. ``_reshape_out`` undoes the flatten on the way out.

        The integrator passes ``[B, C, T]`` (batch x quadrature-channel
        x time) but downstream layers want a flat batch dim, so cache
        the input shape, rearrange, and remember to invert.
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
        """Restore the original shape stashed by ``_reshape_in``."""
        if self._inp_reshaped is None:
            raise RuntimeError("Must call _reshape_in() before _reshape_out()")
        if self._inp_reshaped and result is not None:
            B, C, _ = self._inp_shape
            return result.unflatten(0, (B, C))  # [B*C, D] -> [B, C, D]
        return result

    def ts_search(
        self,
        samples: SamplesCache,
    ) -> None:
        """
        Locate the transition state (TS): the highest peak of the energy
        strictly between the endpoints, if it is higher than both.

        This follows the TS search of Hegazy et al., "Neural Network Path
        Optimization for Finding Transition States on a Machine Learned
        Potential", arXiv:2611.22272 (2026), Sec. 4.1.5 (p. 15) and
        Algorithm 5 (Supplementary Note G.5, p. 48),
        https://arxiv.org/abs/2611.22272, with three changes that are this
        code's. Algorithm 5 brackets every sign change of ``dE/dt``, dips
        included, where step 1 brackets only peaks. It skips the first and
        last samples, which in the paper lie at ``t=0`` and ``t=1``, where
        step 3 skips only samples lying exactly there. And it keeps ``t=0``
        and ``t=1`` as candidates, which step 4 forbids. The logic, from
        chemical intuition:

        1. A TS is a stationary point of the energy along the path
           (``dE/dt = 0``). Find the peaks, where ``dE/dt`` goes from
           positive to non-positive between consecutive cached samples, and
           interpolate ``t`` linearly to ``dE/dt = 0`` inside each bracket.
           A sample lying exactly on a peak gives that sample's time. Dips
           (``-`` to ``+``) are minima and never a TS.
        2. The rate-limiting point is the highest one. On wiggly paths there
           can be several peaks, and the cached energies can rank them
           wrongly, so the path is re-evaluated at every peak (one batched
           ``forward``, which also evaluates ``t=0`` and ``t=1``) and the
           highest peak is kept.
        3. The sign of ``dE/dt`` at the reactant and product is not trusted:
           they are minima, where ``dE/dt`` is zero up to rounding. Samples
           at exactly ``t_init`` or ``t_final`` (Clenshaw-Curtis and
           Runge-Kutta place them there) are not scanned. The Gauss-Kronrod
           methods place no sample there, so the segments between their
           first two and last two samples are scanned.
        4. An endpoint is never a TS, and a TS must be strictly higher in
           energy than both the reactant (``t=0``) and the product
           (``t=1``). A path with no peak, or whose highest peak is not
           higher than both, has no TS.

        Parameters
        ----------
        samples : SamplesCache
            Per-quadrature-point ``(time, energies, dE/dt)``, sorted by time,
            from ``PathIntegrator.integrate_path`` with ``track_ts=True``.

        Notes
        -----
        Sets ``self.n_peaks`` (the number of peaks found) on every call.
        With a TS, sets ``self.ts_time`` (0-d tensor on the path's device),
        ``self.ts_energy``, ``self.ts_force``, ``self.ts_force_mag``
        (per-atom fmax ``max_i ‖F_i‖_2`` for atomistic systems; vector L2
        norm for toy potentials with no ``n_atoms`` set) and
        ``self.barrier`` (``E_TS - E_reactant``, positive) and
        ``self.endpoint_energies`` (the energies at ``t_init`` and ``t_final``
        that the TS was compared with, shape ``[2, 1]``, reactant first), all
        on the CPU except ``ts_time``. Without a TS, these six are ``None``.

        The batched ``forward`` has ``2 + n_peaks`` rows: usually 3, but 20
        or more on pathological wiggly paths, and it must fit in GPU memory.

        Raises
        ------
        ValueError
            If ``samples.dEdt`` or the fresh energies are not finite, since a
            NaN would otherwise hide a peak and read as "no TS"; or if the
            potential returns more than one energy column.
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
            # One batched fresh forward at t=0, t=1 and every peak. Rows 0 and
            # 1 are the reactant and product energies, not candidates.
            times = torch.cat(
                [
                    self.t_init.reshape(1),
                    self.t_final.reshape(1),
                    candidate_times.to(device=self.device, dtype=self.dtype),
                ],
                dim=0,
            )
            cand_out = self.forward(
                times,
                return_velocities=False,
                return_energies=True,
                return_forces=True,
            )
            energies = cand_out.energies.detach().cpu()
            forces = cand_out.forces.detach().cpu()
            if energies.shape[-1] != 1:
                raise ValueError(
                    "ts_search needs one energy column; the potential returned "
                    f"energies of shape {tuple(energies.shape)}."
                )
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

    def _ts_fmax(self, force: torch.Tensor) -> torch.Tensor:
        """Per-atom fmax for atomistic systems; vector L2 norm otherwise.

        Atomistic force is laid out as ``[..., 3 * n_atoms]``; reshape
        to ``[..., n_atoms, 3]``, take the L2 norm over the xyz axis,
        and reduce to the per-atom maximum. Toy potentials (no
        ``n_atoms`` on the potential, e.g. Muller-Brown) get a plain
        vector L2 norm.
        """
        f = force.reshape(-1)
        n_atoms = (
            getattr(self.potential, "n_atoms", None)
            if self.potential is not None
            else None
        )
        if n_atoms is None:
            return torch.linalg.norm(f)
        return torch.linalg.norm(f.reshape(n_atoms, 3), dim=-1).max()
