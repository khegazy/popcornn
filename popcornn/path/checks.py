"""The input checks of the path classes, which raise ``ValueError`` and return None otherwise.

Each function holds a check that would otherwise sit in the middle of the code
it protects; the callers import this module and call ``checks.<name>``.
"""

from __future__ import annotations

import numbers
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from popcornn.potential import BasePotential, PotentialOutput

    from .base_path import BasePath
    from .ts_search import SamplesCache


def endpoints(path: BasePath) -> None:
    """Check that ``get_positions`` returns the reactant at ``t = 0`` and the product at ``t = 1``.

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

    Parameters
    ----------
    path : BasePath
        The path to check.

    Raises
    ------
    ValueError
        If the positions at ``t = 0`` and ``t = 1`` differ from the endpoints.
    """
    with torch.no_grad():
        actual = path.get_positions(torch.cat([path.t_init, path.t_final]))
    expected = torch.stack([path.initial_position, path.final_position])
    tolerance = 10 * torch.finfo(path.dtype).eps
    if actual.shape != expected.shape or not torch.allclose(
        actual.to(expected),
        expected,
        rtol=tolerance,
        atol=tolerance * expected.abs().max().clamp(min=1),
    ):
        raise ValueError(
            f"Path {type(path).__name__}: get_positions must return the reactant "
            "at t = 0 and the product at t = 1 (checked with the path's "
            "parameters as built), but it returned different positions "
            f"(tolerance {tolerance:.1e}).\n"
            f"Expected, at t = 0 and t = 1:\n{expected}\nActual:\n{actual}"
        )


def potential_output(
    potential: BasePotential,
    output: PotentialOutput,
    positions: torch.Tensor,
    return_energies: bool,
    return_energies_decomposed: bool,
    return_forces: bool,
    return_forces_decomposed: bool,
) -> None:
    """Check that the potential returned every requested field, with the energies and forces in the right shape.

    Not every potential fills every field of ``PotentialOutput`` (most
    have no decomposed energies or forces), so the missing field is
    reported here, where the request was made, rather than as a failure
    later in the loss. For the same reason, energies that are not of shape
    ``[N, 1]`` (for example ``[N]``) and forces that are not of the shape
    of ``positions`` are reported here, not as a failure in the TS search.

    Parameters
    ----------
    potential : BasePotential
        The potential that produced ``output``, named in the messages.
    output : PotentialOutput
        The potential's result at ``positions``.
    positions : torch.Tensor
        The configurations the potential was evaluated at, shape ``[N, D]``.
    return_energies, return_energies_decomposed, return_forces, return_forces_decomposed : bool
        Which fields of ``output`` were requested.

    Raises
    ------
    ValueError
        If a requested field is None, or the energies are not of shape
        ``[N, 1]`` or the forces not of the shape of ``positions``.
    """
    name = type(potential).__name__
    if return_energies and output.energies is None:
        raise ValueError(f"Potential {name} cannot calculate energies")
    if return_energies_decomposed and output.energies_decomposed is None:
        raise ValueError(f"Potential {name} cannot calculate energies_decomposed")
    if return_forces and output.forces is None:
        raise ValueError(f"Potential {name} cannot calculate forces")
    if return_forces_decomposed and output.forces_decomposed is None:
        raise ValueError(f"Potential {name} cannot calculate forces_decomposed")
    if return_energies and output.energies.shape != (len(positions), 1):
        raise ValueError(
            f"Potential {name} returned energies of shape "
            f"{tuple(output.energies.shape)}; they must have shape "
            f"[N, 1] = {(len(positions), 1)}, one energy per configuration "
            "(for example energies.unsqueeze(-1))."
        )
    if return_forces and output.forces.shape != positions.shape:
        raise ValueError(
            f"Potential {name} returned forces of shape "
            f"{tuple(output.forces.shape)}; they must have shape "
            f"[N, D] = {tuple(positions.shape)}, the shape of the positions."
        )


def ts_search_inputs(
    path: BasePath,
    samples: SamplesCache | None,
    time: torch.Tensor | None,
    max_batch: int | None,
) -> None:
    """Check the arguments of ``ts_search`` and the state of the path, before anything is evaluated.

    Parameters
    ----------
    path : BasePath
        The path that searches; its potential is read.
    samples : SamplesCache or None
        The integrator's samples, if given.
    time : torch.Tensor or None
        The path parameter values to evaluate, if given.
    max_batch : int or None
        The most points evaluated in one call.

    Raises
    ------
    ValueError
        If ``torch.inference_mode()`` is enabled, ``max_batch`` is neither
        None nor an integer >= 1, no potential is attached, or neither or both
        of ``samples`` and ``time`` are given.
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
            f"ts_search: max_batch must be None or an integer >= 1; got {max_batch!r}."
        )
    if path.potential is None:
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


def time_grid(grid: torch.Tensor, t_init: torch.Tensor, t_final: torch.Tensor) -> None:
    """Check the path parameter values that ``ts_search`` evaluates.

    Parameters
    ----------
    grid : torch.Tensor
        The values, converted to the path's device and dtype.
    t_init, t_final : torch.Tensor
        The path's bounds, 0-d or of one element.

    Raises
    ------
    ValueError
        If ``grid`` is not one-dimensional with at least two values, has a
        NaN or infinite value, or has a value outside ``[t_init, t_final]``.
    """
    if grid.ndim != 1 or len(grid) < 2:
        raise ValueError(
            "ts_search: time must be a 1-D tensor of at least 2 values of "
            f"the path parameter, for example torch.linspace(0, 1, 101); "
            f"got shape {tuple(grid.shape)}."
        )
    if not torch.isfinite(grid).all():
        raise ValueError("ts_search: time has NaN or inf values.")
    if grid.min() < t_init.item() or grid.max() > t_final.item():
        raise ValueError(
            f"ts_search: time must lie in [{t_init.item():g}, "
            f"{t_final.item():g}]; got values from {grid.min().item():g} "
            f"to {grid.max().item():g}."
        )


def sample_lengths(samples: SamplesCache) -> None:
    """Check that the fields of the integrator's samples have the same length.

    Parameters
    ----------
    samples : SamplesCache
        The integrator's samples.

    Raises
    ------
    ValueError
        If ``samples.time``, ``samples.energies`` and ``samples.dEdt`` differ
        in length.
    """
    if not len(samples.time) == len(samples.energies) == len(samples.dEdt):
        raise ValueError(
            "ts_search: samples.time, samples.energies and samples.dEdt "
            f"must have the same length; got {len(samples.time)}, "
            f"{len(samples.energies)} and {len(samples.dEdt)}."
        )


def soft_one_hot_bumps(n: int) -> None:
    """Check that a ``SoftOneHot`` path has at least two bumps.

    Parameters
    ----------
    n : int
        The requested number of bumps.

    Raises
    ------
    ValueError
        If ``int(n)`` is less than 2.
    """
    if int(n) < 2:
        raise ValueError(
            f"SoftOneHot needs n >= 2 bumps, since the initial centers are "
            f"spaced 2 / (n - 1) apart; got n={n!r}."
        )


def softmax_depth(depth: int) -> None:
    """Check that the ``softmax`` activation of an ``MLP`` path has ``depth=2``.

    Parameters
    ----------
    depth : int
        The requested depth.

    Raises
    ------
    ValueError
        If ``depth`` is not 2.
    """
    if depth != 2:
        raise ValueError(
            f"activation='softmax' requires depth=2 (softmax in interior "
            f"layers loses the partition-of-unity geometry); got depth={depth}"
        )


def activation_name(activation: str, valid: dict[str, type]) -> None:
    """Check that an ``MLP`` path's activation is one of the elementwise activations.

    Parameters
    ----------
    activation : str
        The requested activation name.
    valid : dict of str to type
        The elementwise activation classes by lower-case name.

    Raises
    ------
    ValueError
        If the lower-cased ``activation`` is not in ``valid``.
    """
    if activation.lower() not in valid:
        raise ValueError(
            f"Unknown activation {activation!r}; choose 'softmax' or one "
            f"of {sorted(valid)}."
        )
