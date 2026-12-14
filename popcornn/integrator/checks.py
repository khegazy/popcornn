"""The input checks of the path integrator, which raise ``ValueError`` and return None otherwise.

Each function holds a check that would otherwise sit in the middle of the
function it protects; the callers import this module and call
``checks.<name>``.
"""

from __future__ import annotations

import math
import numbers
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from popcornn.path import BasePath

    from .path_integrator import PathIntegrator


def integrator_settings(
    norm: str, rtol: float, atol: float, loss_rtol: float, loss_atol: float
) -> None:
    """Check the norm and the tolerances of a ``PathIntegrator``.

    Parameters
    ----------
    norm : str
        The norm of the error estimate.
    rtol, atol, loss_rtol, loss_atol : float
        The tolerances.

    Raises
    ------
    ValueError
        If ``norm`` is not ``"2"`` or ``"max"``, or a tolerance is not a
        finite number >= 0.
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


def ignored_loss_settings(
    key: str,
    loss_scales: object,
    loss_kwargs: object,
    loss_schedulers: object,
) -> None:
    """Check that no loss setting is given to an integrator that has no loss names.

    Parameters
    ----------
    key : str
        The integrator's config key, named in the message.
    loss_scales, loss_kwargs, loss_schedulers : object
        The loss settings; None if not given.

    Raises
    ------
    ValueError
        If any of them is not None.
    """
    ignored = [
        name
        for name, value in (
            ("loss_scales", loss_scales),
            ("loss_kwargs", loss_kwargs),
            ("loss_schedulers", loss_schedulers),
        )
        if value is not None
    ]
    if ignored:
        raise ValueError(
            f"{key} has {', '.join(ignored)} but no loss_names, "
            "so they would be ignored. Set loss_names, or remove them."
        )


def integrate_path_inputs(
    integrator: PathIntegrator,
    path: BasePath,
    t_init: float | torch.Tensor,
    t_final: float | torch.Tensor,
) -> None:
    """Check the integrator and the arguments of ``integrate_path``.

    Parameters
    ----------
    integrator : PathIntegrator
        The integrator; its terms, device and dtype are read.
    path : BasePath
        The path to integrate.
    t_init, t_final : float or torch.Tensor
        The integration bounds.

    Raises
    ------
    ValueError
        If the integrator has no path losses, the path is not on the
        integrator's device or in its dtype, or the bounds do not satisfy
        ``path.t_init <= t_init < t_final <= path.t_final``.
    """
    if not integrator.terms:
        raise ValueError(
            "The integrator has no path losses: set loss_names, "
            "for example to 'pvre', in integrator_params."
        )
    # padaquad resolves device=None to a device with an index (cuda:0), as
    # torch does for the path's tensors, so the two compare equal.
    dtype = (
        integrator.dtype if integrator.dtype is not None else torch.get_default_dtype()
    )
    if path.t_init.device != integrator._solver.device or path.t_init.dtype != dtype:
        raise ValueError(
            f"The path is on {path.t_init.device} in {path.t_init.dtype}, but "
            f"the integrator runs on {integrator._solver.device} in {dtype}: build "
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
