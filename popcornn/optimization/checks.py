"""The input checks of the optimization package, which raise or log a warning and return None.

Each function holds a check that would otherwise sit in the middle of the
function it protects; the callers import this module and call
``checks.<name>``. A function that logs takes the caller's ``logger``, so
that the record keeps the name of the module that logs it.
"""

from __future__ import annotations

import math
import numbers
from typing import TYPE_CHECKING

import torch
from torch.optim import lr_scheduler

from popcornn.path import PATHS

if TYPE_CHECKING:
    import logging

    from popcornn.path import BasePath

    from .scheduler import ScheduledValue


def trainable(path: BasePath, purpose: str) -> None:
    """Check that ``path`` has parameters to train, naming the path if not.

    ``torch.optim`` would otherwise fail with "optimizer got an empty
    parameter list", which does not say which path or why.

    Parameters
    ----------
    path : BasePath
        The path.
    purpose : str
        Ends the sentence "so it cannot be ...", for example ``"optimized"``.

    Raises
    ------
    ValueError
        If the path has no parameters.
    """
    if any(True for _ in path.parameters()):
        return
    names = [name for name, cls in PATHS.items() if type(path) is cls]
    label = (
        f"The '{names[0]}' path ({type(path).__name__})"
        if names
        else f"The path {type(path).__name__}"
    )
    raise ValueError(
        f"{label} has no trainable parameters, so it cannot be {purpose}. Use a "
        "path with parameters, such as path_params {'name': 'mlp'}; the 'linear' "
        "path is the fixed straight line, for evaluating that line on a potential."
    )


def ts_losses_track_ts(losses: dict, track_ts: bool) -> None:
    """Check that the stage searches for the TS if it has a TS loss.

    Parameters
    ----------
    losses : dict
        The TS losses of the stage, by key.
    track_ts : bool
        Whether the stage runs the TS search.

    Raises
    ------
    ValueError
        If there is a TS loss and ``track_ts`` is off.
    """
    if losses and not track_ts:
        raise ValueError(
            f"{' and '.join(losses)} {'needs' if len(losses) == 1 else 'need'} "
            "the TS search, but track_ts is off in this stage. Turn track_ts "
            "on for the stage, or remove the TS loss."
        )


def convergence_settings(
    threshold: float | None, patience: int, start_threshold_after: int | None
) -> None:
    """Check the settings of the convergence check of a stage.

    Parameters
    ----------
    threshold : float or None
        The gradient norm below which the stage has converged.
    patience : int
        The number of consecutive steps below ``threshold``.
    start_threshold_after : int or None
        The first step at which the threshold is checked.

    Raises
    ------
    ValueError
        If ``threshold`` is not None or a finite number > 0, ``patience`` is
        not an integer >= 1, or ``start_threshold_after`` is not None or an
        integer >= 0.
    """
    if threshold is not None and (
        isinstance(threshold, bool)
        or not isinstance(threshold, numbers.Real)
        or not math.isfinite(threshold)
        or threshold <= 0
    ):
        raise ValueError(
            f"threshold must be None or a finite number > 0; got {threshold!r}."
        )
    if (
        isinstance(patience, bool)
        or not isinstance(patience, numbers.Integral)
        or patience < 1
    ):
        raise ValueError(f"patience must be an integer >= 1; got {patience!r}.")
    if start_threshold_after is not None and (
        isinstance(start_threshold_after, bool)
        or not isinstance(start_threshold_after, int)
        or start_threshold_after < 0
    ):
        raise ValueError(
            "start_threshold_after must be an integer >= 0; got "
            f"{start_threshold_after!r}."
        )


def unsettled_schedules(scheduled_values: dict[str, ScheduledValue]) -> None:
    """Check that every schedule has a step after which it stops changing.

    Parameters
    ----------
    scheduled_values : dict of str to ScheduledValue
        The scheduled values of the stage, by name.

    Raises
    ------
    ValueError
        If a value's ``finish_step`` is None.
    """
    unsettled = sorted(
        name for name, value in scheduled_values.items() if value.finish_step is None
    )
    if unsettled:
        raise ValueError(
            f"The schedules of {unsettled} have no step after which they "
            "stop changing (or popcornn cannot tell it), so the iteration "
            "from which to check the threshold is unknown: set "
            "optimizer_params.start_threshold_after."
        )


def ignored_start_threshold(
    logger: logging.Logger, threshold: float | None, start_threshold_after: int | None
) -> None:
    """Log a warning if ``start_threshold_after`` is set but there is no threshold to check.

    Parameters
    ----------
    logger : logging.Logger
        The caller's logger.
    threshold : float or None
        The gradient norm threshold.
    start_threshold_after : int or None
        The first step at which the threshold is checked.
    """
    if threshold is None and start_threshold_after is not None:
        logger.warning(
            "optimizer_params.start_threshold_after is set, but threshold is "
            "None, so there is no convergence check and it is ignored. Set "
            "threshold, or remove start_threshold_after."
        )


def optimizer_name(name: str, valid: dict[str, type]) -> None:
    """Check that ``name`` is an optimizer class of ``torch.optim``.

    Parameters
    ----------
    name : str
        The requested optimizer name.
    valid : dict of str to type
        The optimizer classes by lower-case name.

    Raises
    ------
    ValueError
        If the lower-cased ``name`` is not in ``valid``.
    """
    if name.lower() not in valid:
        raise ValueError(f"Unknown optimizer {name!r}; choose one of {sorted(valid)}.")


def ts_losses_samples(samples: object | None) -> None:
    """Check that the integrator returned the samples the TS losses need.

    Parameters
    ----------
    samples : SamplesCache or None
        The samples the integrator returned.

    Raises
    ------
    ValueError
        If ``samples`` is None.
    """
    if samples is None:
        raise ValueError(
            "The TS losses need this step's ts_search, but the integrator "
            "returned no samples: build it with track_ts=True."
        )


def ts_losses_skipped(logger: logging.Logger, skips: int, iteration: int) -> None:
    """Log a warning on the first step on which the TS losses are skipped.

    Parameters
    ----------
    logger : logging.Logger
        The caller's logger.
    skips : int
        The number of steps skipped so far, this one included.
    iteration : int
        The index of this step.
    """
    if skips == 1:
        logger.warning(
            f"Iteration {iteration}: the path has no transition "
            "state, so the TS losses are skipped on this step. Later "
            "skips in this stage are counted in the metrics field "
            "ts_loss_skips, not logged."
        )


def init_loss_finite(loss: torch.Tensor, n_steps: int) -> None:
    """Check that the loss of the path initialization is finite.

    A NaN loss never passes the threshold check, so without this a NaN
    target would run every step and return NaN parameters.

    Parameters
    ----------
    loss : torch.Tensor
        The loss, a 0-d tensor.
    n_steps : int
        The number of Adam steps taken so far.

    Raises
    ------
    ValueError
        If ``loss`` is NaN or infinite.
    """
    if not torch.isfinite(loss):
        msg = (
            f"Path initialization loss is {loss.item()} at step {n_steps}; "
            "check init_points and the path for NaN or Inf"
        )
        raise ValueError(msg)


def init_not_converged(
    logger: logging.Logger, max_steps: int, loss: float, threshold: float
) -> None:
    """Log a warning that the path initialization stopped at ``max_steps`` above the threshold.

    Parameters
    ----------
    logger : logging.Logger
        The caller's logger.
    max_steps : int
        The most Adam steps.
    loss : float
        The final loss.
    threshold : float
        The loss below which the fit counts as converged.
    """
    logger.warning(
        f"Path initialization did not converge after {max_steps} iterations: "
        f"loss {loss:.3e} is not below {threshold:g}"
    )


def anneal_settings(
    end_value: float, total_iters: int, shape: str, shapes: tuple[str, ...]
) -> None:
    """Check the settings of an ``Anneal`` scheduler.

    Parameters
    ----------
    end_value : float
        The value from step ``total_iters`` on.
    total_iters : int
        The number of steps to reach ``end_value``.
    shape : str
        The interpolation.
    shapes : tuple of str
        The shapes that may be named (``Anneal.SHAPES``).

    Raises
    ------
    ValueError
        If ``end_value`` is not a finite number, ``total_iters`` is not an
        integer >= 1, or ``shape`` is not in ``shapes``.
    """
    if isinstance(end_value, bool) or not (
        isinstance(end_value, int | float) and math.isfinite(end_value)
    ):
        raise ValueError(
            f"anneal: end_value must be a finite number; got {end_value!r}."
        )
    if isinstance(total_iters, bool) or not (
        isinstance(total_iters, int) and total_iters >= 1
    ):
        raise ValueError(
            f"anneal: total_iters must be an integer >= 1; got {total_iters!r}."
        )
    if shape not in shapes:
        raise ValueError(f"anneal: shape must be one of {shapes}; got {shape!r}.")


def scheduler_settings(settings: object, where: str) -> None:
    """Check that the settings of a scheduler are a dict with a str ``name``.

    Parameters
    ----------
    settings : object
        The settings given.
    where : str
        Where they were given, named in the message.

    Raises
    ------
    TypeError
        If ``settings`` is not a dict with a str ``name``.
    """
    if not isinstance(settings, dict) or not isinstance(settings.get("name"), str):
        raise TypeError(
            f"{where} must be a dict with a str 'name', such as "
            f"{{'name': 'cosineannealinglr', 'T_max': 100}}; got {settings!r}."
        )


def scheduler_list(where: str, name: str, schedulers: object) -> None:
    """Check that the ``schedulers`` of a combining scheduler are a list.

    Parameters
    ----------
    where : str
        Where the settings were given, named in the message.
    name : str
        The combining scheduler's name.
    schedulers : object
        The ``schedulers`` argument.

    Raises
    ------
    TypeError
        If ``schedulers`` is not a list.
    """
    if not isinstance(schedulers, list):
        raise TypeError(
            f"{where}: schedulers must be a list of scheduler dicts "
            f"({name}); got {schedulers!r}."
        )


def scheduler_combination(
    scheduler_class: type, inner: object, position: int, name: str
) -> None:
    """Check that a combining scheduler can hold the scheduler at ``position``.

    Two combinations torch builds but cannot run as meant. SequentialLR
    restarts each later scheduler with step(0), which SequentialLR and
    ChainedScheduler do not accept: a TypeError at the milestone, in the
    middle of a stage. ChainedScheduler composes schedulers that each
    change the value of the previous step. The five classes below set
    the value from their own formula, ignoring the value of the previous
    step, so they undo the others (and onecyclelr raises once the others
    outlast its total_steps).

    Parameters
    ----------
    scheduler_class : type
        The combining scheduler's class.
    inner : object
        The scheduler it holds.
    position : int
        Its position among the combining scheduler's schedulers.
    name : str
        The combining scheduler's name.

    Raises
    ------
    ValueError
        If ``scheduler_class`` is ``SequentialLR`` and ``inner`` is a
        ``SequentialLR`` or ``ChainedScheduler`` after the first position, or
        ``scheduler_class`` is ``ChainedScheduler`` and ``inner`` is an
        ``Anneal``, ``OneCycleLR``, ``CyclicLR``,
        ``CosineAnnealingWarmRestarts`` or ``LambdaLR``.
    """
    from .scheduler import Anneal  # noqa: PLC0415

    if (
        scheduler_class is lr_scheduler.SequentialLR
        and position > 0
        and isinstance(inner, lr_scheduler.SequentialLR | lr_scheduler.ChainedScheduler)
    ) or (
        scheduler_class is lr_scheduler.ChainedScheduler
        and isinstance(
            inner,
            Anneal
            | lr_scheduler.OneCycleLR
            | lr_scheduler.CyclicLR
            | lr_scheduler.CosineAnnealingWarmRestarts
            | lr_scheduler.LambdaLR,
        )
    ):
        raise ValueError(
            f"{name} cannot hold {type(inner).__name__} at "
            f"position {position} of its schedulers: sequentiallr can hold "
            "sequentiallr or chainedscheduler only first, and "
            "chainedscheduler cannot hold anneal, onecyclelr, cycliclr, "
            "cosineannealingwarmrestarts or lambdalr, which set the value "
            "outright (put them in sequentiallr instead)."
        )
