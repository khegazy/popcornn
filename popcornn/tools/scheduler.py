"""Schedulers: values that change once per optimizer step.

One mechanism schedules every value popcornn changes during a stage:

- the learning rate of the stage's optimizer (``optimizer_params.lr_scheduler``);
- the weight (scale) of each integrand in the path integral, the TS loss and
  the TS region loss (the ``schedulers`` of each);
- the parameters of the growing-string weight of the path integral.

A scheduler is any class of ``torch.optim.lr_scheduler`` except
``ReduceLROnPlateau``, which steps on a measured loss rather than once per
step, plus popcornn's ``Anneal`` and any class a user adds with
``register_scheduler``. A loss weight is held as the learning rate of a
stand-in optimizer with no parameters (``ScheduledValue``), so the same
classes drive it as drive a learning rate.
"""

from __future__ import annotations

import inspect
import logging
import math

import torch
from torch.optim import SGD, lr_scheduler

logger = logging.getLogger(__name__)


class Anneal(lr_scheduler.LRScheduler):
    r"""From the starting value to ``end_value`` over ``total_iters`` steps, then held.

    At step :math:`k` the value is

    .. math::
        v_k = v_0 + (v_\mathrm{end} - v_0)\, f\!\left(\min(k, K)/K\right),
        \qquad f(x) = x \ \text{(linear)} \ \text{or} \
        \tfrac{1}{2}\left(1 - \cos \pi x\right) \ \text{(cosine)},

    with :math:`v_0` the value it starts from (the configured scale, or the
    optimizer's learning rate) and :math:`K` = ``total_iters``.

    It fills two gaps in ``torch.optim.lr_scheduler``: ``LinearLR`` only
    scales by factors in (0, 1], so it cannot ramp a weight up from 0, and
    ``CosineAnnealingLR`` rises again after ``T_max`` instead of holding.

    It sets the value from this closed form, not from the value of the
    previous step, so inside ``SequentialLR`` it starts again from
    :math:`v_0` at its milestone, and ``build_scheduler`` keeps it out of
    ``ChainedScheduler``, where it would undo the other schedulers.

    Parameters
    ----------
    optimizer : torch.optim.Optimizer
        The optimizer whose learning rate this schedules.
    end_value : float
        The value from step ``total_iters`` on. Any finite number.
    total_iters : int
        Number of steps to reach ``end_value``; at least 1.
    shape : {"linear", "cosine"}, default "linear"
        The interpolation :math:`f`.

    Raises
    ------
    ValueError
        If ``end_value`` is not finite, ``total_iters`` is not an integer
        >= 1, or ``shape`` is not one of the two shapes.
    """

    SHAPES = ("linear", "cosine")

    def __init__(self, optimizer, end_value, total_iters, shape="linear"):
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
        if shape not in self.SHAPES:
            raise ValueError(
                f"anneal: shape must be one of {self.SHAPES}; got {shape!r}."
            )
        self.end_value = float(end_value)
        self.total_iters = total_iters
        self.shape = shape
        super().__init__(optimizer)

    def get_lr(self):
        x = min(self.last_epoch, self.total_iters) / self.total_iters
        f = x if self.shape == "linear" else (1 - math.cos(math.pi * x)) / 2
        return [base + (self.end_value - base) * f for base in self.base_lrs]


# Every scheduler by its lower-case name: popcornn's Anneal, torch's classes,
# and those added with register_scheduler.
SCHEDULERS = {"anneal": Anneal} | {
    name.lower(): cls
    for name, cls in vars(lr_scheduler).items()
    if not name.startswith("_")
    and inspect.isclass(cls)
    and issubclass(cls, lr_scheduler.LRScheduler)
    and cls not in (lr_scheduler.LRScheduler, lr_scheduler.ReduceLROnPlateau)
}
# The names above, which register_scheduler never replaces.
BUILTIN_SCHEDULERS = frozenset(SCHEDULERS)


def register_scheduler(name: str, scheduler_class: type) -> None:
    """Make a user-defined scheduler usable by name in every scheduler dict.

    ``scheduler_class`` is a subclass of ``torch.optim.lr_scheduler.LRScheduler``
    whose constructor takes the optimizer as ``optimizer``, followed by its
    own arguments (the other keys of the scheduler dict). Its ``get_lr()``
    returns one value per parameter group, usually from ``self.last_epoch``
    (the step) and ``self.base_lrs`` (the configured values); see the docs
    page "Advanced", section "Custom schedulers". Call it before
    ``Popcornn.optimize_path``. Registering a user name again replaces the
    earlier class and logs a warning, so rerunning a notebook cell works.

    Parameters
    ----------
    name : str
        The scheduler's name, matched case-insensitively. It cannot be a
        built-in name (``BUILTIN_SCHEDULERS``).
    scheduler_class : type
        A subclass of ``LRScheduler``, other than ``ReduceLROnPlateau``.

    Raises
    ------
    TypeError
        If ``name`` is not a str, or ``scheduler_class`` is not such a
        subclass.
    ValueError
        If ``name`` is a built-in scheduler's name.
    """
    if not isinstance(name, str):
        raise TypeError(f"register_scheduler: name must be a str; got {name!r}.")
    if not (
        inspect.isclass(scheduler_class)
        and issubclass(scheduler_class, lr_scheduler.LRScheduler)
        and not issubclass(scheduler_class, lr_scheduler.ReduceLROnPlateau)
    ):
        raise TypeError(
            "register_scheduler: scheduler_class must be a subclass of "
            "torch.optim.lr_scheduler.LRScheduler (not ReduceLROnPlateau, which "
            f"steps on a measured loss); got {scheduler_class!r}."
        )
    key = name.lower()
    if key in BUILTIN_SCHEDULERS:
        raise ValueError(
            f"register_scheduler: {name!r} is a built-in scheduler's name; "
            "choose another name."
        )
    if key in SCHEDULERS:
        logger.warning(
            f"register_scheduler: {name!r} named {SCHEDULERS[key].__name__}; "
            f"it now names {scheduler_class.__name__}."
        )
    SCHEDULERS[key] = scheduler_class


def build_scheduler(optimizer, settings) -> lr_scheduler.LRScheduler:
    """Build a scheduler of ``optimizer`` from its settings.

    Parameters
    ----------
    optimizer : torch.optim.Optimizer
        The optimizer whose learning rate the scheduler changes.
    settings : dict
        ``{"name": <class name>, <argument>: <value>, ...}``. The name is
        matched case-insensitively against ``SCHEDULERS``, for example
        ``"cosineannealinglr"`` or ``"anneal"``; the other keys are the
        class's arguments. ``SequentialLR`` and ``ChainedScheduler`` take
        ``schedulers`` as a list of such dicts, built on the same optimizer.
        ``settings`` itself is not changed, so one config can build several
        schedulers.

    Raises
    ------
    TypeError
        If ``settings`` is not a dict with a str ``name``, ``schedulers`` is
        not a list, or the class rejects its arguments.
    ValueError
        If the name is not in ``SCHEDULERS``, a ``SequentialLR`` holds a
        ``SequentialLR`` or ``ChainedScheduler`` after its first scheduler,
        or a ``ChainedScheduler`` holds an ``Anneal``.
    """
    if not isinstance(settings, dict) or not isinstance(settings.get("name"), str):
        raise TypeError(
            "A scheduler must be a dict with a str 'name', such as "
            f"{{'name': 'cosineannealinglr', 'T_max': 100}}; got {settings!r}."
        )
    arguments = dict(settings)
    name = arguments.pop("name").lower()
    if name not in SCHEDULERS:
        raise ValueError(
            f"Unknown scheduler {settings['name']!r}; choose from {sorted(SCHEDULERS)} "
            "(ReduceLROnPlateau is not supported: it steps on a measured loss)."
        )
    if "schedulers" in arguments:
        if not isinstance(arguments["schedulers"], list):
            raise TypeError(
                f"{settings['name']}: schedulers must be a list of scheduler "
                f"dicts; got {arguments['schedulers']!r}."
            )
        arguments["schedulers"] = [
            build_scheduler(optimizer, inner) for inner in arguments["schedulers"]
        ]
        # Two combinations torch builds but cannot run as meant. SequentialLR
        # restarts each later scheduler with step(0), which SequentialLR and
        # ChainedScheduler do not take: TypeError at the milestone, mid-stage.
        # ChainedScheduler composes schedulers that each change the value of
        # the previous step; Anneal sets the value from its closed form, which
        # undoes the others.
        for position, inner in enumerate(arguments["schedulers"]):
            if (
                name == "sequentiallr"
                and position > 0
                and isinstance(
                    inner, lr_scheduler.SequentialLR | lr_scheduler.ChainedScheduler
                )
            ) or (name == "chainedscheduler" and isinstance(inner, Anneal)):
                raise ValueError(
                    f"{settings['name']} cannot hold {type(inner).__name__} at "
                    f"position {position} of its schedulers: sequentiallr can hold "
                    "sequentiallr or chainedscheduler only first, and "
                    "chainedscheduler cannot hold anneal (put anneal in "
                    "sequentiallr instead)."
                )
    return SCHEDULERS[name](optimizer=optimizer, **arguments)


class ScheduledValue:
    """A number that a scheduler may change once per optimizer step.

    The number is the learning rate of a stand-in optimizer that holds no
    parameters, so that any scheduler ``build_scheduler`` builds can drive it.

    Parameters
    ----------
    value : float
        The starting value, for example a configured scale.
    scheduler : dict, optional
        Settings of ``build_scheduler``. ``None`` keeps the value constant.

    Raises
    ------
    ValueError
        If ``value`` is not a finite number, or ``build_scheduler`` rejects
        ``scheduler``.
    """

    def __init__(self, value, scheduler=None):
        value = float(value)
        if not math.isfinite(value):
            raise ValueError(f"A scheduled value must be finite; got {value!r}.")
        # SGD rejects a negative learning rate, but a scale may be negative:
        # set the value after construction.
        self._optimizer = SGD([torch.zeros(0, requires_grad=True)], lr=0.0)
        self._optimizer.param_groups[0]["lr"] = value
        self.scheduler = (
            None if scheduler is None else build_scheduler(self._optimizer, scheduler)
        )

    @property
    def value(self) -> float:
        """The value at the current step."""
        return self._optimizer.param_groups[0]["lr"]

    def step(self):
        """Advance the scheduler by one step; nothing when the value is constant."""
        if self.scheduler is not None:
            # The stand-in optimizer has no parameters, so its step does
            # nothing, but torch warns if a scheduler steps before its optimizer.
            self._optimizer.step()
            self.scheduler.step()
