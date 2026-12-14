"""Schedulers: rules that change a value once per optimizer step.

One mechanism schedules every value popcornn can change during a stage:

- the learning rate of the stage's optimizer (``optimizer_params.lr_scheduler``);
- the weight (scale) of each path loss in the path integral, the TS loss and
  the TS region loss (the ``schedulers`` of each);
- the parameters of the integration envelope of the path integral.

A scheduler is any class of ``torch.optim.lr_scheduler`` except
``ReduceLROnPlateau``, which steps on a measured loss rather than once per
step, plus popcornn's ``Anneal`` and any class a user adds with
``register_scheduler``. A loss weight or envelope parameter is held as the
learning rate of a stand-in optimizer whose only parameter is an empty tensor
(``ScheduledValue``), so that the same classes drive it as drive a learning
rate. See :ref:`Schedulers <schedulers>`.
"""

from __future__ import annotations

import inspect
import logging
import math

import torch
from torch.optim import SGD, lr_scheduler

from popcornn.tools.registry import (
    _call_with_config,
    _lookup,
    _register_by_decorator,
)

logger = logging.getLogger(__name__)


SCHEDULERS: dict[str, type[lr_scheduler.LRScheduler]] = {}
"""Every scheduler class by its lower-case name.

popcornn's ``Anneal`` (``"anneal"``), every class of
``torch.optim.lr_scheduler`` except ``ReduceLROnPlateau`` (for example
``"cosineannealinglr"``), and the classes added with ``register_scheduler``.
"""
BUILTIN_SCHEDULERS: dict[str, str] = {}
"""The built-in schedulers, each name with the module and qualified name of its class, which ``register_scheduler`` cannot replace.

Filled once, when this module has registered ``Anneal`` and the torch classes,
from ``SCHEDULERS``, so a new built-in needs no entry here. Until then the dict
is empty, which is how the built-ins register themselves."""


def _is_scheduler(value) -> bool:
    """Return whether ``value`` is a scheduler class popcornn can step: an ``LRScheduler`` subclass other than ``ReduceLROnPlateau``, which steps on a measured loss."""
    return (
        isinstance(value, type)
        and issubclass(value, lr_scheduler.LRScheduler)
        and not issubclass(value, lr_scheduler.ReduceLROnPlateau)
    )


def register_scheduler(name: str):
    """Make a user-defined scheduler class usable by name in every scheduler dict, as a decorator.

    The class is a subclass of ``torch.optim.lr_scheduler.LRScheduler``
    whose constructor takes the optimizer as ``optimizer``, followed by its
    own arguments (the other keys of the scheduler dict). Its ``get_lr()``
    returns one value per parameter group, usually from ``self.last_epoch``
    (the step, from 0) and ``self.base_lrs`` (the configured values); see
    :ref:`Custom schedulers <custom-schedulers>`. Import the file that
    defines the class before building the ``PathIntegrator`` or
    ``PathOptimizer`` whose settings use the name, since schedulers are built
    then (with ``Popcornn``, before ``optimize_path``). Registering a user name
    again replaces the earlier class and logs a warning, so that rerunning a
    notebook cell works. popcornn cannot tell when a registered scheduler stops
    changing, so a stage that schedules a loss weight with it and sets
    ``threshold`` must also set ``start_threshold_after``.

    Parameters
    ----------
    name : str
        The scheduler's name. It cannot be a
        built-in name (``BUILTIN_SCHEDULERS``), unless the class is that
        built-in's own, the class that ``BUILTIN_SCHEDULERS`` names; this is
        how ``Anneal`` registers itself.

    Returns
    -------
    callable
        A decorator that registers the class it is given under ``name`` and
        returns it unchanged.

    Raises
    ------
    TypeError
        If ``name`` is not a str (also when the decorator is written without
        the name, ``@register_scheduler``), or the decorated class is not a
        subclass of ``LRScheduler`` other than ``ReduceLROnPlateau``.
    ValueError
        If ``name`` is a built-in scheduler's name and the class is not that
        built-in's own.

    Examples
    --------
    A scheduler that closes a fixed fraction ``rate`` of the gap to
    ``target`` at every step, used on a weight that starts at 1:

    >>> from torch.optim.lr_scheduler import LRScheduler
    >>> from popcornn.optimization import ScheduledValue, register_scheduler
    >>> @register_scheduler("exponential_ramp")
    ... class ExponentialRamp(LRScheduler):
    ...     def __init__(self, optimizer, target, rate):
    ...         self.target, self.rate = target, rate
    ...         super().__init__(optimizer)
    ...     def get_lr(self):
    ...         remaining = (1 - self.rate) ** self.last_epoch
    ...         return [self.target + (base - self.target) * remaining for base in self.base_lrs]
    >>> weight = ScheduledValue(1.0, {"name": "exponential_ramp", "target": 0.0, "rate": 0.5})
    >>> values = []
    >>> for _ in range(3):
    ...     values.append(weight.value)
    ...     weight.step()
    >>> values
    [1.0, 0.5, 0.25]
    """
    return _register_by_decorator(
        name,
        kind="scheduler",
        registry=SCHEDULERS,
        builtins=BUILTIN_SCHEDULERS,
        valid=_is_scheduler,
        expected="the decorated class must be a subclass of "
        "torch.optim.lr_scheduler.LRScheduler (not ReduceLROnPlateau, which "
        "steps on a measured loss)",
        logger=logger,
    )


@register_scheduler("anneal")
class Anneal(lr_scheduler.LRScheduler):
    r"""Go from the starting value to ``end_value`` over ``total_iters`` steps, then hold it.

    At step :math:`k` the value is

    .. math::

       v_k = v_0 + (v_\mathrm{end} - v_0)\, f\!\left(\min(k, K)/K\right),
       \qquad f(x) = x \ \text{(linear)} \ \text{or} \
       \tfrac{1}{2}\left(1 - \cos \pi x\right) \ \text{(cosine)},

    with :math:`v_0` the value it starts from (the configured scale, or the
    optimizer's learning rate) and :math:`K` = ``total_iters``. Its name in a
    scheduler dict is ``"anneal"``, for example ``{"name": "anneal",
    "end_value": 0.0, "total_iters": 100}``.

    It fills two gaps in ``torch.optim.lr_scheduler``: ``LinearLR`` only
    scales by factors in (0, 1], so it cannot ramp a weight up from 0, and
    ``CosineAnnealingLR`` rises again after ``T_max`` instead of holding.

    It sets the value from this formula, not from the value of the
    previous step, so inside ``SequentialLR`` it starts again from :math:`v_0` at
    its milestone, and ``build_scheduler`` keeps it out of
    ``ChainedScheduler``, where it would undo the other schedulers.
    """

    # The interpolations f that shape may name.
    SHAPES = ("linear", "cosine")

    def __init__(self, optimizer, end_value, total_iters, shape="linear"):
        r"""Check the settings and attach the scheduler to ``optimizer``.

        Parameters
        ----------
        optimizer : torch.optim.Optimizer
            The optimizer whose learning rate this schedules (for a loss
            weight, the stand-in optimizer of a ``ScheduledValue``).
        end_value : float
            The value from step ``total_iters`` on. Any finite number.
        total_iters : int
            The number of steps to reach ``end_value``; at least 1.
        shape : {"linear", "cosine"}, default "linear"
            The interpolation :math:`f`.

        Raises
        ------
        ValueError
            If ``end_value`` is not finite, ``total_iters`` is not an
            integer >= 1, or ``shape`` is not one of the two shapes.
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
        if shape not in self.SHAPES:
            raise ValueError(
                f"anneal: shape must be one of {self.SHAPES}; got {shape!r}."
            )
        self.end_value = float(end_value)
        self.total_iters = total_iters
        self.shape = shape
        super().__init__(optimizer)

    def get_lr(self):
        """Return the value of each parameter group at the current step, ``self.last_epoch``."""
        x = min(self.last_epoch, self.total_iters) / self.total_iters
        f = x if self.shape == "linear" else (1 - math.cos(math.pi * x)) / 2
        return [base + (self.end_value - base) * f for base in self.base_lrs]


# The torch schedulers, chosen by the same check as a user's.
for _name, _cls in vars(lr_scheduler).items():
    if (
        not _name.startswith("_")
        and _cls is not lr_scheduler.LRScheduler
        and _is_scheduler(_cls)
    ):
        register_scheduler(_name.lower())(_cls)
BUILTIN_SCHEDULERS.update(
    {name: f"{cls.__module__}.{cls.__qualname__}" for name, cls in SCHEDULERS.items()}
)


def build_scheduler(optimizer, settings, where="scheduler") -> lr_scheduler.LRScheduler:
    """Build a scheduler of ``optimizer`` from its settings dict.

    Parameters
    ----------
    optimizer : torch.optim.Optimizer
        The optimizer whose learning rate the scheduler changes.
    settings : dict
        ``{"name": <class name>, <argument>: <value>, ...}``. The name is
        a key of ``SCHEDULERS``, for example
        ``"cosineannealinglr"`` or ``"anneal"``; the other keys are the
        class's arguments. ``SequentialLR`` and ``ChainedScheduler`` take
        ``schedulers`` as a list of such dicts, built on the same optimizer.
        ``settings`` itself is not changed, so one config can build several
        schedulers.
    where : str, default "scheduler"
        Where ``settings`` sits in the user's configuration, for the error
        messages, for example ``optimizer_params.lr_scheduler``.

    Returns
    -------
    torch.optim.lr_scheduler.LRScheduler
        The scheduler, attached to ``optimizer``.

    Raises
    ------
    TypeError
        If ``settings`` is not a dict with a str ``name``, ``schedulers`` is
        not a list, or the class does not take one of the arguments or
        lacks a required one (the message names ``where``, the valid keys and
        a close match when there is one).
    ValueError
        If the class rejects an argument's value (``anneal`` with
        ``total_iters: 0``, for example), the name is not in
        ``SCHEDULERS`` (``ReduceLROnPlateau`` is not: it steps on a measured
        loss), a ``SequentialLR`` holds a
        ``SequentialLR`` or ``ChainedScheduler`` after its first scheduler,
        or a ``ChainedScheduler`` holds a scheduler that sets the value
        outright (``Anneal``, ``OneCycleLR``, ``CyclicLR``,
        ``CosineAnnealingWarmRestarts`` or ``LambdaLR``).
    """
    if not isinstance(settings, dict) or not isinstance(settings.get("name"), str):
        raise TypeError(
            f"{where} must be a dict with a str 'name', such as "
            f"{{'name': 'cosineannealinglr', 'T_max': 100}}; got {settings!r}."
        )
    arguments = dict(settings)
    scheduler_class = _lookup(
        SCHEDULERS, BUILTIN_SCHEDULERS, arguments.pop("name"), "scheduler"
    )
    if "schedulers" in arguments:
        if not isinstance(arguments["schedulers"], list):
            raise TypeError(
                f"{where}: schedulers must be a list of scheduler dicts "
                f"({settings['name']}); got {arguments['schedulers']!r}."
            )
        arguments["schedulers"] = [
            build_scheduler(optimizer, inner, f"{where}.schedulers[{position}]")
            for position, inner in enumerate(arguments["schedulers"])
        ]
        # Two combinations torch builds but cannot run as meant. SequentialLR
        # restarts each later scheduler with step(0), which SequentialLR and
        # ChainedScheduler do not accept: a TypeError at the milestone, in the
        # middle of a stage. ChainedScheduler composes schedulers that each
        # change the value of the previous step. The five classes below set
        # the value from their own formula, ignoring the value of the previous
        # step, so they undo the others (and onecyclelr raises once the others
        # outlast its total_steps).
        for position, inner in enumerate(arguments["schedulers"]):
            if (
                scheduler_class is lr_scheduler.SequentialLR
                and position > 0
                and isinstance(
                    inner, lr_scheduler.SequentialLR | lr_scheduler.ChainedScheduler
                )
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
                    f"{settings['name']} cannot hold {type(inner).__name__} at "
                    f"position {position} of its schedulers: sequentiallr can hold "
                    "sequentiallr or chainedscheduler only first, and "
                    "chainedscheduler cannot hold anneal, onecyclelr, cycliclr, "
                    "cosineannealingwarmrestarts or lambdalr, which set the value "
                    "outright (put them in sequentiallr instead)."
                )
    return _call_with_config(
        scheduler_class,
        arguments,
        where,
        f"scheduler {settings['name']!r}",
        optimizer=optimizer,
    )


def _finish_step(settings) -> int | None:
    """Return the step from which a scheduler's value never changes again.

    It is the first such step, except for settings that change nothing over
    some steps (for example ``constantlr`` with ``factor: 1.0`` last in a
    ``sequentiallr``), where it can be later; it is never too early.

    Read from the settings ``build_scheduler`` built the scheduler from:

    - ``anneal``, ``constantlr``, ``linearlr``, ``polynomiallr``:
      ``total_iters``;
    - ``multisteplr``: its last milestone;
    - ``onecyclelr``: ``total_steps - 1``;
    - ``sequentiallr``: its last milestone (0 if it has one scheduler) plus
      the finish step of its last scheduler, which restarts at that milestone;
    - ``chainedscheduler``: the latest finish step of its schedulers.

    Every other scheduler has none: ``cosineannealinglr`` (periodic, with
    period ``2 T_max``), ``cosineannealingwarmrestarts`` and ``cycliclr``
    repeat, ``steplr`` and ``exponentiallr`` change forever, and for
    ``lambdalr``, ``multiplicativelr`` and registered classes popcornn cannot
    tell.

    Parameters
    ----------
    settings : dict
        Settings that ``build_scheduler`` accepted.

    Returns
    -------
    int or None
        The step, or None when there is none or popcornn cannot tell. Before
        this step, or always when it is None, the value has not settled.
    """
    cls = _lookup(SCHEDULERS, BUILTIN_SCHEDULERS, settings["name"], "scheduler")

    def argument(key):
        """The setting ``key``, or the class's default for it."""
        if key in settings:
            return settings[key]
        return inspect.signature(cls).parameters[key].default

    if cls in (
        Anneal,
        lr_scheduler.ConstantLR,
        lr_scheduler.LinearLR,
        lr_scheduler.PolynomialLR,
    ):
        return argument("total_iters")
    if cls is lr_scheduler.MultiStepLR:
        return max(argument("milestones"), default=0)
    if cls is lr_scheduler.OneCycleLR:
        total = argument("total_steps")
        if total is None:
            total = argument("epochs") * argument("steps_per_epoch")
        return total - 1
    if cls is lr_scheduler.SequentialLR:
        # The last scheduler starts at the last milestone; a single scheduler
        # (no milestones) starts at step 0.
        last = _finish_step(settings["schedulers"][-1])
        start = settings["milestones"][-1] if settings["milestones"] else 0
        return None if last is None else start + last
    if cls is lr_scheduler.ChainedScheduler:
        steps = [_finish_step(inner) for inner in settings["schedulers"]]
        return None if None in steps else max(steps)
    return None


class ScheduledValue:
    """A number that a scheduler may change once per optimizer step.

    The number is the learning rate of a stand-in optimizer whose only
    parameter is an empty tensor (torch rejects an optimizer with no
    parameters), so that any scheduler ``build_scheduler`` builds can drive
    it. Every loss weight and integration-envelope parameter is one;
    ``PathOptimizer`` calls ``step`` once per optimizer step.

    Attributes
    ----------
    finish_step : int or None
        The step from which the value never changes again (see the table of
        finish steps in :ref:`Schedulers <schedulers>`): 0 for a constant value,
        None when the scheduler has none or popcornn cannot tell.
    scheduler : torch.optim.lr_scheduler.LRScheduler or None
        The scheduler, or None for a constant value.
    """

    def __init__(self, value, scheduler=None, where="scheduler"):
        """Store the starting value and build its scheduler.

        Parameters
        ----------
        value : float
            The starting value, for example a configured scale. It may be
            negative. It is converted with ``float``, so a numeric string
            such as ``"10"`` is accepted as 10.0.
        scheduler : dict, optional
            The scheduler's settings (see ``build_scheduler``). None keeps
            the value constant.
        where : str, default "scheduler"
            Where ``scheduler`` sits in the user's configuration, for the
            error messages of ``build_scheduler``.

        Raises
        ------
        ValueError
            If ``value`` is not finite, is a string that is not a number
            (such as ``"abc"``), or ``build_scheduler`` rejects
            ``scheduler``.
        TypeError
            If ``value`` is neither a number nor a string (None or a list,
            for example), or ``build_scheduler`` rejects ``scheduler``.
        """
        value = float(value)
        if not math.isfinite(value):
            raise ValueError(f"A scheduled value must be finite; got {value!r}.")
        # SGD rejects a negative learning rate, but a scale may be negative,
        # so the value is set after construction.
        self._optimizer = SGD([torch.zeros(0, requires_grad=True)], lr=0.0)
        self._optimizer.param_groups[0]["lr"] = value
        self.scheduler = (
            None
            if scheduler is None
            else build_scheduler(self._optimizer, scheduler, where)
        )
        self.finish_step = 0 if scheduler is None else _finish_step(scheduler)
        self._steps = 0

    @property
    def value(self) -> float:
        """The value at the current step."""
        return self._optimizer.param_groups[0]["lr"]

    def step(self):
        """Advance the scheduler by one step.

        Does nothing once ``finish_step`` steps have been taken, since the
        value no longer changes; so ``onecyclelr``, which raises if stepped
        past ``total_steps``, holds its last value.
        """
        if self.finish_step is not None and self._steps >= self.finish_step:
            return
        self._steps += 1
        # The stand-in optimizer's only parameter is empty and has no
        # gradient, so its step does nothing, but torch warns if a scheduler
        # steps before its optimizer.
        self._optimizer.step()
        self.scheduler.step()
