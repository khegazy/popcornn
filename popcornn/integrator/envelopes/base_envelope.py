"""The integration envelope: a weight on the path integral that depends on ``t``.

``IntegrationEnvelope`` turns the settings of ``integrator_params.integration_envelope``
into that weight. Its shape ``e(s)`` is an envelope function, found by name in
``ENVELOPES``; ``register_envelope`` adds a user's own (see
:ref:`Custom envelopes <custom-envelopes>`). The built-in ones are one per
file of this package, and the name of the file is the name of the envelope.
"""

from __future__ import annotations

import inspect
import logging
from typing import TYPE_CHECKING

import torch

from popcornn.optimization.scheduler import ScheduledValue
from popcornn.tools.registry import _builtin_names, _register_by_decorator

if TYPE_CHECKING:
    from collections.abc import Callable

logger = logging.getLogger(__name__)

ENVELOPES: dict[str, Callable] = {}
"""The envelope functions by name: the built-in ones, each added when its module is imported, and those added with ``register_envelope``.

Each is a function ``e(s, <parameter>=<default>, ...)`` of ``s`` in [0, 1],
with ``e(0) = 0`` and ``e(1) = 1``. Its arguments after ``s`` are its
parameters, which can be scheduled; one without a default is required.
"""
BUILTIN_ENVELOPES = _builtin_names(__package__, {"base_envelope"})
"""The built-in envelopes, each name with the module that defines it, which ``register_envelope`` cannot replace.

A built-in envelope is named by its module in ``popcornn/integrator/envelopes/``:
``sine.py`` is ``"sine"``."""
# The names an envelope parameter cannot have: IntegrationEnvelope's own
# arguments.
_RESERVED_PARAMETERS = frozenset({"name", "strength", "schedulers"})


def _is_envelope(function) -> bool:
    """Return whether ``function`` is a Python function ``e(s, ...)`` whose other arguments are named parameters that are not ``name``, ``strength`` or ``schedulers``."""
    arguments = (
        list(inspect.signature(function).parameters.values())
        if inspect.isfunction(function)
        else []
    )
    # s is passed by position and the parameters by name, so *args and
    # **kwargs could never be set.
    named = (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    return (
        bool(arguments)
        and arguments[0].kind
        in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        and all(argument.kind in named for argument in arguments[1:])
        and not _RESERVED_PARAMETERS & {argument.name for argument in arguments[1:]}
    )


def register_envelope(name: str):
    r"""Make an integration envelope function usable by name, as a decorator.

    After registration, ``name`` works as the ``name`` of
    ``integration_envelope`` in ``integrator_params``. Import the file that
    defines the function before building the ``PathIntegrator`` that uses the
    name, since names are looked up then (with ``Popcornn``, before
    ``optimize_path``). Names are case-sensitive. Registering a user name
    again replaces the earlier function and logs a warning, so that rerunning a
    notebook cell works. See :ref:`Custom envelopes <custom-envelopes>`.

    Parameters
    ----------
    name : str
        The envelope's name. It cannot be a built-in name
        (``BUILTIN_ENVELOPES``), unless the function is that built-in's own,
        defined in the module of that name in
        ``popcornn/integrator/envelopes/``; this is how the built-in envelopes
        register themselves.

    Returns
    -------
    callable
        A decorator that registers the function it is given under ``name``
        and returns it unchanged. The function is ``e(s, <parameter>=<default>, ...)``:
        a Python function of the tensor ``s`` in [0, 1], with ``e(0) = 0`` and
        ``e(1) = 1``, that returns a tensor of the shape of ``s``. Its
        arguments after ``s`` are its parameters: each is set in
        ``integration_envelope`` by name, can be scheduled, and is required
        unless it has a default. A parameter cannot be named ``name``,
        ``strength`` or ``schedulers``, and there can be no ``*args`` or
        ``**kwargs``. To reject a parameter value, raise ``ValueError``.
        ``IntegrationEnvelope`` checks the shape, ``e(0) = 0`` and
        ``e(1) = 1`` whenever it is built or evaluated.

    Raises
    ------
    TypeError
        If ``name`` is not a str (also when the decorator is written without
        the name, ``@register_envelope``), or the decorated object is not
        such a function.
    ValueError
        If ``name`` is a built-in envelope's name and the function is not that
        built-in's own.

    Examples
    --------
    A smoothstep envelope with a ``sharpness`` parameter. The weight is 1 at
    the ends of the integral and :math:`1/(1 + \lambda)` at its midpoint, with
    :math:`\lambda` the ``strength``:

    >>> import torch
    >>> from popcornn.integrator.envelopes import IntegrationEnvelope, register_envelope
    >>> @register_envelope("smoothstep")
    ... def smoothstep(s, sharpness=1.0):
    ...     if sharpness <= 0:
    ...         raise ValueError(f"sharpness must be > 0; it is {sharpness}.")
    ...     return (3 * s**2 - 2 * s**3) ** sharpness
    >>> envelope = IntegrationEnvelope(name="smoothstep", strength=100.0, sharpness=2.0)
    >>> w = envelope(torch.tensor([[0.0], [0.5], [1.0]]), t_init=0.0, t_final=1.0)
    >>> [round(value, 4) for value in w.flatten().tolist()]
    [1.0, 0.0099, 1.0]
    """
    return _register_by_decorator(
        name,
        kind="envelope",
        registry=ENVELOPES,
        builtins=BUILTIN_ENVELOPES,
        valid=_is_envelope,
        expected="the decorated envelope must be a Python function e(s, ...) whose "
        "other arguments are its parameters, named (no *args or **kwargs) and "
        "none named name, strength or schedulers",
        logger=logger,
    )


class IntegrationEnvelope:
    r"""An integration envelope: a weight on the path integral that depends on ``t``.

    The path integral becomes :math:`\int_{t_0}^{t_1} w(t)\, L(t)\, dt` with

    .. math::

       w(t) = \frac{1}{1 + \lambda\, e(s)}, \qquad
       s = 1 - \frac{|t - t_m|}{(t_1 - t_0)/2}, \qquad
       t_m = \frac{t_0 + t_1}{2},

    where :math:`t_0, t_1` are the integration bounds, :math:`\lambda` is ``strength``,
    and :math:`s` runs from 0 at the bounds to 1 at their midpoint :math:`t_m`. The
    envelope function :math:`e` is 0 at :math:`s = 0` and 1 at :math:`s = 1`, so :math:`w` is 1 at
    the bounds and :math:`1/(1 + \lambda)` at :math:`t_m`: the path's ends are weighted
    more than its middle, and scheduling ``strength`` to 0 ends with every
    ``t`` weighted evenly. This is the growing-string-like curriculum
    (a schedule that changes what the loss emphasizes during optimization)
    of Hegazy et al., 2026, `arXiv:2611.22272 <https://arxiv.org/abs/2611.22272>`__,
    Supplementary Note D; the formula for :math:`w` is popcornn's own. The
    envelope functions are those of ``ENVELOPES``:
    ``sine_envelope``, ``poly_envelope`` (``order``), ``gauss_envelope``
    and ``sine_gauss_envelope`` (``variance``), and any added with
    ``register_envelope``. See
    :ref:`Integration envelope <integration-envelope>`.

    The weight depends on :math:`t` alone, so the gradient of the weighted
    integral is :math:`\int w(t)\, \partial L/\partial\theta\, dt`. It weights
    only the path integral, not the TS losses.
    """

    def __init__(self, name, strength, schedulers=None, **parameters):
        r"""Look up the envelope function and check its settings.

        Parameters
        ----------
        name : str
            The envelope's name in ``ENVELOPES``.
        strength : float
            :math:`\lambda \geq 0`, the starting value; schedule it to 0 to end
            with an even weight. Required.
        schedulers : dict, optional
            Schedulers of ``strength`` or of the envelope's parameters,
            keyed by parameter (see :ref:`Schedulers <schedulers>`); each starts
            from the parameter's value.
        **parameters
            The envelope's parameters by name, for example ``order`` or
            ``variance``; one with a default in the envelope's function may
            be left out.

        Raises
        ------
        ValueError
            If ``name`` is unknown, a parameter is given to an envelope that
            does not use it or a required one is missing, a scheduler names
            a parameter the envelope does not use, or the starting values
            are invalid: ``strength`` below 0, or an envelope that rejects its
            parameters, returns a tensor of another shape than ``s``, or is
            not 0 at ``s = 0`` and 1 at ``s = 1``.
        TypeError
            If ``strength`` or ``name`` is missing, or a starting value is
            not a number (see
            :class:`~popcornn.optimization.ScheduledValue`).
        """
        if name not in ENVELOPES:
            raise ValueError(
                f"integration_envelope.name must be one of "
                f"{sorted(ENVELOPES)}; got {name!r}."
            )
        self.name = name
        self.function = ENVELOPES[name]
        # The envelope's parameters: its arguments after s, with defaults.
        defaults = {
            argument.name: argument.default
            for argument in list(inspect.signature(self.function).parameters.values())[
                1:
            ]
        }
        for parameter in parameters:
            if parameter not in defaults:
                raise ValueError(
                    f"The {name!r} integration envelope does not use {parameter}."
                )
        values = {
            parameter: parameters.get(parameter, default)
            for parameter, default in defaults.items()
        }
        for parameter, value in values.items():
            if value is inspect.Parameter.empty:
                raise ValueError(
                    f"The {name!r} integration envelope needs {parameter}."
                )
        schedulers = schedulers or {}
        # The scheduled parameters: strength and the envelope's own.
        self.settings = {
            parameter: ScheduledValue(value, schedulers.get(parameter))
            for parameter, value in {"strength": strength, **values}.items()
        }
        stray = set(schedulers) - set(self.settings)
        if stray:
            raise ValueError(
                f"integration_envelope.schedulers has keys {sorted(stray)}, which "
                f"are not parameters of the {name!r} envelope: {list(self.settings)}."
            )
        self._check_settings()

    def _check_settings(self) -> tuple[float, dict[str, float]]:
        """Check the current, possibly scheduled, values and return them.

        Returns
        -------
        tuple of (float, dict)
            ``strength`` and the envelope's other parameters by name.

        Raises
        ------
        ValueError
            If ``strength`` is below 0, or the envelope rejects its parameters,
            does not return a tensor of the shape of ``s``, or is not 0 at
            s = 0 and 1 at s = 1 (to 1e-10).
        """
        parameters = {name: setting.value for name, setting in self.settings.items()}
        strength = parameters.pop("strength")
        if strength < 0:
            raise ValueError(
                f"integration_envelope.strength must be >= 0; it is {strength} "
                "(scheduled values included)."
            )
        # s = 0 and s = 1, of shape [N, 1] like the s of __call__, where an
        # envelope that returns another shape would broadcast w(t) L(t) to
        # [N, N].
        s = torch.tensor([[0.0], [1.0]], dtype=torch.float64)
        ends = self.function(s, **parameters)
        if not (
            isinstance(ends, torch.Tensor)
            and ends.shape == s.shape
            and torch.allclose(ends.to(s.dtype), s, rtol=0.0, atol=1e-10)
        ):
            raise ValueError(
                f"The {self.name!r} integration envelope must return a tensor of "
                f"the shape of s, 0 at s = 0 and 1 at s = 1; at s = {s.tolist()} "
                f"with {parameters} it gives {ends!r}."
            )
        return strength, parameters

    def __call__(self, time, t_init, t_final):
        """Return the weight :math:`w(t)` at ``time`` for the bounds ``t_init`` and ``t_final``.

        Parameters
        ----------
        time : torch.Tensor
            The values of ``t``, shape ``[N, 1]``.
        t_init, t_final : float or torch.Tensor
            The integration bounds.

        Returns
        -------
        torch.Tensor
            The weights, shape ``[N, 1]``.

        Raises
        ------
        ValueError
            If ``strength`` is below 0, or the envelope rejects its
            parameters, does not return a tensor of the shape of ``s``, or is
            not 0 at ``s = 0`` and 1 at ``s = 1`` (to 1e-10).
        """
        strength, parameters = self._check_settings()
        s = 1 - (time - (t_init + t_final) / 2).abs() / ((t_final - t_init) / 2)
        # Rounding can put s slightly below 0 at a bound (the Clenshaw-Curtis
        # and Runge-Kutta methods evaluate panel ends), where s ** order is
        # NaN for a non-integer order.
        s = s.clamp(0.0, 1.0)
        return 1 / (1 + strength * self.function(s, **parameters))
