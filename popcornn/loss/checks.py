"""The input checks of the losses, which raise and return None otherwise.

Each function holds a check that would otherwise sit in the middle of the
function it protects; the callers import this module and call
``checks.<name>``.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from popcornn.path import BasePath

    from .base_loss import BaseLoss


def scale_count(names: list, scales: list) -> None:
    """Check that there is one scale per path loss name.

    Parameters
    ----------
    names, scales : list
        The loss names and their scales.

    Raises
    ------
    ValueError
        If their lengths differ.
    """
    if len(names) != len(scales):
        raise ValueError(
            f"Number of path loss names ({len(names)}) does not match "
            f"number of scales ({len(scales)})."
        )


def loss_keys(place: str, keys: set[str], names: list) -> None:
    """Check that every key of ``kwargs`` or ``schedulers`` is a path loss name.

    Parameters
    ----------
    place : str
        Where the keys were given, named in the message.
    keys : set of str
        The lower-cased keys.
    names : list
        The path loss names.

    Raises
    ------
    ValueError
        If a key, compared without regard to case, is not one of ``names``.
    """
    stray = keys - {str(name).lower() for name in names}
    if stray:
        raise ValueError(
            f"{place} has keys that are not in the loss names: {sorted(stray)}; "
            f"the names are {list(names)}. Each key must be one of the names."
        )


def requires(name: str, loss: BaseLoss, available: tuple[str, ...]) -> None:
    """Check that a loss's ``requires`` is a tuple of variables that are available.

    This checks the instance's ``requires``, which its constructor may set:
    it is the one ``evaluate_loss_sum`` reads.

    Parameters
    ----------
    name : str
        The loss's name.
    loss : BaseLoss
        The loss instance.
    available : tuple of str
        The variables that can be required here.

    Raises
    ------
    ValueError
        If ``loss.requires`` is a string, or names a variable that is not in
        ``available``.
    """
    # A common slip is requires = ("positions"), which is a string, not a tuple.
    if isinstance(loss.requires, str):
        raise ValueError(
            f"Path loss {name!r}: requires must be a tuple of variable names, "
            f"such as ({loss.requires!r},); got a string."
        )
    for variable in loss.requires:
        if variable not in available:
            raise ValueError(
                f"Path loss {name!r} requires {variable!r}, which is not "
                f"available here. The variables available here are "
                f"{list(available)}; 'The variables' in the user guide's "
                "'Extending popcornn' page says where each is available."
            )


def potential_graph(
    path: BasePath,
    term_name: str,
    loss: BaseLoss,
    variables: dict[str, torch.Tensor],
    positions: torch.Tensor | None,
    differentiated: bool,
    potential_variables: tuple[str, ...],
) -> None:
    """Check that each potential output a loss reads carries the graph to the positions.

    Otherwise the loss would move the path along a wrong gradient. It is
    checked where a loss reads the output, and not where the potential
    returns it, since the forces are also computed for the TS search, which
    does not differentiate through them.

    Parameters
    ----------
    path : BasePath
        The path, whose potential produced the outputs and is named in the
        message. It may be None when nothing is checked.
    term_name : str
        The name of the loss term.
    loss : BaseLoss
        The loss, whose ``requires`` are checked.
    variables : dict of str to torch.Tensor
        The path quantities, by name.
    positions : torch.Tensor or None
        ``variables["positions"]``.
    differentiated : bool
        Whether the loss's gradient is taken; nothing is checked if not.
    potential_variables : tuple of str
        The names of the variables that come from the potential.

    Raises
    ------
    ValueError
        If a required potential output does not require gradients.
    """
    for name in loss.requires:
        if (
            not differentiated
            or positions is None
            or not positions.requires_grad
            or name not in potential_variables
            or variables[name].requires_grad
        ):
            continue
        # Forces of an energy that is linear in the positions are constant,
        # so they carry no graph and are right as they are
        # (forces_decomposed follow energies_decomposed).
        energies = variables.get(name.replace("forces", "energies"))
        if (
            name.startswith("forces")
            and energies is not None
            and energies.requires_grad
        ):
            try:
                gradient = torch.autograd.grad(
                    energies.sum(), positions, create_graph=True
                )[0]
            except torch.OutOfMemoryError:
                raise
            except RuntimeError:
                pass  # the potential freed the graph (create_graph=False)
            else:
                if not gradient.requires_grad:
                    continue
        raise ValueError(
            f"Potential {type(path.potential).__name__} returned {name} that do "
            f"not require gradients, but path loss {term_name!r} uses them, so "
            f"the {name} must be differentiable functions of the positions: no "
            ".detach(), .item() or numpy, and calculate_conservative_forces "
            "with create_graph=True (the default). Otherwise the loss would "
            "move the path along a wrong gradient."
        )


def attached_value(
    term_name: str,
    loss: BaseLoss,
    value: torch.Tensor,
    inputs: dict[str, torch.Tensor],
    differentiated: bool,
) -> None:
    """Check that a loss's output is attached to the autograd graph when its inputs are.

    Parameters
    ----------
    term_name : str
        The name of the loss term.
    loss : BaseLoss
        The loss, named in the message by its class.
    value : torch.Tensor
        What ``loss.evaluate`` returned.
    inputs : dict of str to torch.Tensor
        The variables passed to ``evaluate``.
    differentiated : bool
        Whether the loss's gradient is taken; nothing is checked if not.

    Raises
    ------
    ValueError
        If the inputs carry a graph and the output does not: the loss cut it.
    """
    if (
        differentiated
        and not value.requires_grad
        and any(v.requires_grad for v in inputs.values())
    ):
        raise ValueError(
            f"Path loss {term_name!r} ({type(loss).__name__}) returned a tensor "
            "that is not attached to the autograd graph, so its gradient cannot "
            "move the path. Compute the value from the entries of `variables` "
            "with torch operations only: no .detach(), .item(), torch.no_grad "
            "or numpy."
        )


def value_shape(term_name: str, value: torch.Tensor, expected: tuple[int, int]) -> None:
    """Check that a loss returned one value per time.

    Parameters
    ----------
    term_name : str
        The name of the loss term.
    value : torch.Tensor
        What the loss returned.
    expected : tuple of int
        The required shape, ``(N, 1)``.

    Raises
    ------
    ValueError
        If ``value`` has another shape.
    """
    if tuple(value.shape) != expected:
        raise ValueError(
            f"Path loss {term_name!r} returned shape {tuple(value.shape)}; "
            f"path losses must return shape {expected} here, one value per time."
        )


def used_parameters(
    path: BasePath,
    params: list[torch.nn.Parameter],
    grads: tuple[torch.Tensor | None, ...],
) -> None:
    """Check that the loss depends on every trainable parameter of the path.

    Torch's own error for a parameter that the loss does not depend on names
    none, so the gradients are asked for with ``allow_unused=True`` and the
    missing ones are named here.

    Parameters
    ----------
    path : BasePath
        The path, whose parameters are named in the message.
    params : list of torch.nn.Parameter
        The parameters the gradients were taken with respect to.
    grads : tuple of torch.Tensor or None
        The gradients, None for a parameter the loss does not depend on.

    Raises
    ------
    ValueError
        If any gradient is None.
    """
    unused = [g is None for g in grads]
    if any(unused):
        names = {id(p): name for name, p in path.named_parameters()}
        raise ValueError(
            f"Path {type(path).__name__}: the loss does not depend on the "
            f"parameter(s) {[names[id(p)] for p, u in zip(params, unused, strict=True) if u]}, "
            "so they get no gradient. get_positions must use every parameter "
            "the path defines (remove one that it does not use, or set "
            "requires_grad=False)."
        )


def ts_region_window(window: object, windows: dict[str, tuple[str, str]]) -> None:
    """Check that the window of the TS region loss is one of the allowed forms with a valid value.

    Parameters
    ----------
    window : object
        The ``window`` argument, for example ``{"name": "fixed", "half_width": 0.1}``.
    windows : dict of str to tuple of str
        Each window name with its one parameter and the words for the values
        that parameter may take (``TSRegionLoss._WINDOWS``).

    Raises
    ------
    ValueError
        If ``window`` is not a dict with a known name and exactly that
        window's parameter, or the parameter's value is not valid.
    """
    forms = ", ".join(
        f"{{'name': {name!r}, {parameter!r}: {values}}}"
        for name, (parameter, values) in windows.items()
    )
    if (
        not isinstance(window, dict)
        or not isinstance(window.get("name"), str)
        or window["name"] not in windows
        or set(window) != {"name", windows[window["name"]][0]}
    ):
        raise ValueError(
            f"ts_region_loss.window must be one of {forms}; got {window!r}."
        )
    parameter, values = windows[window["name"]]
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


def increasing_bounds(window: dict, t_i: torch.Tensor, t_f: torch.Tensor) -> None:
    """Check that the bounds of the TS region window are increasing.

    Parameters
    ----------
    window : dict
        The window, named in the message.
    t_i, t_f : torch.Tensor
        The lower and upper bounds, 0-d.

    Raises
    ------
    ValueError
        If ``t_i`` is not less than ``t_f``.
    """
    if not bool(t_i < t_f):
        raise ValueError(
            f"The TS region window {window!r} gave the bounds "
            f"[{float(t_i)}, {float(t_f)}], which are not increasing."
        )
