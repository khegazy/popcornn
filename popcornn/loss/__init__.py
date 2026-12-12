"""Losses: the path losses whose integral along the path is a stage's loss, and the TS losses.

A path loss is a quantity evaluated at each point of the path, such as the
force projected on the path's direction (``pvre``); the path integrator
integrates the weighted sum of the ones a stage names. They are found by name
in ``LOSSES`` and listed on the :doc:`losses page </reference/losses>`;
:func:`~popcornn.loss.register_loss` adds your own. :func:`~popcornn.loss.build_loss_terms`
and :func:`~popcornn.loss.evaluate_loss_sum` turn names into weighted terms and
evaluate their sum, and ``TSTimeLoss`` and ``TSRegionLoss`` are the losses
added at the transition state. The losses need no optional packages, so
importing this package imports them all, and they can be imported from it, as
in ``from popcornn.loss import pVRE``.
"""

from __future__ import annotations

from .base_loss import BUILTIN_LOSSES, LOSSES, PathLoss, register_loss
from .energy import Energy
from .force import ForceMagnitude
from .geodesic import Geodesic
from .pvre import pVRE, pVREHuber, pVREMag, pVREPseudoHuber, pVRESquared
from .terms import (
    LOSS_VARIABLES,
    LossTerm,
    TSLossResult,
    build_loss_terms,
    evaluate_loss_sum,
)
from .ts_region import TSRegionLoss
from .ts_time import TSTimeLoss
from .vre import VRE, VREError

# Every loss has registered itself by now, so the built-in names are those of LOSSES.
BUILTIN_LOSSES.update(
    {name: f"{loss.__module__}.{loss.__qualname__}" for name, loss in LOSSES.items()}
)
