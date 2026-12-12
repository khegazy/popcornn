"""Optimization of the path: the stage optimizer, the schedulers and the initial fit.

:class:`~popcornn.optimization.PathOptimizer` optimizes a stage's path.
Schedulers change a value once per optimizer step: the learning rate, the
weight of each path loss and the parameters of the integration envelope; see
the :doc:`schedulers page </reference/schedulers>`. ``register_scheduler`` adds
your own, and the classes of this package can be imported from it, as in
``from popcornn.optimization import ScheduledValue``.
"""

from __future__ import annotations

from .initialize_path import initialize_path, randomly_initialize_path
from .optimizer import PathOptimizer
from .scheduler import (
    BUILTIN_SCHEDULERS,
    SCHEDULERS,
    Anneal,
    ScheduledValue,
    build_scheduler,
    register_scheduler,
)
