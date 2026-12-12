"""popcornn: reaction-path and transition-state search with a neural-network path.

The entry point is :class:`~popcornn.Popcornn`; see
:doc:`/getting_started/index`. For ASE users, :func:`~popcornn.find_ts`
takes the reactant and the product with a calculator attached and returns
the TS with that calculator attached, running the stages of
:func:`~popcornn.default_stages`.
"""

from __future__ import annotations

from . import integrator, loss, optimization, paths, potentials, tools
from .popcornn import Popcornn
from .recipe import default_stages, find_ts
