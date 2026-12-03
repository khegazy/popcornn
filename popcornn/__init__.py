"""popcornn: reaction-path and transition-state search with a neural-network path.

The entry point is :class:`~popcornn.Popcornn`; see
:doc:`/getting_started/index`.
"""

from __future__ import annotations

from . import optimization, paths, potentials, tools
from .popcornn import Popcornn
