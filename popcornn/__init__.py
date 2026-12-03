"""popcornn: reaction-path and transition-state search with a neural-network path.

The entry point is [`Popcornn`][popcornn.popcornn.Popcornn]; see
[getting started][1-install].
"""

from __future__ import annotations

from . import optimization, paths, potentials, tools
from .popcornn import Popcornn
