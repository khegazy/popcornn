"""Periodic cells: ``wrap_positions``, compared with ``ase.geometry.wrap_positions``."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from ase.geometry import wrap_positions as ase_wrap_positions

from popcornn.tools import wrap_positions

DTYPE = torch.float64
# Limit for float64 rounding, in Å. Measured worst on CPU (2026-12-07):
# 1.8e-15 Å.
TOL = 1e-10


@pytest.mark.parametrize("pbc", [[True, True, True], [True, False, True]])
@pytest.mark.parametrize("center", [0.0, 0.25, 0.5, 1.0, (0.0, 0.25, 1.0)])
def test_wrap_positions_matches_ase(center, pbc):
    """X.1: the fractional range is ``[center - 0.5, center + 0.5)``, as in ASE, and the output is a periodic copy of the input.

    Before the fix the range was ``[0.5 - center, 1.5 - center)``, and for a
    center that is not a multiple of 0.5 the output was not a periodic copy.
    """
    cell = np.array([[6.0, 0.0, 0.0], [4.5, 5.0, 0.0], [1.0, 1.0, 7.0]])
    positions = np.random.default_rng(2).uniform(-20, 20, (50, 3))
    wrapped = wrap_positions(
        torch.tensor(positions, dtype=DTYPE),
        torch.tensor(cell, dtype=DTYPE),
        torch.tensor(pbc),
        center=torch.tensor(center, dtype=DTYPE)
        if isinstance(center, tuple)
        else center,
    ).numpy()
    reference = ase_wrap_positions(
        positions, cell, pbc, center=np.broadcast_to(center, 3), eps=0
    )
    np.testing.assert_allclose(wrapped, reference, rtol=0, atol=TOL)
    shift = (wrapped - positions) @ np.linalg.inv(cell)
    np.testing.assert_allclose(shift, np.round(shift), rtol=0, atol=TOL)
    np.testing.assert_allclose(shift[:, ~np.array(pbc)], 0, rtol=0, atol=TOL)
