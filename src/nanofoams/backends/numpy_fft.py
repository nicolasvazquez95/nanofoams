"""CPU backend: exact evaluation on a lattice by inverse FFT (see ``_kernels``).

On a lattice it costs O(p^3 log p) per sublattice, with ``p`` the field period
in unit cells. At arbitrary points it falls back to the phase-collapse kernel.
"""

from __future__ import annotations

import numpy as np

from . import _kernels
from .numpy_collapsed import evaluate

__all__ = ["evaluate", "evaluate_lattice"]


def evaluate_lattice(
    directions: np.ndarray,
    phases: np.ndarray,
    basis: np.ndarray,
    period_cells: int,
    cells: int,
) -> np.ndarray:
    amplitudes = _kernels.collapse(phases)
    return _kernels.evaluate_lattice(directions, amplitudes, basis, period_cells, cells)
