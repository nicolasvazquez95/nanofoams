"""CPU backend using the exact phase-collapse identity (see ``_kernels``).

Works at arbitrary points; cost O(atoms * n_directions).
"""

from __future__ import annotations

import numpy as np

from . import _kernels


def evaluate(
    points: np.ndarray,
    wavevectors: np.ndarray,
    phases: np.ndarray,
    *,
    batch_size: int | None = None,
) -> np.ndarray:
    amplitudes = _kernels.collapse(phases)
    return _kernels.evaluate_points(
        points, wavevectors, amplitudes, batch_size=batch_size
    )
