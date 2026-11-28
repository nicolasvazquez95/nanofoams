"""Reference backend: the thesis algorithm, evaluated term by term.

    f(x) = sqrt(2/N) * sum_{d, k} cos(q_d . x + phi_{d,k})

Cost is O(n_atoms * N). It is slow, but it is the literal formula, so the faster
backends are tested against it.
"""

from __future__ import annotations

import numpy as np

#: Rough memory budget of the temporary (batch, n_dir, waves) array, in bytes.
_BATCH_BYTES = 64 * 2**20


def evaluate(
    points: np.ndarray,
    wavevectors: np.ndarray,
    phases: np.ndarray,
    *,
    batch_size: int | None = None,
) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64)
    n_waves = phases.size
    if batch_size is None:
        batch_size = max(1, _BATCH_BYTES // (8 * n_waves))

    out = np.empty(len(points), dtype=np.float64)
    for start in range(0, len(points), batch_size):
        stop = start + batch_size
        dot = points[start:stop] @ wavevectors.T  # (batch, n_dir)
        out[start:stop] = np.cos(dot[:, :, None] + phases[None]).sum(axis=(1, 2))
    out *= np.sqrt(2.0 / n_waves)
    return out
