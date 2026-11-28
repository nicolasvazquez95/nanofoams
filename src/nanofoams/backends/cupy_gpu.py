"""GPU backend (CuPy). Install with ``pip install nanofoams[gpu]``.

It runs the same kernels as the CPU backends (phase collapse at arbitrary
points, inverse FFT on a lattice) and returns NumPy arrays on the host.

Note: the shared kernels are tested on CPU in CI; this module itself is only
exercised where a CUDA device and CuPy are available.
"""

from __future__ import annotations

import numpy as np

from . import _kernels

__all__ = ["evaluate", "evaluate_lattice"]


def _cupy():
    try:
        import cupy
    except ImportError as exc:  # pragma: no cover - depends on the machine
        raise ImportError(
            "the 'cupy' backend needs CuPy and a CUDA GPU: "
            "pip install 'nanofoams[gpu]' (or a cupy-cudaXXx wheel)"
        ) from exc
    return cupy


def evaluate(
    points: np.ndarray,
    wavevectors: np.ndarray,
    phases: np.ndarray,
    *,
    batch_size: int | None = None,
) -> np.ndarray:
    cp = _cupy()
    amplitudes = _kernels.collapse(phases, xp=cp)
    out = _kernels.evaluate_points(
        points, wavevectors, amplitudes, xp=cp, batch_size=batch_size
    )
    return cp.asnumpy(out)


def evaluate_lattice(
    directions: np.ndarray,
    phases: np.ndarray,
    basis: np.ndarray,
    period_cells: int,
    cells: int,
) -> np.ndarray:
    cp = _cupy()
    amplitudes = _kernels.collapse(phases, xp=cp)
    out = _kernels.evaluate_lattice(
        directions, amplitudes, basis, period_cells, cells, xp=cp
    )
    return cp.asnumpy(out)
