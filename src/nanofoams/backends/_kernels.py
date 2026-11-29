"""Array-library-agnostic kernels shared by the NumPy and CuPy backends.

Every function takes ``xp`` (``numpy`` or ``cupy``) so the same code runs on CPU
and GPU, and the GPU path is exercised by the CPU test-suite.

Phase collapse
--------------
All waves sharing a direction ``q_d`` add up to a single wave::

    sum_k cos(q_d.x + phi_dk) = Re[ C_d e^{i q_d.x} ],   C_d = sum_k e^{i phi_dk}

so ``f(x) = Re sum_d A_d e^{i q_d.x}`` with ``A_d = sqrt(2/N) C_d``. This is an
exact identity, and the cost drops from O(atoms * N) to O(atoms * n_dir).

FFT on a lattice
----------------
With period ``p`` unit cells, a sublattice site is ``x = a0 (n + b)`` with an
integer ``n`` and basis offset ``b``, and ``q_d.x = 2 pi d.(n + b) / p``. Hence::

    f(n) = Re sum_d [A_d e^{2 pi i d.b / p}] e^{2 pi i (d mod p).n / p}

which is ``p^3`` times an inverse 3-D DFT of a ``p^3`` grid of coefficients. It is
exact for any ``p``: directions that alias onto the same grid index just add up.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

#: Memory budget for temporaries of point-wise evaluation, in bytes.
BATCH_BYTES = 64 * 2**20


def collapse(phases: Any, xp: Any = np) -> Any:
    """Complex amplitudes ``A_d = sqrt(2/N) sum_k exp(i phi_dk)``, shape (n_dir,)."""
    phases = xp.asarray(phases, dtype=xp.float64)
    return math.sqrt(2.0 / phases.size) * xp.exp(1j * phases).sum(axis=1)


def evaluate_points(
    points: Any,
    wavevectors: Any,
    amplitudes: Any,
    *,
    xp: Any = np,
    batch_size: int | None = None,
) -> Any:
    """``f(x) = sum_d |A_d| cos(q_d.x + arg A_d)`` at arbitrary points."""
    points = xp.asarray(points, dtype=xp.float64)
    q = xp.asarray(wavevectors, dtype=xp.float64)
    amp = xp.abs(amplitudes)
    ang = xp.angle(amplitudes)
    if batch_size is None:
        batch_size = max(1, BATCH_BYTES // (8 * len(q)))

    out = xp.empty(len(points), dtype=xp.float64)
    for start in range(0, len(points), batch_size):
        stop = start + batch_size
        dot = points[start:stop] @ q.T  # (batch, n_dir)
        out[start:stop] = (amp * xp.cos(dot + ang)).sum(axis=1)
    return out


def evaluate_lattice(
    directions: Any,
    amplitudes: Any,
    basis: np.ndarray,
    period_cells: int,
    cells: int,
    *,
    xp: Any = np,
) -> Any:
    """Field on every site of a ``cells^3`` block, legacy atom order.

    Requires ``cells % period_cells == 0``. Peak memory is about
    ``period_cells^3 * 16`` bytes per sublattice plus the output.
    """
    if cells % period_cells:
        raise ValueError("cells must be a multiple of period_cells")
    p = period_cells
    d = xp.asarray(directions, dtype=xp.int64)
    a = xp.asarray(amplitudes, dtype=xp.complex128)
    idx = tuple((d % p).T)  # grid index of each direction
    reps = cells // p

    blocks = []
    for b in np.asarray(basis, dtype=np.float64):
        shift = xp.exp(2j * math.pi * (d @ xp.asarray(b)) / p)
        grid = xp.zeros((p, p, p), dtype=xp.complex128)
        _scatter_add(grid, idx, a * shift, xp)
        f = xp.fft.ifftn(grid).real * p**3
        if reps > 1:
            f = xp.tile(f, (reps, reps, reps))
        blocks.append(f.ravel())
    return xp.concatenate(blocks)


def _scatter_add(grid: Any, idx: tuple, values: Any, xp: Any) -> None:
    if xp is np:
        np.add.at(grid, idx, values)
        return
    # CuPy: add.at only supports real dtypes, so do real/imag separately.
    # (cupyx.scatter_add, used before, is deprecated since CuPy 14.)
    re = xp.zeros(grid.shape, dtype=xp.float64)
    im = xp.zeros(grid.shape, dtype=xp.float64)
    xp.add.at(re, idx, values.real)
    xp.add.at(im, idx, values.imag)
    grid += re + 1j * im
