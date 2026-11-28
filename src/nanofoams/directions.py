"""Wave-vector directions for periodic structures.

A periodic field with period ``a`` along each axis only admits wave vectors
``q = 2*pi/a * (h, k, l)`` with integer Miller indices. Fixing ``|q| = q0`` means
fixing ``H^2 = h^2 + k^2 + l^2`` (Soyarslan et al. 2018, Sec. 2.2).

Because ``cos(q.x + phi)`` and ``cos(-q.x - phi)`` are identical and the phases
are uniform, ``q`` and ``-q`` are redundant. Only one vector of each ``{q, -q}``
pair is kept: the one whose first non-zero component is positive. This choice is
deterministic, unlike the legacy generator, which picked the signs at random.
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

__all__ = ["is_representable", "miller_indices", "n_directions", "valid_h2"]


@lru_cache(maxsize=256)
def _miller_indices(h2: int) -> np.ndarray:
    m = math.isqrt(h2)
    r = np.arange(-m, m + 1)
    h, k, l = np.meshgrid(r, r, r, indexing="ij")  # noqa: E741
    v = np.stack([h.ravel(), k.ravel(), l.ravel()], axis=1)
    v = v[(v**2).sum(axis=1) == h2]
    # First non-zero component positive -> one representative per {q, -q}.
    first = v[np.arange(len(v)), (v != 0).argmax(axis=1)]
    v = v[first > 0]
    v.setflags(write=False)
    return v


def miller_indices(h2: int) -> np.ndarray:
    """All integer vectors with ``h^2 + k^2 + l^2 == h2``, one per ``{q, -q}`` pair.

    Returns a read-only ``(n_directions, 3)`` int array in a fixed order.

    Raises:
        ValueError: if ``h2`` is not a positive integer or is not a sum of three
            squares (``h2 = 4^a (8b + 7)``, Legendre's three-square theorem).
    """
    h2 = _check_h2(h2)
    v = _miller_indices(h2)
    if len(v) == 0:
        raise ValueError(
            f"H^2 = {h2} is not a sum of three squares; no periodic directions exist."
        )
    return v


def n_directions(h2: int) -> int:
    """Number of independent directions for ``h2`` (0 if none exist)."""
    return len(_miller_indices(_check_h2(h2)))


def is_representable(h2: int) -> bool:
    """True if ``h2`` is a sum of three squares (Legendre's theorem)."""
    h2 = _check_h2(h2)
    while h2 % 4 == 0:
        h2 //= 4
    return h2 % 8 != 7


def valid_h2(h2_max: int, min_directions: int = 1) -> np.ndarray:
    """All ``H^2`` in ``[1, h2_max]`` with at least ``min_directions`` directions.

    This replaces the legacy ``H2_database.txt`` file.
    """
    return np.array(
        [
            h2
            for h2 in range(1, h2_max + 1)
            if is_representable(h2) and n_directions(h2) >= min_directions
        ],
        dtype=np.int64,
    )


def _check_h2(h2: int) -> int:
    if isinstance(h2, bool) or not isinstance(h2, (int, np.integer)) or h2 < 1:
        raise ValueError(f"H^2 must be a positive integer, got {h2!r}")
    return int(h2)
