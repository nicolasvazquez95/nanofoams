"""Cubic Bravais lattices filling a cubic box.

Atoms are ordered as in the legacy code, so outputs are directly comparable:
first the simple-cubic sublattice (``ij`` indexing, raveled), then each
additional basis sublattice in turn.
"""

from __future__ import annotations

from typing import Literal

import numpy as np

__all__ = ["BASES", "LatticeKind", "atoms_per_cell", "lattice_points"]

LatticeKind = Literal["sc", "bcc", "fcc"]

#: Basis vectors in units of the lattice parameter, in legacy order.
BASES: dict[str, np.ndarray] = {
    "sc": np.array([[0.0, 0.0, 0.0]]),
    "bcc": np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]]),
    "fcc": np.array(
        [[0.0, 0.0, 0.0], [0.5, 0.5, 0.0], [0.5, 0.0, 0.5], [0.0, 0.5, 0.5]]
    ),
}


def atoms_per_cell(kind: LatticeKind) -> int:
    return len(_basis(kind))


def lattice_points(
    kind: LatticeKind, lattice_parameter: float, cells: int
) -> np.ndarray:
    """Positions of a ``cells^3`` block of unit cells, shape ``(n_atoms, 3)``.

    All coordinates lie in ``[0, cells * lattice_parameter)``, so the block tiles
    the periodic box without overlaps or gaps.
    """
    basis = _basis(kind)
    if not (isinstance(cells, (int, np.integer)) and cells >= 1):
        raise ValueError(f"cells must be a positive integer, got {cells!r}")
    if not lattice_parameter > 0:
        raise ValueError(f"lattice_parameter must be positive, got {lattice_parameter}")

    r = np.arange(cells, dtype=np.float64)
    x, y, z = np.meshgrid(r, r, r, indexing="ij")
    sc = np.stack([x.ravel(), y.ravel(), z.ravel()], axis=1)
    return lattice_parameter * np.concatenate([sc + b for b in basis], axis=0)


def _basis(kind: str) -> np.ndarray:
    try:
        return BASES[kind]
    except KeyError:
        raise ValueError(
            f"unknown lattice {kind!r}; expected one of {sorted(BASES)}"
        ) from None
