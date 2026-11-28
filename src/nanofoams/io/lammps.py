"""LAMMPS file formats.

* **data file** (``read_data``): the input for an MD simulation. By default only
  the solid atoms are written, as a single atom type.
* **dump file** (``ITEM:`` format): what the legacy scripts wrote, with every
  atom, its phase as the type and the field value ``f``. OVITO reads it directly.

Both assume an orthogonal box ``[0, L)^3`` with periodic boundaries.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from .._version import __version__

__all__ = ["read_data", "read_dump", "write_data", "write_dump"]

PathLike = str | os.PathLike


def write_data(
    path: PathLike,
    positions: np.ndarray,
    box_length: float,
    *,
    types: np.ndarray | None = None,
    masses: Sequence[float] | None = None,
    comment: str = "",
    precision: int = 6,
) -> None:
    """Write a LAMMPS data file with ``atom_style atomic``.

    Args:
        types: Per-atom types (1-based). Defaults to all ``1``.
        masses: Optional mass per type, written in a ``Masses`` section.
    """
    positions = np.asarray(positions, dtype=np.float64)
    n = len(positions)
    types = np.ones(n, dtype=np.int64) if types is None else np.asarray(types)
    if types.shape != (n,):
        raise ValueError("types must have one entry per atom")
    n_types = int(types.max()) if n else 1
    if masses is not None and len(masses) != n_types:
        raise ValueError(f"expected {n_types} masses, got {len(masses)}")

    header = [
        f"LAMMPS data file written by nanofoams {__version__}"
        + (f" | {comment}" if comment else ""),
        "",
        f"{n} atoms",
        f"{n_types} atom types",
        "",
        *(f"0.0 {box_length!r} {ax}lo {ax}hi" for ax in "xyz"),
        "",
    ]
    if masses is not None:
        header += ["Masses", "", *(f"{i} {m!r}" for i, m in enumerate(masses, 1)), ""]
    header += ["Atoms # atomic", ""]

    table = np.column_stack([np.arange(1, n + 1), types, positions])
    fmt = ["%d", "%d"] + [f"%.{precision}f"] * 3
    with open(path, "w", newline="\n") as fh:
        fh.write("\n".join(header) + "\n")
        np.savetxt(fh, table, fmt=fmt)


def write_dump(
    path: PathLike,
    positions: np.ndarray,
    box_length: float,
    *,
    types: np.ndarray,
    f: np.ndarray | None = None,
    timestep: int = 0,
    precision: int = 6,
) -> None:
    """Write a LAMMPS text dump (``id type x y z [f]``), legacy-compatible."""
    positions = np.asarray(positions, dtype=np.float64)
    n = len(positions)
    columns = ["id", "type", "x", "y", "z"]
    data = [np.arange(1, n + 1), np.asarray(types), positions]
    fmt = ["%d", "%d"] + [f"%.{precision}f"] * 3
    if f is not None:
        columns.append("f")
        data.append(np.asarray(f))
        fmt.append(f"%.{precision + 2}g")

    header = (
        f"ITEM: TIMESTEP\n{timestep}\n"
        f"ITEM: NUMBER OF ATOMS\n{n}\n"
        "ITEM: BOX BOUNDS pp pp pp\n"
        + f"0.0 {box_length!r}\n" * 3
        + "ITEM: ATOMS "
        + " ".join(columns)
        + "\n"
    )
    with open(path, "w", newline="\n") as fh:
        fh.write(header)
        np.savetxt(fh, np.column_stack(data), fmt=fmt)


def read_dump(path: PathLike) -> dict[str, np.ndarray | float]:
    """Read a single-frame text dump written by :func:`write_dump` or the
    legacy scripts. Returns the columns by name plus ``box_length``."""
    lines = Path(path).read_text().splitlines()
    n = int(lines[3])
    lo, hi = map(float, lines[5].split())
    columns = lines[8].split()[2:]
    table = np.loadtxt(lines[9 : 9 + n], ndmin=2)
    out: dict[str, np.ndarray | float] = {"box_length": hi - lo}
    for i, name in enumerate(columns):
        out[name] = (
            table[:, i].astype(np.int64) if name in ("id", "type") else table[:, i]
        )
    return out


def read_data(path: PathLike) -> dict[str, np.ndarray | float | int]:
    """Minimal reader for data files written by :func:`write_data`."""
    lines = Path(path).read_text().splitlines()
    n = int(next(ln for ln in lines if ln.endswith(" atoms")).split()[0])
    n_types = int(next(ln for ln in lines if ln.endswith("atom types")).split()[0])
    xlo, xhi = map(
        float, next(ln for ln in lines if ln.endswith("xlo xhi")).split()[:2]
    )
    start = next(i for i, ln in enumerate(lines) if ln.startswith("Atoms")) + 2
    table = np.loadtxt(lines[start : start + n], ndmin=2)
    return {
        "n_types": n_types,
        "box_length": xhi - xlo,
        "id": table[:, 0].astype(np.int64),
        "type": table[:, 1].astype(np.int64),
        "positions": table[:, 2:5],
    }
