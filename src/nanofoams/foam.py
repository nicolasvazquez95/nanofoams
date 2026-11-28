"""High-level entry point: parameters in, classified atoms out."""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .backends import DEFAULT_BACKEND
from .field import SOLID, GaussianRandomField, classify
from .io import lammps
from .lattice import lattice_points
from .morphology import Morphology, predict
from .params import FoamParameters

__all__ = ["Foam", "generate"]


@dataclass(frozen=True)
class Foam:
    """A generated sample: every lattice site, its field value and its phase."""

    params: FoamParameters
    field: GaussianRandomField
    positions: np.ndarray  # (n_atoms, 3)
    f: np.ndarray  # (n_atoms,)
    types: np.ndarray  # (n_atoms,) SOLID = 1, PORE = 2

    @property
    def n_atoms(self) -> int:
        return len(self.positions)

    @property
    def solid_mask(self) -> np.ndarray:
        return self.types == SOLID

    @property
    def solid_positions(self) -> np.ndarray:
        """Positions of the solid atoms only (what is simulated in MD)."""
        return self.positions[self.solid_mask]

    @property
    def measured_solid_fraction(self) -> float:
        return float(self.solid_mask.mean())

    @property
    def morphology(self) -> Morphology:
        """Analytical predictions for these parameters (see :mod:`morphology`)."""
        return predict(self.params)

    def write_lammps_data(
        self,
        path: str | os.PathLike,
        *,
        solid_only: bool = True,
        masses: Sequence[float] | None = None,
        precision: int = 6,
    ) -> None:
        """LAMMPS ``read_data`` file. By default only the solid atoms, as type 1.

        With ``solid_only=False`` every site is written with type 1 (solid) or
        2 (pore); ``masses`` then needs two entries.
        """
        p = self.params
        if solid_only:
            positions, types = self.solid_positions, None
        else:
            positions, types = self.positions, self.types
        lammps.write_data(
            path,
            positions,
            p.box_length,
            types=types,
            masses=masses,
            comment=_describe(p),
            precision=precision,
        )

    def write_lammps_dump(
        self, path: str | os.PathLike, *, solid_only: bool = False, precision: int = 6
    ) -> None:
        """Legacy-style dump (``id type x y z f``); all atoms by default."""
        mask = self.solid_mask if solid_only else slice(None)
        lammps.write_dump(
            path,
            self.positions[mask],
            self.params.box_length,
            types=self.types[mask],
            f=self.f[mask],
            precision=precision,
        )


def _describe(p: FoamParameters) -> str:
    return (
        f"{p.lattice} a0={p.lattice_parameter!r} cells={p.cells} "
        f"phi={p.solid_fraction!r} H2={p.h2} N={p.effective_n_waves} seed={p.seed}"
    )


def generate(
    params: FoamParameters | None = None,
    *,
    backend: str = DEFAULT_BACKEND,
    backend_options: dict | None = None,
    **kwargs,
) -> Foam:
    """Build the lattice, evaluate the random field and classify every atom.

    Pass either a :class:`FoamParameters` or its fields as keyword arguments::

        foam = generate(lattice="bcc", lattice_parameter=3.303, cells=100,
                        solid_fraction=0.3, h2=54, seed=42)

    With ``ligament_diameter=...`` instead of ``h2``, H^2 is chosen as in
    :meth:`FoamParameters.from_ligament_diameter`.

    All backends give the same result up to floating-point rounding; see
    :mod:`nanofoams.backends` for their cost. ``backend_options`` are passed
    to the backend (e.g. ``{"batch_size": 4096}``).
    """
    if params is None:
        if "ligament_diameter" in kwargs:
            params = FoamParameters.from_ligament_diameter(
                kwargs.pop("ligament_diameter"), **kwargs
            )
        else:
            params = FoamParameters(**kwargs)
    elif kwargs:
        raise TypeError("give either params or keyword arguments, not both")
    options = backend_options or {}

    field = GaussianRandomField.from_parameters(params)
    positions = lattice_points(params.lattice, params.lattice_parameter, params.cells)
    f = field.on_lattice(
        params.lattice,
        params.lattice_parameter,
        params.cells,
        backend=backend,
        **options,
    )
    return Foam(
        params=params,
        field=field,
        positions=positions,
        f=f,
        types=classify(f, params.xi),
    )
