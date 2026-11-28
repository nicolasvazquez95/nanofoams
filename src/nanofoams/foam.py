"""High-level entry point: parameters in, classified atoms out."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .backends import DEFAULT_BACKEND
from .field import SOLID, GaussianRandomField, classify
from .lattice import lattice_points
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


def generate(
    params: FoamParameters, *, backend: str = DEFAULT_BACKEND, **options
) -> Foam:
    """Build the lattice, evaluate the random field and classify every atom.

    All backends give the same result up to floating-point rounding; see
    :mod:`nanofoams.backends` for their cost.
    """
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
