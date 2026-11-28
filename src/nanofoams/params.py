"""Validated input parameters for a foam (replaces the legacy positional ``.txt``)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.special import erfinv

from .directions import is_representable, n_directions, valid_h2
from .lattice import BASES, LatticeKind

__all__ = ["FoamParameters", "ligament_diameter", "suggest_h2"]

#: Linear fit of the mean ligament diameter, L = (a / H) (0.53 phi + 0.41)
#: (Soyarslan et al. 2018).
_L_SLOPE, _L_INTERCEPT = 0.53, 0.41


def ligament_diameter(period: float, h2: int, solid_fraction: float) -> float:
    """Mean ligament diameter predicted by the Soyarslan fit."""
    return period / math.sqrt(h2) * (_L_SLOPE * solid_fraction + _L_INTERCEPT)


def suggest_h2(
    ligament_diameter: float,
    period: float,
    solid_fraction: float,
    *,
    min_directions: int = 48,
    h2_max: int | None = None,
) -> int:
    """H^2 whose predicted ligament diameter is closest to the requested one.

    Candidates are restricted to H^2 with at least ``min_directions`` directions
    (fewer directions give visibly anisotropic structures; see thesis Sec. 4.4).
    The legacy code used ``min_directions=48`` and ``h2_max=500``.
    """
    if not ligament_diameter > 0:
        raise ValueError("ligament_diameter must be positive")
    target = (
        period / ligament_diameter * (_L_SLOPE * solid_fraction + _L_INTERCEPT)
    ) ** 2
    if h2_max is None:
        h2_max = max(500, 2 * math.ceil(target))
    candidates = valid_h2(h2_max, min_directions)
    if len(candidates) == 0:
        raise ValueError(f"no H^2 <= {h2_max} has at least {min_directions} directions")
    return int(candidates[np.argmin(np.abs(candidates - target))])


@dataclass(frozen=True)
class FoamParameters:
    """Everything needed to generate one foam, reproducibly.

    The simulation box is a cube of ``cells`` unit cells per side. The random
    field is periodic with period ``period_cells`` unit cells (by default the whole
    box), which must divide ``cells`` so the box itself is periodic.

    Args:
        lattice: Crystal lattice, ``"sc"``, ``"bcc"`` or ``"fcc"``.
        lattice_parameter: Lattice constant (any length unit, used consistently).
        cells: Unit cells per box side.
        solid_fraction: Target solid volume fraction ``phi_B`` in ``(0, 1)``.
        h2: Squared norm ``H^2 = h^2 + k^2 + l^2`` of the Miller indices of the
            wave vectors; sets the length scale (``q0 = 2 pi H / period``).
        n_waves: Requested number of waves ``N``. It is rounded down to a
            multiple of the number of directions (as in the legacy code).
        seed: Seed for the random phases. If ``None``, a fresh seed is drawn and
            stored, so the result can always be reproduced from the parameters.
        period_cells: Period of the field in unit cells (default: ``cells``).
    """

    lattice: LatticeKind
    lattice_parameter: float
    cells: int
    solid_fraction: float
    h2: int
    n_waves: int = 10_000
    seed: int | None = field(default=None)
    period_cells: int | None = None

    def __post_init__(self) -> None:
        if self.lattice not in BASES:
            raise ValueError(
                f"unknown lattice {self.lattice!r}; expected one of {sorted(BASES)}"
            )
        if not self.lattice_parameter > 0:
            raise ValueError("lattice_parameter must be positive")
        if not _is_int(self.cells) or self.cells < 1:
            raise ValueError(f"cells must be a positive integer, got {self.cells!r}")
        if not 0 < self.solid_fraction < 1:
            raise ValueError(
                f"solid_fraction must be in (0, 1), got {self.solid_fraction}"
            )
        if not _is_int(self.h2) or self.h2 < 1 or not is_representable(self.h2):
            raise ValueError(
                f"h2 must be a positive integer that is a sum of three squares, "
                f"got {self.h2!r}"
            )
        if self.period_cells is None:
            object.__setattr__(self, "period_cells", self.cells)
        if not _is_int(self.period_cells) or self.period_cells < 1:
            raise ValueError("period_cells must be a positive integer")
        if self.cells % self.period_cells:
            raise ValueError(
                f"period_cells ({self.period_cells}) must divide cells ({self.cells}) "
                "for the box to be periodic"
            )
        if not _is_int(self.n_waves) or self.n_waves < self.n_directions:
            raise ValueError(
                f"n_waves must be an integer >= the number of directions "
                f"({self.n_directions} for H^2 = {self.h2}), got {self.n_waves!r}"
            )
        if self.seed is None:
            object.__setattr__(self, "seed", int(np.random.SeedSequence().entropy))
        elif not _is_int(self.seed) or self.seed < 0:
            raise ValueError(f"seed must be a non-negative integer, got {self.seed!r}")

    @classmethod
    def from_ligament_diameter(
        cls,
        ligament_diameter: float,
        *,
        lattice: LatticeKind,
        lattice_parameter: float,
        cells: int,
        solid_fraction: float,
        n_waves: int = 10_000,
        seed: int | None = None,
        period_cells: int | None = None,
        min_directions: int = 48,
        h2_max: int | None = None,
    ) -> FoamParameters:
        """Choose ``h2`` from a target mean ligament diameter (legacy workflow).

        The achieved diameter is available as :attr:`ligament_diameter`.
        """
        period = (period_cells or cells) * lattice_parameter
        h2 = suggest_h2(
            ligament_diameter,
            period,
            solid_fraction,
            min_directions=min_directions,
            h2_max=h2_max,
        )
        return cls(
            lattice=lattice,
            lattice_parameter=lattice_parameter,
            cells=cells,
            solid_fraction=solid_fraction,
            h2=h2,
            n_waves=n_waves,
            seed=seed,
            period_cells=period_cells,
        )

    @property
    def box_length(self) -> float:
        return self.cells * self.lattice_parameter

    @property
    def period(self) -> float:
        """Period ``a`` of the random field (the constant ``a`` of the thesis)."""
        return self.period_cells * self.lattice_parameter

    @property
    def n_directions(self) -> int:
        return n_directions(self.h2)

    @property
    def waves_per_direction(self) -> int:
        return self.n_waves // self.n_directions

    @property
    def effective_n_waves(self) -> int:
        """Number of waves actually summed (``n_waves`` rounded down)."""
        return self.waves_per_direction * self.n_directions

    @property
    def xi(self) -> float:
        """Level-cut threshold, ``xi = sqrt(2) erfinv(2 phi_B - 1)``."""
        return float(math.sqrt(2) * erfinv(2 * self.solid_fraction - 1))

    @property
    def q0(self) -> float:
        """Wave number ``|q| = 2 pi H / a``."""
        return 2 * math.pi * math.sqrt(self.h2) / self.period

    @property
    def ligament_diameter(self) -> float:
        """Predicted mean ligament diameter (Soyarslan fit)."""
        return ligament_diameter(self.period, self.h2, self.solid_fraction)


def _is_int(x: object) -> bool:
    return isinstance(x, (int, np.integer)) and not isinstance(x, bool)
