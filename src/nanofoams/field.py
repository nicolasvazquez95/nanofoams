"""Gaussian random field of Soyarslan et al. (2018) and the two-phase level cut."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .backends import get_backend
from .directions import miller_indices
from .params import FoamParameters

__all__ = ["PORE", "SOLID", "GaussianRandomField", "classify"]

#: Atom types, as in the legacy output (LAMMPS types start at 1).
SOLID, PORE = 1, 2


@dataclass(frozen=True)
class GaussianRandomField:
    """``f(x) = sqrt(2/N) sum_i cos(q_i . x + phi_i)`` with periodic ``q_i``.

    Args:
        directions: ``(n_dir, 3)`` integer Miller indices ``(h, k, l)``.
        phases: ``(n_dir, waves_per_direction)`` phases; ``phases[d, k]`` goes with
            ``directions[d]``. ``N = phases.size``.
        period: Period ``a``; wave vectors are ``2 pi / a * (h, k, l)``.
    """

    directions: np.ndarray
    phases: np.ndarray
    period: float

    def __post_init__(self) -> None:
        d = np.asarray(self.directions)
        p = np.asarray(self.phases, dtype=np.float64)
        if d.ndim != 2 or d.shape[1] != 3:
            raise ValueError(f"directions must have shape (n, 3), got {d.shape}")
        if p.ndim != 2 or p.shape[0] != d.shape[0] or p.shape[1] < 1:
            raise ValueError(
                f"phases must have shape ({d.shape[0]}, m >= 1), got {p.shape}"
            )
        if not self.period > 0:
            raise ValueError("period must be positive")
        object.__setattr__(self, "directions", d)
        object.__setattr__(self, "phases", p)

    @classmethod
    def from_parameters(cls, params: FoamParameters) -> GaussianRandomField:
        """Deterministic directions for ``params.h2`` and phases drawn from
        ``numpy.random.default_rng(params.seed)``, uniform in ``[-pi, pi)``."""
        directions = miller_indices(params.h2)
        rng = np.random.default_rng(params.seed)
        phases = rng.uniform(
            -math.pi, math.pi, size=(len(directions), params.waves_per_direction)
        )
        return cls(directions=directions, phases=phases, period=params.period)

    @property
    def n_waves(self) -> int:
        return self.phases.size

    @property
    def wavevectors(self) -> np.ndarray:
        return (2 * math.pi / self.period) * self.directions

    @property
    def q0(self) -> float:
        return float(np.linalg.norm(self.wavevectors[0]))

    def __call__(
        self, points: np.ndarray, *, backend: str = "direct", **options
    ) -> np.ndarray:
        """Evaluate ``f`` at ``points`` (shape ``(n, 3)``)."""
        points = np.asarray(points, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError(f"points must have shape (n, 3), got {points.shape}")
        return get_backend(backend).evaluate(
            points, self.wavevectors, self.phases, **options
        )


def classify(f: np.ndarray, xi: float) -> np.ndarray:
    """Solid (:data:`SOLID`) where ``f < xi``, pore (:data:`PORE`) otherwise."""
    return np.where(np.asarray(f) < xi, SOLID, PORE).astype(np.int8)
