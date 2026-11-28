"""Gaussian random field of Soyarslan et al. (2018) and the two-phase level cut."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .backends import DEFAULT_BACKEND, get_backend
from .directions import miller_indices
from .lattice import BASES, LatticeKind, lattice_points
from .params import FoamParameters

__all__ = ["PORE", "SOLID", "GaussianRandomField", "classify"]

#: Type of solid atoms (``f < xi``), as in the legacy output.
SOLID = 1
#: Type of pore sites (``f >= xi``).
PORE = 2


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

    def on_lattice(
        self,
        kind: LatticeKind,
        lattice_parameter: float,
        cells: int,
        *,
        backend: str = DEFAULT_BACKEND,
        **options,
    ) -> np.ndarray:
        """Evaluate ``f`` on every site of `nanofoams.lattice_points`.

        Same order as ``lattice_points(kind, lattice_parameter, cells)``. Backends
        with an ``evaluate_lattice`` (``fft``, ``cupy``) use the exact FFT path;
        others evaluate point by point.
        """
        module = get_backend(backend)
        if not hasattr(module, "evaluate_lattice"):
            points = lattice_points(kind, lattice_parameter, cells)
            return module.evaluate(points, self.wavevectors, self.phases, **options)

        period_cells = round(self.period / lattice_parameter)
        if period_cells < 1 or not math.isclose(
            period_cells * lattice_parameter, self.period, rel_tol=1e-9
        ):
            raise ValueError(
                f"the field period ({self.period}) must be an integer number of "
                f"lattice parameters ({lattice_parameter}) for the '{backend}' backend"
            )
        if cells % period_cells:
            raise ValueError(
                f"cells ({cells}) must be a multiple of the field period in cells "
                f"({period_cells})"
            )
        return module.evaluate_lattice(
            self.directions, self.phases, BASES[kind], period_cells, cells, **options
        )


def classify(f: np.ndarray, xi: float) -> np.ndarray:
    """Solid (`SOLID`) where ``f < xi``, pore (`PORE`) otherwise."""
    return np.where(np.asarray(f) < xi, SOLID, PORE).astype(np.int8)
