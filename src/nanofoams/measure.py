"""Numerical measurement of morphology, to compare against :mod:`morphology`.

The field is sampled exactly (by FFT) on a regular grid covering one period, and
the interface ``f = xi`` is triangulated with marching cubes. This requires
scikit-image (``pip install nanofoams[analysis]``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .field import GaussianRandomField

__all__ = ["MeasuredMorphology", "measure", "sample_grid"]


@dataclass(frozen=True)
class MeasuredMorphology:
    solid_fraction: float
    #: Interface area per unit total volume.
    surface_density: float
    resolution: int


def sample_grid(field: GaussianRandomField, resolution: int) -> np.ndarray:
    """``f`` on a ``(resolution + 1)^3`` grid spanning one period, endpoints
    included (the last plane repeats the first, by periodicity)."""
    if resolution < 2:
        raise ValueError("resolution must be >= 2")
    h = field.period / resolution
    f = field.on_lattice("sc", h, resolution, backend="fft")
    f = f.reshape(resolution, resolution, resolution)
    return np.pad(f, ((0, 1), (0, 1), (0, 1)), mode="wrap")


def measure(
    field: GaussianRandomField, xi: float, *, resolution: int = 96
) -> MeasuredMorphology:
    """Measure the solid fraction and interface area of the level cut ``f = xi``.

    Choose ``resolution`` so that one wavelength ``2 pi / q0`` spans at least
    ~10 grid points, i.e. ``resolution >= 10 * sqrt(h2)``.
    """
    try:
        from skimage.measure import marching_cubes, mesh_surface_area
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError(
            "measure() needs scikit-image: pip install 'nanofoams[analysis]'"
        ) from exc

    grid = sample_grid(field, resolution)
    h = field.period / resolution
    verts, faces, _, _ = marching_cubes(grid, level=xi, spacing=(h, h, h))
    volume = field.period**3
    return MeasuredMorphology(
        solid_fraction=float(np.mean(grid[:-1, :-1, :-1] < xi)),
        surface_density=float(mesh_surface_area(verts, faces) / volume),
        resolution=resolution,
    )
