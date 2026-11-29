"""Render the 3-D images of the gallery (docs/gallery.md).

Usage::

    python docs/scripts/make_gallery.py            # everything
    python docs/scripts/make_gallery.py gif        # only the animation

Requires pyvista (VTK) and scikit-image, which are not dependencies of the
package: ``pip install pyvista scikit-image``. Renders off-screen; takes a few
minutes. Every image is fully determined by the parameters below (fixed seeds).

Surfaces are the level cut ``f = xi`` of the exact field, sampled by FFT on a
grid over one period and triangulated with marching cubes. The grid is padded
with pore so the solid is closed by flat caps where it meets the box faces.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pyvista as pv
from PIL import Image
from skimage.measure import marching_cubes

from nanofoams import FoamParameters, GaussianRandomField, generate
from nanofoams.measure import sample_grid

OUT = Path(__file__).resolve().parents[1] / "assets" / "gallery"

GOLD = "#e3b93c"
EDGE = "#9aa5b1"
SEED = 3
SIZE = 600  # pixels per tile


def surface(params: FoamParameters, resolution: int) -> pv.PolyData:
    field = GaussianRandomField.from_parameters(params)
    grid = np.pad(sample_grid(field, resolution), 1, constant_values=10.0)
    h = params.period / resolution
    verts, faces, normals, _ = marching_cubes(grid, level=params.xi, spacing=(h,) * 3)
    verts -= h  # undo the padding
    cells = np.hstack([np.full((len(faces), 1), 3), faces]).ravel()
    mesh = pv.PolyData(verts, cells)
    mesh.point_data["Normals"] = -normals  # point out of the solid
    return mesh


def _plotter(size: int) -> pv.Plotter:
    pl = pv.Plotter(off_screen=True, window_size=(size, size))
    pl.set_background("white")
    pl.enable_anti_aliasing("ssaa")
    return pl


def _frame(pl: pv.Plotter, box: float) -> None:
    pl.add_mesh(pv.Box(bounds=(0, box) * 3).outline(), color=EDGE, line_width=1.5)
    c = box / 2
    pl.camera_position = [(2.7 * box, -1.8 * box, 2.1 * box), (c, c, c), (0, 0, 1)]
    pl.camera.zoom(0.98)


def _save(pl: pv.Plotter, name: str) -> Path:
    path = OUT / name
    img = Image.fromarray(pl.screenshot(return_img=True))
    pl.close()
    # 256-colour palette: ~4x smaller files, no visible banding on these renders.
    img.quantize(256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE).save(
        path, optimize=True
    )
    print(f"wrote {path} ({path.stat().st_size // 1024} kB)")
    return path


def render_surface(params: FoamParameters, name: str, *, resolution=200, size=SIZE):
    pl = _plotter(size)
    pl.add_mesh(
        surface(params, resolution),
        color=GOLD,
        smooth_shading=True,
        specular=0.35,
        specular_power=20,
        ambient=0.15,
    )
    _frame(pl, params.period)
    return _save(pl, name)


def params(h2: int, phi: float, seed: int = SEED) -> FoamParameters:
    # The surface only depends on the field, which is lattice-independent; one
    # period of 100 lattice parameters, in units of the lattice parameter.
    return FoamParameters("sc", 1.0, 100, phi, h2=h2, seed=seed)


def solid_fraction_series() -> None:
    for phi in [0.20, 0.30, 0.40, 0.50]:
        render_surface(params(54, phi), f"phi_{round(100 * phi)}.png")


def length_scale_series() -> None:
    for h2 in [41, 54, 101, 161]:
        render_surface(params(h2, 0.30), f"h2_{h2}.png", resolution=240)


def directions_pair() -> None:
    # H^2 = 14 has 24 directions only (check() warns about anisotropy); H^2 = 41
    # has 48 at a similar length scale.
    for h2 in [14, 41]:
        render_surface(params(h2, 0.40), f"directions_h2_{h2}.png")


def atomistic() -> None:
    """Solid atoms of a real sample: fcc Au, 48^3 cells (~20 nm), as spheres."""
    a0 = 4.078
    foam = generate(
        lattice="fcc",
        lattice_parameter=a0,
        cells=48,
        solid_fraction=0.35,
        h2=41,
        seed=SEED,
    )
    # A corner of the sample, so individual atoms and facets are visible.
    corner = 22 * a0
    pos = foam.solid_positions
    pos = pos[(pos < corner).all(axis=1)]
    radius = a0 / (2 * np.sqrt(2))  # touching spheres: half the nn distance
    atoms = pv.PolyData(pos).glyph(
        geom=pv.Sphere(radius=radius, theta_resolution=10, phi_resolution=8),
        scale=False,
        orient=False,
    )
    pl = _plotter(SIZE)
    pl.add_mesh(atoms, color=GOLD, smooth_shading=True, ambient=0.15, specular=0.4)
    _frame(pl, corner)
    _save(pl, "atoms_au_fcc.png")


def animation(frames: int = 36, size: int = 420) -> None:
    """Solid fraction sweeping 0.15 -> 0.55 -> 0.15, same field."""
    phis = 0.35 - 0.20 * np.cos(np.linspace(0, 2 * np.pi, frames, endpoint=False))
    images = []
    for phi in phis:
        pl = _plotter(size)
        pl.add_mesh(
            surface(params(54, float(phi)), 120),
            color=GOLD,
            smooth_shading=True,
            specular=0.35,
            specular_power=20,
            ambient=0.15,
        )
        _frame(pl, 100.0)
        pl.add_text(
            f"solid fraction {phi:.2f}",
            position="lower_left",
            font_size=10,
            color="#52606d",
        )
        images.append(Image.fromarray(pl.screenshot(return_img=True)))
        pl.close()
    palette = images[len(images) // 2].quantize(256, method=Image.Quantize.MEDIANCUT)
    frames_q = [im.quantize(palette=palette, dither=Image.Dither.NONE) for im in images]
    path = OUT / "solid_fraction.gif"
    frames_q[0].save(
        path,
        save_all=True,
        append_images=frames_q[1:],
        duration=110,
        loop=0,
        optimize=True,
    )
    print(f"wrote {path} ({path.stat().st_size // 1024} kB)")


JOBS = {
    "phi": solid_fraction_series,
    "h2": length_scale_series,
    "directions": directions_pair,
    "atoms": atomistic,
    "gif": animation,
}

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for job in sys.argv[1:] or JOBS:
        JOBS[job]()
