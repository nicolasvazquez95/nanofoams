"""Regenerate the figures used in the documentation.

Usage::

    python docs/scripts/make_figures.py

Requires matplotlib.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

from nanofoams import FoamParameters, GaussianRandomField

ASSETS = Path(__file__).resolve().parents[1] / "assets"

SOLID_COLOR = "#2f4858"  # dark slate: solid
PORE_COLOR = "#eef1f4"  # near-white: pore
INK = "#1f2933"
MUTED = "#52606d"


def section(h2: int, phi: float, seed: int = 3, res: int = 360) -> np.ndarray:
    """Solid/pore map on the plane z = 0 over one period."""
    params = FoamParameters("sc", 1.0, 100, phi, h2=h2, seed=seed)
    field = GaussianRandomField.from_parameters(params)
    u = np.linspace(0, params.period, res, endpoint=False)
    x, y = np.meshgrid(u, u, indexing="ij")
    pts = np.column_stack([x.ravel(), y.ravel(), np.zeros(x.size)])
    f = field(pts, backend="collapsed").reshape(res, res)
    return (f < params.xi).astype(float)  # 1 = solid


def slices() -> None:
    h2s = [54, 161]
    phis = [0.2, 0.3, 0.5]
    cmap = ListedColormap([PORE_COLOR, SOLID_COLOR])

    fig, axes = plt.subplots(
        len(h2s), len(phis), figsize=(7.2, 5.0), dpi=150, facecolor="white"
    )
    for i, h2 in enumerate(h2s):
        for j, phi in enumerate(phis):
            ax = axes[i, j]
            ax.imshow(section(h2, phi).T, cmap=cmap, origin="lower", vmin=0, vmax=1)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if i == 0:
                ax.set_title(f"$\\phi_B$ = {phi}", fontsize=11, color=INK, pad=6)
        axes[i, 0].set_ylabel(
            f"$H^2$ = {h2}", fontsize=11, color=INK, rotation=90, labelpad=8
        )
    fig.text(
        0.5,
        0.015,
        "Sections z = 0 of one period, same seed. Dark: solid, light: pore.",
        ha="center",
        fontsize=9,
        color=MUTED,
    )
    fig.subplots_adjust(
        left=0.06, right=0.99, top=0.93, bottom=0.07, wspace=0.04, hspace=0.04
    )
    out = ASSETS / "sections.png"
    fig.savefig(out, facecolor="white")
    print(f"wrote {out}")


if __name__ == "__main__":
    ASSETS.mkdir(exist_ok=True)
    slices()
