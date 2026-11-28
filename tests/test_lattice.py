from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial import cKDTree

from nanofoams.lattice import atoms_per_cell, lattice_points

from conftest import Golden

LEGACY_KIND = {0: "sc", 1: "bcc", 2: "fcc"}
NEAREST = {"sc": 1.0, "bcc": np.sqrt(3) / 2, "fcc": 1 / np.sqrt(2)}
COORDINATION = {"sc": 6, "bcc": 8, "fcc": 12}


@pytest.mark.parametrize("kind", ["sc", "bcc", "fcc"])
def test_count_and_bounds(kind):
    p = lattice_points(kind, 2.0, 5)
    assert p.shape == (atoms_per_cell(kind) * 125, 3)
    assert p.min() >= 0 and p.max() < 10.0


@pytest.mark.parametrize("kind", ["sc", "bcc", "fcc"])
def test_periodic_neighbours(kind):
    """With periodic wrapping every atom has the ideal shell of neighbours."""
    a0, cells = 1.5, 4
    p = lattice_points(kind, a0, cells)
    tree = cKDTree(p, boxsize=a0 * cells)
    d, _ = tree.query(p, k=COORDINATION[kind] + 1)
    np.testing.assert_allclose(d[:, 1:], NEAREST[kind] * a0)
    assert len(np.unique(np.round(p / a0 * 2), axis=0)) == len(p)  # no duplicates


def test_matches_legacy_positions_and_order(golden: Golden):
    p = golden.params
    ours = lattice_points(LEGACY_KIND[p["lattice"]], p["a0"], p["cells"])
    np.testing.assert_allclose(ours, golden.positions, atol=1e-4)


@pytest.mark.parametrize(
    ("args", "match"),
    [
        (("hcp", 1.0, 2), "unknown lattice"),
        (("sc", 0.0, 2), "lattice_parameter"),
        (("sc", 1.0, 0), "cells"),
        (("sc", 1.0, 2.5), "cells"),
    ],
)
def test_invalid(args, match):
    with pytest.raises(ValueError, match=match):
        lattice_points(*args)
