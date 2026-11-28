from __future__ import annotations

import numpy as np
import pytest

import nanofoams
from nanofoams import FoamParameters, generate


def test_end_to_end_bcc():
    params = FoamParameters("bcc", 3.303, 16, 0.35, h2=54, n_waves=2000, seed=11)
    foam = generate(params)
    assert foam.n_atoms == 2 * 16**3
    assert foam.positions.shape == (foam.n_atoms, 3)
    assert foam.f.shape == foam.types.shape == (foam.n_atoms,)
    assert set(np.unique(foam.types)) <= {nanofoams.SOLID, nanofoams.PORE}
    assert len(foam.solid_positions) == foam.solid_mask.sum()
    # One realisation on a small box: only a loose check on the solid fraction.
    assert foam.measured_solid_fraction == pytest.approx(0.35, abs=0.08)


def test_same_seed_same_foam():
    params = FoamParameters("fcc", 4.08, 6, 0.3, h2=14, n_waves=240, seed=99)
    a, b = generate(params), generate(params)
    np.testing.assert_array_equal(a.f, b.f)
    np.testing.assert_array_equal(a.types, b.types)
