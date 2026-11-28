"""Consistency checks on the golden fixtures produced by the legacy scripts.

These pin down *what the thesis code actually computed*, so that the refactored
package can later be compared against them (see ``tools/make_golden.py``).
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.special import erfinv

from conftest import GOLDEN_CASES, Golden, load_golden, reference_field

ATOMS_PER_CELL = {0: 1, 1: 2, 2: 4}  # sc, bcc, fcc (legacy encoding)
ROOT = Path(__file__).resolve().parents[1]


def test_fixtures_present():
    assert len(GOLDEN_CASES) >= 4


def test_atom_count(golden: Golden):
    p = golden.params
    expected = ATOMS_PER_CELL[p["lattice"]] * p["cells"] ** 3
    assert len(golden.f) == len(golden.types) == len(golden.positions) == expected


def test_positions_on_lattice(golden: Golden):
    """Every coordinate is a multiple of a0/2 inside [0, box)."""
    a0 = golden.params["a0"]
    half = golden.positions / (a0 / 2)
    np.testing.assert_allclose(half, np.round(half), atol=1e-4)
    assert golden.positions.min() >= 0
    assert golden.positions.max() < golden.box


def test_directions_satisfy_h2(golden: Golden):
    d = golden.directions
    np.testing.assert_array_equal((d**2).sum(axis=1), golden.params["h2"])


def test_directions_unique_and_no_antipodes(golden: Golden):
    """The legacy generator keeps one of each {q, -q} pair."""
    rows = {tuple(v) for v in golden.directions}
    assert len(rows) == len(golden.directions)
    assert not any(tuple(-np.array(v)) in rows for v in rows)


def test_wave_count(golden: Golden):
    """Legacy truncates N to a multiple of the number of directions."""
    n_dir = len(golden.directions)
    assert golden.phases.shape == (n_dir, golden.params["n_waves"] // n_dir)


def test_field_matches_reference_formula(golden: Golden):
    """f stored by the legacy code == thesis formula with stored directions/phases.

    The legacy code works in float32, hence the tolerance.
    """
    f_ref = reference_field(
        golden.positions, golden.directions, golden.phases, golden.box
    )
    np.testing.assert_allclose(golden.f, f_ref, atol=5e-5)


def test_classification_threshold(golden: Golden):
    """Solid (1) iff f < xi, pore (2) otherwise, with xi = sqrt(2) erfinv(2 phi - 1)."""
    phi = np.float32(golden.params["phi_b"])
    xi = np.sqrt(2) * erfinv(2 * phi - 1)
    clear = np.abs(golden.f - xi) > 1e-5  # ignore float ties at the interface
    expected = np.where(golden.f >= xi, 2, 1)
    np.testing.assert_array_equal(golden.types[clear], expected[clear])


def test_field_statistics(golden: Golden):
    """Loose sanity bounds: small samples, so only gross errors are caught."""
    assert abs(golden.f.mean()) < 0.5
    assert 0.3 < golden.f.var() < 2.0


@pytest.mark.legacy
def test_legacy_script_still_reproduces_fixture():
    """Re-run the thesis script on the smallest case; guards against silent
    drift of the fixtures (e.g. NumPy RNG or parsing changes)."""
    pytest.importorskip("tqdm")
    spec = importlib.util.spec_from_file_location(
        "make_golden", ROOT / "tools" / "make_golden.py"
    )
    mg = importlib.util.module_from_spec(spec)
    sys.modules["make_golden"] = mg
    spec.loader.exec_module(mg)

    stored = load_golden("sc_h9")
    case = mg.Case(**stored.params)
    assert json.loads(json.dumps(stored.params)) == stored.params

    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        mg.run_legacy("build_nanofoams_serial.py", case, work)
        dump = mg.read_dump(work / "data_case.txt")

    np.testing.assert_array_equal(dump["types"], stored.types)
    np.testing.assert_array_equal(dump["f"], stored.f)
