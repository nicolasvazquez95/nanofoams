from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from nanofoams import FoamParameters, suggest_h2

from conftest import Golden

LEGACY = Path(__file__).resolve().parents[1] / "legacy"
LEGACY_KIND = {0: "sc", 1: "bcc", 2: "fcc"}

BASE = dict(lattice="bcc", lattice_parameter=3.303, cells=20, solid_fraction=0.3, h2=54)


def from_golden(g: Golden) -> FoamParameters:
    p = g.params
    return FoamParameters(
        lattice=LEGACY_KIND[p["lattice"]],
        lattice_parameter=p["a0"],
        cells=p["cells"],
        solid_fraction=p["phi_b"],
        h2=p["h2"],
        n_waves=p["n_waves"],
        seed=p["seed"],
    )


def test_derived_quantities_match_legacy_log(golden: Golden):
    params = from_golden(golden)
    log = golden.log
    assert params.xi == pytest.approx(log["xi"], rel=1e-5)
    assert params.q0 == pytest.approx(log["q0"], rel=1e-5)
    assert params.ligament_diameter == pytest.approx(
        log["L_mean (mean ligament diameter)"], rel=1e-5
    )
    assert params.effective_n_waves == golden.phases.size


def test_defaults_and_properties():
    p = FoamParameters(**BASE)
    assert p.period_cells == 20
    assert p.box_length == pytest.approx(66.06)
    assert p.period == p.box_length
    assert p.n_directions == 48
    assert p.waves_per_direction == 10_000 // 48
    assert p.effective_n_waves == 48 * 208
    assert p.xi == pytest.approx(-0.5244, abs=1e-4)  # Phi^-1(0.3)


def test_seed_none_is_resolved_and_recorded():
    a, b = FoamParameters(**BASE), FoamParameters(**BASE)
    assert isinstance(a.seed, int) and isinstance(b.seed, int)
    assert a.seed != b.seed


def test_period_must_divide_box():
    assert FoamParameters(**BASE, period_cells=10).period == pytest.approx(33.03)
    with pytest.raises(ValueError, match="must divide"):
        FoamParameters(**BASE, period_cells=7)


@pytest.mark.parametrize(
    ("override", "match"),
    [
        ({"lattice": "hcp"}, "unknown lattice"),
        ({"lattice_parameter": -1.0}, "lattice_parameter"),
        ({"cells": 10.5}, "cells"),
        ({"solid_fraction": 0.0}, "solid_fraction"),
        ({"solid_fraction": 1.2}, "solid_fraction"),
        ({"h2": 7}, "sum of three squares"),
        ({"h2": 0}, "h2"),
        ({"n_waves": 10}, "n_waves"),
        ({"seed": -3}, "seed"),
    ],
)
def test_validation(override, match):
    with pytest.raises(ValueError, match=match):
        FoamParameters(**{**BASE, **override})


def test_parameters_are_immutable():
    p = FoamParameters(**BASE, seed=1)
    with pytest.raises(AttributeError):
        p.h2 = 9


def test_suggest_h2_matches_legacy_database(tmp_path):
    """Same choice as the legacy H2_database.txt (H^2 < 500, >= 48 directions)."""
    sys.path.insert(0, str(LEGACY))
    try:
        import H_generator

        db_file = tmp_path / "db.txt"
        H_generator.makeH2database(500, 48, str(db_file))
    finally:
        sys.path.remove(str(LEGACY))
    database = np.loadtxt(db_file, dtype=np.int64)[:, 0]

    a, phi = 330.3, 0.3
    for L in [15.0, 22.2, 30.0, 50.2, 80.0]:
        target = ((a / L) * (0.53 * phi + 0.41)) ** 2
        legacy = int(database[np.argmin(np.abs(database - target))])
        assert suggest_h2(L, a, phi, h2_max=499) == legacy, L


def test_from_ligament_diameter():
    kw = dict(lattice="bcc", lattice_parameter=3.303, cells=100, solid_fraction=0.3)
    p = FoamParameters.from_ligament_diameter(15.0, **kw, seed=42)
    assert p.n_directions >= 48
    assert p.ligament_diameter == pytest.approx(15.0, rel=0.02)


def test_from_ligament_diameter_unreachable_target():
    """The legacy example input (L = 50.2 in a 330.3 box) needs H^2 ~ 14, which has
    only 24 directions; with >= 48 directions the closest achievable L is ~29.4.
    The legacy script did the same and only printed the relative error."""
    kw = dict(lattice="bcc", lattice_parameter=3.303, cells=100, solid_fraction=0.3)
    p = FoamParameters.from_ligament_diameter(50.2, **kw, seed=42)
    assert p.ligament_diameter == pytest.approx(29.35, abs=0.01)
    relaxed = FoamParameters.from_ligament_diameter(
        50.2, **kw, seed=42, min_directions=1
    )
    assert relaxed.h2 == 14
    assert relaxed.ligament_diameter == pytest.approx(50.2, rel=0.01)
