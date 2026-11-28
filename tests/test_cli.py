from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from nanofoams import FoamParameters, generate
from nanofoams.cli import main
from nanofoams.config import config_from_dict, convert_legacy, load_config
from nanofoams.diagnostics import check
from nanofoams.io import lammps

ROOT = Path(__file__).resolve().parents[1]

SMALL = """
lattice = "bcc"
lattice_parameter = 3.303
cells = 8
solid_fraction = 0.35
h2 = 14
n_waves = 480
seed = 7
"""


@pytest.fixture
def small_config(tmp_path):
    path = tmp_path / "small.toml"
    path.write_text(SMALL)
    return path


# --- config -----------------------------------------------------------------


def test_load_toml(small_config):
    cfg = load_config(small_config)
    assert cfg.params == FoamParameters(
        "bcc", 3.303, 8, 0.35, h2=14, n_waves=480, seed=7
    )
    assert cfg.target_ligament_diameter is None


def test_config_ligament_diameter():
    cfg = config_from_dict(
        dict(
            lattice="sc",
            lattice_parameter=1.0,
            cells=100,
            solid_fraction=0.3,
            ligament_diameter=15.0,
            seed=1,
        )
    )
    assert cfg.target_ligament_diameter == 15.0
    assert cfg.params.n_directions >= 48


@pytest.mark.parametrize(
    ("extra", "match"),
    [
        ({"colour": "red"}, "unknown config keys"),
        ({"ligament_diameter": 10.0}, "exactly one"),
        ({"min_directions": 10}, "only apply"),
    ],
)
def test_config_errors(extra, match):
    base = dict(lattice="sc", lattice_parameter=1.0, cells=10, solid_fraction=0.3, h2=9)
    with pytest.raises(ValueError, match=match):
        config_from_dict({**base, **extra})


def test_convert_legacy_example():
    data, notes = convert_legacy(ROOT / "legacy" / "nanofoams_input.txt")
    assert data["lattice"] == "bcc"
    assert data["cells"] == 100
    assert data["solid_fraction"] == pytest.approx(0.30)
    assert data["ligament_diameter"] == pytest.approx(50.2)
    assert data["min_directions"] == 48 and data["h2_max"] == 499
    assert "period_cells" not in data
    assert any("different generator" in n for n in notes)


def test_convert_legacy_rejects_non_periodic(tmp_path):
    p = tmp_path / "bad.txt"
    p.write_text("1\n33.03\n33.03\n33.03\n3.303\n0.3\n5\n1000\n20.0\n1\n")
    with pytest.raises(ValueError, match="not periodic"):
        convert_legacy(p)


def test_convert_legacy_matches_legacy_h2_choice(golden):
    """Same H^2 as the legacy database would pick for the golden inputs."""
    pytest.importorskip("tqdm")  # needs the legacy tools
    sys.path.insert(0, str(ROOT / "tools"))
    try:
        import make_golden
    finally:
        sys.path.remove(str(ROOT / "tools"))
    case = make_golden.Case(**golden.params)
    path = Path(__file__).parent / f"_legacy_{golden.name}.txt"
    try:
        make_golden.write_input(case, path)
        data, _ = convert_legacy(path)
    finally:
        path.unlink(missing_ok=True)
    data.update(min_directions=1, h2_max=499)  # golden cases force small H^2
    assert config_from_dict(data).params.h2 == golden.params["h2"]


# --- diagnostics -------------------------------------------------------------


def codes(params, **kw):
    return {d.code for d in check(params, **kw)}


def test_clean_parameters_have_no_warnings():
    assert codes(FoamParameters("bcc", 3.303, 100, 0.3, h2=54, seed=0)) == set()


def test_diagnostics_fire():
    assert "percolation" in codes(
        FoamParameters("bcc", 3.303, 100, 0.12, h2=54, seed=0)
    )
    assert "percolation" in codes(FoamParameters("bcc", 3.303, 100, 0.9, h2=54, seed=0))
    assert "anisotropy" in codes(FoamParameters("bcc", 3.303, 100, 0.3, h2=9, seed=0))
    assert "rve" in codes(FoamParameters("bcc", 3.303, 20, 0.3, h2=14, seed=0))
    assert "resolution" in codes(FoamParameters("bcc", 3.303, 50, 0.3, h2=161, seed=0))
    p = FoamParameters("bcc", 3.303, 100, 0.3, h2=41, seed=0)
    assert "ligament" in codes(p, target_ligament_diameter=50.2)
    assert "ligament" not in codes(p, target_ligament_diameter=29.4)


# --- generate() API ----------------------------------------------------------


def test_generate_with_keywords():
    a = generate(
        lattice="sc", lattice_parameter=1.0, cells=6, solid_fraction=0.3, h2=9, seed=3
    )
    b = generate(FoamParameters("sc", 1.0, 6, 0.3, h2=9, seed=3))
    np.testing.assert_array_equal(a.f, b.f)
    c = generate(
        lattice="sc",
        lattice_parameter=1.0,
        cells=60,
        solid_fraction=0.3,
        ligament_diameter=9.0,
        min_directions=1,
        n_waves=200,
        seed=3,
    )
    assert c.params.ligament_diameter == pytest.approx(9.0, rel=0.05)
    with pytest.raises(TypeError, match="not both"):
        generate(b.params, seed=4)


# --- CLI ---------------------------------------------------------------------


def test_cli_generate_and_reproduce(small_config, tmp_path, capsys):
    out = tmp_path / "run" / "foam"
    out.parent.mkdir()
    assert (
        main(["generate", str(small_config), "-o", str(out), "--format", "both"]) == 0
    )
    printed = capsys.readouterr().out
    assert "measured solid fraction" in printed

    log = json.loads(out.with_suffix(".json").read_text())
    assert log["parameters"]["seed"] == 7
    assert log["result"]["n_sites"] == 2 * 8**3
    assert sorted(Path(p).suffix for p in log["outputs"]) == [".data", ".dump"]

    data = lammps.read_data(out.with_suffix(".data"))
    assert len(data["id"]) == log["result"]["n_solid"]
    dump = lammps.read_dump(out.with_suffix(".dump"))
    assert len(dump["id"]) == log["result"]["n_sites"]

    # The JSON log is itself a config that reproduces the foam exactly.
    again = tmp_path / "run" / "again"
    assert (
        main(["generate", str(out.with_suffix(".json")), "-o", str(again), "-q"]) == 0
    )
    assert (
        again.with_suffix(".data").read_bytes() == out.with_suffix(".data").read_bytes()
    )


def test_cli_generate_options(small_config, tmp_path):
    out = tmp_path / "x"
    args = ["generate", str(small_config), "-o", str(out), "-q", "--all-atoms"]
    assert main([*args, "--seed", "99", "--masses", "180.9", "180.9"]) == 0
    log = json.loads(out.with_suffix(".json").read_text())
    assert log["parameters"]["seed"] == 99
    assert lammps.read_data(out.with_suffix(".data"))["n_types"] == 2


def test_cli_info(small_config, capsys):
    assert main(["info", str(small_config), "--json"]) == 0
    out = capsys.readouterr().out
    assert "H^2" in out and "surface_density" in out
    assert "warning: [anisotropy]" in out  # H^2 = 14 has 24 directions


def test_cli_directions_and_suggest(capsys):
    assert main(["directions", "54"]) == 0
    assert "48 directions" in capsys.readouterr().out
    assert (
        main(
            [
                "suggest-h2",
                "--ligament-diameter",
                "50.2",
                "--period",
                "330.3",
                "--solid-fraction",
                "0.3",
                "--min-directions",
                "1",
                "-n",
                "1",
            ]
        )
        == 0
    )
    assert capsys.readouterr().out.splitlines()[1].split()[0] == "14"


def test_cli_convert_legacy(tmp_path, capsys):
    out = tmp_path / "legacy.toml"
    src = ROOT / "legacy" / "nanofoams_input.txt"
    assert main(["convert-legacy", str(src), "-o", str(out)]) == 0
    assert "warning: [ligament]" in capsys.readouterr().out
    assert load_config(out).params.h2 == 41


def test_cli_reports_errors(tmp_path, capsys):
    bad = tmp_path / "bad.toml"
    bad.write_text(SMALL.replace("h2 = 14", "h2 = 7"))
    assert main(["generate", str(bad)]) == 2
    assert "sum of three squares" in capsys.readouterr().err


def test_python_dash_m(small_config):
    proc = subprocess.run(
        [sys.executable, "-m", "nanofoams", "info", str(small_config)],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0 and "bcc" in proc.stdout
