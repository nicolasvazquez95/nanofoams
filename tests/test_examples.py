"""Keep the examples and the numbers quoted in the docs honest."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import nanofoams

ROOT = Path(__file__).resolve().parents[1]


def test_quickstart_notebook_runs(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    nb = json.loads((ROOT / "examples" / "quickstart.ipynb").read_text(encoding="utf8"))
    monkeypatch.chdir(tmp_path)
    namespace: dict = {}
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        src = "".join(
            ln for ln in cell["source"] if not ln.lstrip().startswith(("!", "# !"))
        )
        exec(compile(src, "quickstart.ipynb", "exec"), namespace)
    assert (tmp_path / "foam.data").exists()
    assert (tmp_path / "foam.dump").exists()


def test_example_config_loads():
    cfg = nanofoams.load_config(ROOT / "examples" / "foam.toml")
    assert cfg.params.h2 == 54 and cfg.params.n_directions == 48
    assert nanofoams.check(cfg.params) == []
    assert cfg.params.ligament_diameter == pytest.approx(25.58, abs=0.01)


def test_numbers_quoted_in_docs():
    # docs/quickstart.md
    p = nanofoams.FoamParameters.from_ligament_diameter(
        25.0,
        lattice="bcc",
        lattice_parameter=3.303,
        cells=100,
        solid_fraction=0.30,
        seed=42,
    )
    assert p.h2 == 54
    assert p.ligament_diameter == pytest.approx(25.58, abs=0.01)
    # docs/parameters.md: unreachable 50.2 in a 330.3 box -> 29.4
    q = nanofoams.FoamParameters.from_ligament_diameter(
        50.2,
        lattice="bcc",
        lattice_parameter=3.303,
        cells=100,
        solid_fraction=0.30,
        seed=42,
    )
    assert q.ligament_diameter == pytest.approx(29.4, abs=0.05)
    # docs/theory.md
    assert nanofoams.n_directions(54) == 48 and nanofoams.n_directions(161) == 96
