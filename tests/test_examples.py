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


def test_colab_notebook_runs(tmp_path, monkeypatch):
    # With these present the install cell is a no-op (it never runs pip here).
    pytest.importorskip("skimage")
    pytest.importorskip("plotly")
    pytest.importorskip("matplotlib")
    import matplotlib
    import plotly.graph_objects as go

    matplotlib.use("Agg")
    shown = []
    monkeypatch.setattr(go.Figure, "show", lambda self, *a, **k: shown.append(self))
    nb = json.loads((ROOT / "examples" / "colab.ipynb").read_text(encoding="utf8"))
    monkeypatch.chdir(tmp_path)
    namespace: dict = {}
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        src = "".join(cell["source"])
        # A smaller sample than the notebook default, to keep the test fast.
        src = src.replace("cells = 60 ", "cells = 30 ")
        exec(compile(src, "colab.ipynb", "exec"), namespace)

    assert namespace["cells"] == 30
    assert len(shown) == 1 and len(shown[0].data[0].i) > 1000
    for suffix in (".data", ".json", ".toml", ".zip"):
        assert (tmp_path / f"np_Au{suffix}").exists()
    # The downloaded log reproduces the sample.
    cfg = nanofoams.load_config(tmp_path / "np_Au.json")
    assert cfg.params == namespace["params"]


def test_sample_collection_is_sound():
    """tools/make_samples.py: every sample passes check() and they all share
    one field, so samples of one box size differ only in metal and phi."""
    import sys

    sys.path.insert(0, str(ROOT / "tools"))
    try:
        import make_samples as ms
    finally:
        sys.path.pop(0)

    params = [
        ms.sample_params(metal, box, phi)
        for box in ms.BOXES_NM
        for metal in ms.METALS
        for phi in ms.SOLID_FRACTIONS
    ]
    names = {
        ms.sample_name(metal, box, phi)
        for box in ms.BOXES_NM
        for metal in ms.METALS
        for phi in ms.SOLID_FRACTIONS
    }
    assert len(names) == len(params)
    for p in params:
        assert nanofoams.check(p) == []
        box_nm = p.box_length / 10
        assert min(abs(box_nm - b) for b in ms.BOXES_NM) < 0.3
    ref = nanofoams.GaussianRandomField.from_parameters(params[0])
    for p in params[1:]:
        f = nanofoams.GaussianRandomField.from_parameters(p)
        assert (f.directions == ref.directions).all()
        assert (f.phases == ref.phases).all()


def test_colab_notebook_defaults_raise_no_warnings():
    """The first thing a new user sees should not be a warning."""
    nb = json.loads((ROOT / "examples" / "colab.ipynb").read_text(encoding="utf8"))
    form = next(
        "".join(c["source"])
        for c in nb["cells"]
        if c["cell_type"] == "code" and "# @title Parameters" in "".join(c["source"])
    )
    namespace = {"nanofoams": nanofoams}
    exec(compile(form, "colab.ipynb", "exec"), namespace)
    target = 10 * namespace["ligament_diameter_nm"]
    assert nanofoams.check(namespace["params"], target_ligament_diameter=target) == []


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
