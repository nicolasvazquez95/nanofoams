from __future__ import annotations

import numpy as np
import pytest

from nanofoams import PORE, SOLID, FoamParameters, generate
from nanofoams.io import lammps


@pytest.fixture(scope="module")
def foam():
    return generate(FoamParameters("bcc", 3.303, 6, 0.4, h2=14, n_waves=480, seed=1))


def test_data_round_trip_solid_only(foam, tmp_path):
    path = tmp_path / "foam.data"
    foam.write_lammps_data(path, masses=[180.95])
    data = lammps.read_data(path)
    assert data["n_types"] == 1
    assert data["box_length"] == pytest.approx(foam.params.box_length)
    np.testing.assert_array_equal(data["id"], np.arange(1, foam.solid_mask.sum() + 1))
    np.testing.assert_array_equal(data["type"], 1)
    np.testing.assert_allclose(data["positions"], foam.solid_positions, atol=1e-6)
    text = path.read_text()
    assert "Masses\n\n1 180.95\n" in text
    assert f"seed={foam.params.seed}" in text.splitlines()[0]


def test_data_all_atoms(foam, tmp_path):
    path = tmp_path / "all.data"
    foam.write_lammps_data(path, solid_only=False)
    data = lammps.read_data(path)
    assert data["n_types"] == 2
    np.testing.assert_array_equal(data["type"], foam.types)
    assert set(np.unique(data["type"])) == {SOLID, PORE}


def test_dump_round_trip(foam, tmp_path):
    path = tmp_path / "foam.dump"
    foam.write_lammps_dump(path)
    dump = lammps.read_dump(path)
    assert dump["box_length"] == pytest.approx(foam.params.box_length)
    np.testing.assert_array_equal(dump["type"], foam.types)
    np.testing.assert_allclose(
        np.column_stack([dump["x"], dump["y"], dump["z"]]), foam.positions, atol=1e-6
    )
    np.testing.assert_allclose(dump["f"], foam.f, rtol=1e-7, atol=1e-7)


def test_dump_solid_only(foam, tmp_path):
    path = tmp_path / "solid.dump"
    foam.write_lammps_dump(path, solid_only=True)
    assert len(lammps.read_dump(path)["id"]) == foam.solid_mask.sum()


def test_reads_legacy_dump(tmp_path):
    """Header exactly as written by legacy/build_nanofoams.py."""
    legacy = (
        "ITEM: TIMESTEP \n0\nITEM: NUMBER OF ATOMS \n2\nITEM: BOX BOUNDS pp pp pp \n"
        "0.0 12.0\n0.0 12.0\n0.0 12.0\nITEM: ATOMS id type x y z f\n"
        "1 1 0.0 0.0 0.0 -0.5\n2 2 1.0 0.0 0.0 1.25\n"
    )
    path = tmp_path / "legacy.txt"
    path.write_text(legacy)
    dump = lammps.read_dump(path)
    assert dump["box_length"] == 12.0
    np.testing.assert_array_equal(dump["type"], [1, 2])
    np.testing.assert_allclose(dump["f"], [-0.5, 1.25])


def test_masses_must_match_types(foam, tmp_path):
    with pytest.raises(ValueError, match="masses"):
        foam.write_lammps_data(tmp_path / "x.data", solid_only=False, masses=[1.0])


def test_data_readable_by_ase(foam, tmp_path):
    """Independent parser: ASE's LAMMPS data reader."""
    ase_io = pytest.importorskip("ase.io")
    path = tmp_path / "foam.data"
    foam.write_lammps_data(path)
    atoms = ase_io.read(path, format="lammps-data", style="atomic")
    assert len(atoms) == foam.solid_mask.sum()
    np.testing.assert_allclose(atoms.cell.lengths(), foam.params.box_length)
    np.testing.assert_allclose(atoms.positions, foam.solid_positions, atol=1e-5)
