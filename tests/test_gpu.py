"""The CuPy backend must agree with the CPU backends (and the thesis scripts).

Everything here needs CuPy and a working CUDA device and is skipped otherwise
(e.g. in CI). Run locally with ``pip install -e ".[test,gpu]"``; on machines
without a system CUDA toolkit also install ``cupy-cuda12x[ctk]``.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from nanofoams import FoamParameters, GaussianRandomField, generate, lattice_points
from nanofoams.backends import _kernels, get_backend
from nanofoams.cli import main
from nanofoams.io import lammps

from conftest import LEGACY_KIND, Golden, requires_gpu

pytestmark = requires_gpu

KINDS = ["sc", "bcc", "fcc"]


def golden_field(g: Golden) -> GaussianRandomField:
    return GaussianRandomField(g.directions, g.phases, period=g.box)


def random_field(h2=54, period=10.0, waves=7, seed=0) -> GaussianRandomField:
    params = FoamParameters(
        "sc", period / 10, 10, 0.3, h2=h2, n_waves=waves * 1000, seed=seed
    )
    f = GaussianRandomField.from_parameters(params)
    return GaussianRandomField(f.directions, f.phases[:, :waves], period=period)


# --- against the legacy (thesis) outputs -------------------------------------


def test_points_match_legacy(golden: Golden):
    f = golden_field(golden)(golden.positions, backend="cupy")
    np.testing.assert_allclose(f, golden.f, atol=5e-5)


def test_lattice_matches_legacy(golden: Golden):
    p = golden.params
    f = golden_field(golden).on_lattice(
        LEGACY_KIND[p["lattice"]], p["a0"], p["cells"], backend="cupy"
    )
    np.testing.assert_allclose(f, golden.f, atol=5e-5)


# --- against the CPU backends ------------------------------------------------


def test_points_match_cpu():
    field = random_field(h2=161, waves=13)
    x = np.random.default_rng(3).uniform(-20, 20, size=(300, 3))
    ref = field(x, backend="direct")
    np.testing.assert_allclose(field(x, backend="cupy"), ref, atol=1e-10)
    np.testing.assert_allclose(
        field(x, backend="cupy"), field(x, backend="collapsed"), atol=1e-12
    )


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize(
    ("h2", "period_cells", "cells"),
    [
        (54, 8, 8),  # box = one period
        (54, 4, 12),  # box = 3 periods (tiling on the device)
        (161, 3, 6),  # heavy aliasing: many directions per grid index
        (1, 1, 2),  # degenerate 1-cell period: everything in one bin
    ],
)
def test_lattice_is_exact(kind, h2, period_cells, cells):
    a0 = 1.7
    field = random_field(h2=h2, period=period_cells * a0, waves=5, seed=h2)
    ref = field(lattice_points(kind, a0, cells), backend="direct")
    gpu = field.on_lattice(kind, a0, cells, backend="cupy")
    np.testing.assert_allclose(gpu, ref, atol=1e-9)
    np.testing.assert_allclose(
        gpu, field.on_lattice(kind, a0, cells, backend="fft"), atol=1e-12
    )


@pytest.mark.parametrize("kind", KINDS)
def test_generate_matches_cpu(kind):
    params = FoamParameters(kind, 2.0, 6, 0.3, h2=14, n_waves=480, seed=5)
    ref = generate(params, backend="direct")
    gpu = generate(params, backend="cupy")
    np.testing.assert_allclose(gpu.f, ref.f, atol=1e-9)
    np.testing.assert_array_equal(gpu.types, ref.types)
    np.testing.assert_array_equal(gpu.positions, ref.positions)


def test_generate_from_ligament_diameter():
    kwargs = dict(
        lattice="bcc",
        lattice_parameter=3.303,
        cells=20,
        solid_fraction=0.35,
        seed=11,
    )
    ref = generate(ligament_diameter=12.0, **kwargs, backend="fft")
    gpu = generate(ligament_diameter=12.0, **kwargs, backend="cupy")
    np.testing.assert_allclose(gpu.f, ref.f, atol=1e-9)
    np.testing.assert_array_equal(gpu.types, ref.types)


# --- the GPU-specific code paths ---------------------------------------------


def test_scatter_add_accumulates_duplicates():
    """Many directions on the same grid index must add up (complex values)."""
    import cupy as cp

    rng = np.random.default_rng(0)
    idx = tuple(rng.integers(0, 3, size=(3, 500)))
    values = rng.normal(size=500) + 1j * rng.normal(size=500)

    ref = np.zeros((3, 3, 3), dtype=complex)
    np.add.at(ref, idx, values)
    grid = cp.zeros((3, 3, 3), dtype=cp.complex128)
    _kernels._scatter_add(
        grid, tuple(cp.asarray(i) for i in idx), cp.asarray(values), cp
    )
    np.testing.assert_allclose(cp.asnumpy(grid), ref, atol=1e-12)


def test_kernels_return_device_arrays_backend_returns_host_arrays():
    import cupy as cp

    field = random_field(h2=9, waves=2)
    amps = _kernels.collapse(field.phases, xp=cp)
    assert isinstance(amps, cp.ndarray) and amps.dtype == cp.complex128

    x = np.random.default_rng(1).uniform(0, 10, size=(10, 3))
    f = field(x, backend="cupy")
    assert type(f) is np.ndarray and f.dtype == np.float64 and f.shape == (10,)
    g = field.on_lattice("fcc", 1.0, 10, backend="cupy")
    assert type(g) is np.ndarray and g.dtype == np.float64 and g.shape == (4000,)


def test_batching_does_not_change_result():
    field = random_field(h2=54, waves=3)
    x = np.random.default_rng(0).uniform(0, 10, size=(101, 3))
    a = field(x, backend="cupy", batch_size=1)
    b = field(x, backend="cupy", batch_size=7)
    c = field(x, backend="cupy")
    np.testing.assert_allclose(a, c, atol=1e-12)
    np.testing.assert_allclose(b, c, atol=1e-12)


def test_on_lattice_rejects_incommensurate_period():
    field = random_field(period=10.0)
    with pytest.raises(ValueError, match="integer number of lattice parameters"):
        field.on_lattice("sc", 3.0, 9, backend="cupy")
    with pytest.raises(ValueError, match="multiple of the field period"):
        field.on_lattice("sc", 1.0, 15, backend="cupy")


def test_no_deprecation_warnings():
    field = random_field(h2=161, period=3 * 1.7, waves=5)
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        field.on_lattice("bcc", 1.7, 6, backend="cupy")
        field(np.zeros((4, 3)), backend="cupy")


def test_backend_module_direct_call():
    """`get_backend('cupy')` honours the documented backend interface."""
    mod = get_backend("cupy")
    field = random_field(h2=14, waves=4)
    x = np.random.default_rng(2).uniform(0, 10, size=(50, 3))
    np.testing.assert_allclose(
        mod.evaluate(x, field.wavevectors, field.phases),
        field(x, backend="direct"),
        atol=1e-10,
    )


def test_large_lattice():
    """A sample big enough that the GPU path is the one you'd use in practice."""
    params = FoamParameters("fcc", 4.08, 60, 0.3, h2=54, n_waves=4800, seed=3)
    gpu = generate(params, backend="cupy")
    cpu = generate(params, backend="fft")
    assert gpu.f.shape == (4 * 60**3,)
    np.testing.assert_allclose(gpu.f, cpu.f, atol=1e-9)
    np.testing.assert_array_equal(gpu.types, cpu.types)


# --- CLI ---------------------------------------------------------------------


def test_cli_generate_with_cupy(tmp_path):
    config = tmp_path / "small.toml"
    config.write_text(
        'lattice = "bcc"\nlattice_parameter = 3.303\ncells = 8\n'
        "solid_fraction = 0.35\nh2 = 14\nn_waves = 480\nseed = 7\n"
    )
    out_gpu, out_cpu = tmp_path / "gpu", tmp_path / "cpu"
    assert (
        main(["generate", str(config), "-o", str(out_gpu), "--backend", "cupy", "-q"])
        == 0
    )
    assert (
        main(["generate", str(config), "-o", str(out_cpu), "--backend", "fft", "-q"])
        == 0
    )
    gpu = lammps.read_data(out_gpu.with_suffix(".data"))
    cpu = lammps.read_data(out_cpu.with_suffix(".data"))
    np.testing.assert_array_equal(gpu["id"], cpu["id"])
