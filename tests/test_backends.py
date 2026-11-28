"""All backends must agree with the reference (thesis) formula."""

from __future__ import annotations

import numpy as np
import pytest

from nanofoams import FoamParameters, GaussianRandomField, generate, lattice_points
from nanofoams.backends import BACKENDS, _kernels, get_backend

from conftest import Golden

CPU_BACKENDS = ["direct", "collapsed", "fft"]
LEGACY_KIND = {0: "sc", 1: "bcc", 2: "fcc"}

try:
    import cupy  # noqa: F401

    HAS_CUPY = True
except ImportError:
    HAS_CUPY = False

requires_gpu = pytest.mark.skipif(not HAS_CUPY, reason="CuPy / CUDA not available")


def golden_field(g: Golden) -> GaussianRandomField:
    return GaussianRandomField(g.directions, g.phases, period=g.box)


def random_field(h2=54, period=10.0, waves=7, seed=0) -> GaussianRandomField:
    params = FoamParameters(
        "sc", period / 10, 10, 0.3, h2=h2, n_waves=waves * 1000, seed=seed
    )
    f = GaussianRandomField.from_parameters(params)
    return GaussianRandomField(f.directions, f.phases[:, :waves], period=period)


def test_registry():
    assert set(BACKENDS) == {"direct", "collapsed", "fft", "cupy"}


@pytest.mark.parametrize("backend", CPU_BACKENDS)
def test_points_match_legacy(golden: Golden, backend):
    f = golden_field(golden)(golden.positions, backend=backend)
    np.testing.assert_allclose(f, golden.f, atol=5e-5)


@pytest.mark.parametrize("backend", CPU_BACKENDS)
def test_lattice_matches_legacy(golden: Golden, backend):
    p = golden.params
    f = golden_field(golden).on_lattice(
        LEGACY_KIND[p["lattice"]], p["a0"], p["cells"], backend=backend
    )
    np.testing.assert_allclose(f, golden.f, atol=5e-5)


def test_collapse_identity_at_random_points():
    field = random_field(h2=161, waves=13)
    x = np.random.default_rng(3).uniform(-20, 20, size=(300, 3))
    ref = field(x, backend="direct")
    np.testing.assert_allclose(field(x, backend="collapsed"), ref, atol=1e-10)
    np.testing.assert_allclose(field(x, backend="fft"), ref, atol=1e-10)


@pytest.mark.parametrize("kind", ["sc", "bcc", "fcc"])
@pytest.mark.parametrize(
    ("h2", "period_cells", "cells"),
    [
        (54, 8, 8),  # box = one period
        (54, 4, 12),  # box = 3 periods (tiling)
        (161, 3, 6),  # |h| up to 12 >> p = 3: heavy aliasing, still exact
        (1, 1, 2),  # degenerate 1-cell period
    ],
)
def test_fft_is_exact_on_lattice(kind, h2, period_cells, cells):
    a0 = 1.7
    field = random_field(h2=h2, period=period_cells * a0, waves=5, seed=h2)
    ref = field(lattice_points(kind, a0, cells), backend="direct")
    fft = field.on_lattice(kind, a0, cells, backend="fft")
    np.testing.assert_allclose(fft, ref, atol=1e-9)


def test_on_lattice_rejects_incommensurate_period():
    field = random_field(period=10.0)
    with pytest.raises(ValueError, match="integer number of lattice parameters"):
        field.on_lattice("sc", 3.0, 9, backend="fft")
    with pytest.raises(ValueError, match="multiple of the field period"):
        field.on_lattice("sc", 1.0, 15, backend="fft")
    # The point-wise backends do not need commensurability.
    assert field.on_lattice("sc", 3.0, 3, backend="collapsed").shape == (27,)


@pytest.mark.parametrize("backend", CPU_BACKENDS)
def test_generate_agrees_across_backends(backend):
    params = FoamParameters("bcc", 2.0, 6, 0.3, h2=14, n_waves=480, seed=5)
    ref = generate(params, backend="direct")
    foam = generate(params, backend=backend)
    np.testing.assert_allclose(foam.f, ref.f, atol=1e-9)
    np.testing.assert_array_equal(foam.types, ref.types)


def test_batching_does_not_change_result():
    field = random_field(h2=54, waves=3)
    x = np.random.default_rng(0).uniform(0, 10, size=(101, 3))
    for backend in ["direct", "collapsed"]:
        a = field(x, backend=backend, batch_size=1)
        b = field(x, backend=backend, batch_size=1000)
        np.testing.assert_allclose(a, b, atol=1e-12)


def test_kernels_are_array_module_agnostic():
    """The GPU backend reuses these kernels with xp=cupy; check the xp plumbing
    with a NumPy stand-in that records calls."""

    class Recorder:
        def __init__(self):
            self.used = set()

        def __getattr__(self, name):
            self.used.add(name)
            return getattr(np, name)

    xp = Recorder()
    field = random_field(h2=9, waves=2)
    amps = _kernels.collapse(field.phases, xp=xp)
    x = np.random.default_rng(1).uniform(0, 10, size=(10, 3))
    out = _kernels.evaluate_points(x, field.wavevectors, amps, xp=xp)
    np.testing.assert_allclose(out, field(x, backend="direct"), atol=1e-10)
    assert {"asarray", "exp", "cos", "abs", "angle"} <= xp.used


def test_cupy_backend_reports_missing_dependency():
    if HAS_CUPY:
        pytest.skip("CuPy is installed")
    with pytest.raises(ImportError, match="CuPy"):
        get_backend("cupy").evaluate(
            np.zeros((1, 3)), np.ones((1, 3)), np.zeros((1, 1))
        )


@requires_gpu
def test_cupy_matches_direct():  # pragma: no cover - needs a GPU
    params = FoamParameters("fcc", 1.0, 8, 0.4, h2=54, n_waves=480, seed=2)
    ref = generate(params, backend="direct")
    gpu = generate(params, backend="cupy")
    np.testing.assert_allclose(gpu.f, ref.f, atol=1e-9)
    field = GaussianRandomField.from_parameters(params)
    x = np.random.default_rng(0).uniform(0, 8, size=(200, 3))
    np.testing.assert_allclose(
        field(x, backend="cupy"), field(x, backend="direct"), atol=1e-9
    )
