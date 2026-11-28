from __future__ import annotations

import math

import numpy as np
import pytest

from nanofoams import FoamParameters, GaussianRandomField, predict

from conftest import Golden, from_golden


def test_matches_legacy_log_except_surface(golden: Golden):
    """Every quantity of the legacy log is reproduced, except S (bug fixed)."""
    m = predict(from_golden(golden))
    log = golden.log
    rel = 1e-5  # legacy computed in float32
    assert m.q0 == pytest.approx(log["q0"], rel=rel)
    assert m.xi == pytest.approx(log["xi"], rel=rel)
    assert m.ligament_diameter == pytest.approx(
        log["L_mean (mean ligament diameter)"], rel=rel
    )
    assert m.gaussian_curvature == pytest.approx(
        log["k_g (gaussian curvature)"], rel=1e-4, abs=1e-9
    )
    assert m.mean_curvature == pytest.approx(
        log["k_m (mean curvature)"], rel=1e-4, abs=1e-9
    )
    assert m.genus_density == pytest.approx(
        log["G_v (genus per unit volume)"], rel=1e-4, abs=1e-12
    )
    assert m.genus_per_ligament_volume == pytest.approx(
        log["g_v (Reduced genus per unit volume)"], rel=1e-4, abs=1e-9
    )

    # The legacy log used exp(-xi/2) instead of exp(-xi^2/2):
    legacy_s = 2 * m.q0 / (math.pi * math.sqrt(3)) * math.exp(-m.xi / 2)
    assert log["S (surface to volume ratio)"] == pytest.approx(legacy_s, rel=1e-4)


def test_internal_consistency():
    p = FoamParameters("bcc", 3.303, 100, 0.3, h2=54, seed=0)
    m = predict(p)
    assert m.reduced_genus_density == pytest.approx(
        m.genus_density / m.surface_density**3
    )
    assert m.solid_surface_density == pytest.approx(m.surface_density / 0.3)
    assert m.ligament_spacing == pytest.approx(1.23 * 2 * math.pi / m.q0)
    assert m.as_dict()["surface_density"] == m.surface_density


def test_phase_symmetry():
    """phi <-> 1 - phi swaps solid and pores: xi and <H> flip sign, rest equal."""
    kw = dict(lattice="sc", lattice_parameter=1.0, cells=50, h2=54, seed=0)
    a = predict(FoamParameters(**kw, solid_fraction=0.3))
    b = predict(FoamParameters(**kw, solid_fraction=0.7))
    assert a.xi == pytest.approx(-b.xi)
    assert a.mean_curvature == pytest.approx(-b.mean_curvature)
    assert a.surface_density == pytest.approx(b.surface_density)
    assert a.gaussian_curvature == pytest.approx(b.gaussian_curvature)
    assert a.genus_density == pytest.approx(b.genus_density)


def test_signs():
    """Low solid fraction: convex ligaments (<H> > 0), many handles (G_V > 0)."""
    m = predict(FoamParameters("sc", 1.0, 50, 0.3, h2=54, seed=0))
    assert m.mean_curvature > 0
    assert m.gaussian_curvature < 0
    assert m.genus_density > 0
    # At |xi| > 1 (phi < 0.159, near percolation) the topology changes sign.
    m = predict(FoamParameters("sc", 1.0, 50, 0.1, h2=54, seed=0))
    assert m.genus_density < 0


@pytest.mark.parametrize("phi", [0.3, 0.5])
def test_surface_density_matches_measurement(phi):
    """Marching-cubes area, averaged over realisations, within 3% of theory."""
    pytest.importorskip("skimage")
    from nanofoams.measure import measure

    measured, predicted = [], []
    for seed in range(6):
        p = FoamParameters("sc", 1.0, 96, phi, h2=54, n_waves=10_000, seed=seed)
        m = measure(GaussianRandomField.from_parameters(p), p.xi, resolution=96)
        measured.append(m.surface_density)
        predicted.append(predict(p).surface_density)
        assert m.solid_fraction == pytest.approx(phi, abs=0.05)
    assert np.mean(measured) == pytest.approx(np.mean(predicted), rel=0.03)


# Soyarslan et al., Acta Mater. 149 (2018), Table 1:
# phi_B, xi, S*L~, S_B*L~, <k_g>*L~^2, <k_m>*L~
SOYARSLAN_TABLE_1 = [
    (0.1, -1.2816, 1.2496, 12.4959, 6.3945, 3.5834),
    (0.2, -0.8416, 1.9934, 9.9670, -2.9035, 2.3533),
    (0.3, -0.5244, 2.4757, 8.2522, -7.2170, 1.4663),
    (0.4, -0.2533, 2.7509, 6.8771, -9.3156, 0.7084),
    (0.5, 0.0, 2.8406, 5.6811, -9.9545, 0.0),
    (0.6, 0.2533, 2.7509, 4.5848, -9.3156, -0.7084),
    (0.7, 0.5244, 2.4757, 3.5366, -7.2170, -1.4663),
    (0.8, 0.8416, 1.9934, 2.4917, -2.9035, -2.3533),
    (0.9, 1.2816, 1.2496, 1.3884, 6.3945, -3.5834),
]


@pytest.mark.parametrize(("phi", "xi", "s", "s_b", "k_g", "k_m"), SOYARSLAN_TABLE_1)
def test_soyarslan_table_1(phi, xi, s, s_b, k_g, k_m):
    m = predict(FoamParameters("sc", 1.0, 40, phi, h2=54, seed=0))
    lt = m.ligament_spacing
    tol = dict(rel=2e-4, abs=2e-4)  # the table has 4 decimals
    assert m.xi == pytest.approx(xi, **tol)
    assert m.surface_density * lt == pytest.approx(s, **tol)
    assert m.solid_surface_density * lt == pytest.approx(s_b, **tol)
    assert m.gaussian_curvature * lt**2 == pytest.approx(k_g, **tol)
    assert m.mean_curvature * lt == pytest.approx(k_m, **tol)


def test_soyarslan_eq_16_scaled_genus():
    for phi in (0.2, 0.3, 0.5):
        m = predict(FoamParameters("sc", 1.0, 40, phi, h2=54, seed=0))
        eq16 = (
            2 * math.pi * 1.23**3 / (3 * math.sqrt(3))
            * (1 - m.xi**2) * math.exp(-(m.xi**2) / 2)
        )  # fmt: skip
        assert m.scaled_genus_density == pytest.approx(eq16)


def test_reduced_genus_value_and_thesis_slip():
    """At phi = 0.3, G_V/S^3 = 0.0937 (from Soyarslan eqs. 12, 15); the thesis
    expression (3 pi/32)(1 - xi^2) exp(xi^2/2) gives 0.245 instead."""
    m = predict(FoamParameters("sc", 1.0, 40, 0.3, h2=54, seed=0))
    assert m.reduced_genus_density == pytest.approx(0.0937, abs=1e-4)
    thesis = 3 * math.pi / 32 * (1 - m.xi**2) * math.exp(m.xi**2 / 2)
    assert thesis == pytest.approx(0.245, abs=1e-3)
