"""Statistical properties of the generated field (Soyarslan et al. 2018, Sec. 2)."""

from __future__ import annotations

import numpy as np
import pytest

from nanofoams import FoamParameters, GaussianRandomField, generate
from nanofoams.backends import _kernels
from nanofoams.measure import sample_grid


def grid_field(h2=54, res=32, seed=0, waves=5000):
    p = FoamParameters("sc", 1.0, res, 0.3, h2=h2, n_waves=waves, seed=seed)
    field = GaussianRandomField.from_parameters(p)
    return field, sample_grid(field, res)[:-1, :-1, :-1]


def test_spatial_autocorrelation_is_the_power_spectrum():
    """Over one full period, <f(x) f(x+r)>_x = sum_d |A_d|^2/2 cos(q_d . r)."""
    field, f = grid_field()
    amps = _kernels.collapse(field.phases)
    h = field.period / f.shape[0]
    rng = np.random.default_rng(0)
    for lag in rng.integers(0, f.shape[0], size=(10, 3)):
        measured = np.mean(f * np.roll(f, shift=tuple(-lag), axis=(0, 1, 2)))
        r = lag * h
        expected = np.sum(np.abs(amps) ** 2 / 2 * np.cos(field.wavevectors @ r))
        assert measured == pytest.approx(expected, abs=1e-10)


def test_spatial_variance_is_near_one():
    """Per realisation, <f^2>_x = sum_d |A_d|^2 / 2, whose expectation is 1.

    Each |C_d|^2 is ~exponential, so with n_dir directions a single realisation
    fluctuates by ~1/sqrt(n_dir) (about 15% for H^2 = 54); average over seeds.
    """
    for seed in range(5):  # grid variance == spectral sum, exactly
        field, f = grid_field(seed=seed)
        spectral = (np.abs(_kernels.collapse(field.phases)) ** 2 / 2).sum()
        assert f.var() == pytest.approx(spectral, rel=1e-12)

    # Expectation over realisations (cheap: no grid needed).
    def phases(seed):
        p = FoamParameters("sc", 1.0, 32, 0.3, h2=54, n_waves=5000, seed=seed)
        return GaussianRandomField.from_parameters(p).phases

    spectral = [
        (np.abs(_kernels.collapse(phases(s))) ** 2 / 2).sum() for s in range(400)
    ]
    assert np.mean(spectral) == pytest.approx(1.0, abs=0.03)


def test_isotropic_correlation_is_sinc():
    """Orientation-averaged correlation coefficient is sin(q0 r)/(q0 r).

    Normalised by the realised variance, which fluctuates per realisation (see
    test_spatial_variance_is_near_one).
    """
    rng = np.random.default_rng(1)
    r_hat = rng.normal(size=(2000, 3))
    r_hat /= np.linalg.norm(r_hat, axis=1, keepdims=True)
    for seed in range(5):
        p = FoamParameters("sc", 1.0, 20, 0.3, h2=161, n_waves=9600, seed=seed)
        field = GaussianRandomField.from_parameters(p)
        amps = np.abs(_kernels.collapse(field.phases)) ** 2 / 2
        for q0r in [1.0, 2.5, 4.4934, 7.725]:  # incl. first minimum and maximum
            r = q0r / field.q0
            c = (amps * np.cos(r * r_hat @ field.wavevectors.T)).sum(axis=1).mean()
            assert c / amps.sum() == pytest.approx(np.sin(q0r) / q0r, abs=0.05)


def test_solid_fraction_over_realisations():
    params = [
        FoamParameters("bcc", 1.0, 20, 0.3, h2=54, n_waves=4800, seed=s)
        for s in range(10)
    ]
    fractions = [generate(p).measured_solid_fraction for p in params]
    assert np.mean(fractions) == pytest.approx(0.3, abs=0.015)
