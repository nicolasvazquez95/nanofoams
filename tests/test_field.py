from __future__ import annotations

import math

import numpy as np
import pytest

from nanofoams import FoamParameters, GaussianRandomField, classify, miller_indices
from nanofoams.field import PORE, SOLID

from conftest import Golden, reference_field


def golden_field(g: Golden) -> GaussianRandomField:
    return GaussianRandomField(directions=g.directions, phases=g.phases, period=g.box)


def test_matches_legacy_output(golden: Golden):
    """Same directions + phases as the thesis run -> same field (float32 tol)."""
    f = golden_field(golden)(golden.positions)
    np.testing.assert_allclose(f, golden.f, atol=5e-5)


def test_matches_reference_formula_exactly(golden: Golden):
    f = golden_field(golden)(golden.positions, batch_size=7)
    ref = reference_field(
        golden.positions, golden.directions, golden.phases, golden.box
    )
    np.testing.assert_allclose(f, ref, rtol=0, atol=1e-10)


def test_classification_matches_legacy(golden: Golden):
    from scipy.special import erfinv

    xi = math.sqrt(2) * erfinv(2 * np.float32(golden.params["phi_b"]) - 1)
    types = classify(golden.f, xi)
    np.testing.assert_array_equal(types, golden.types)


def test_classify_convention():
    np.testing.assert_array_equal(
        classify(np.array([-1.0, 0.0, 0.5, 1.0]), 0.5), [SOLID, SOLID, PORE, PORE]
    )


def test_normalisation_uses_actual_wave_count():
    """All phases zero at x = 0: f = sqrt(2/N) * N = sqrt(2N), N = phases.size.

    The legacy TensorFlow version normalised with the *requested* N instead.
    """
    d = miller_indices(9)
    field = GaussianRandomField(d, np.zeros((len(d), 7)), period=10.0)
    assert field(np.zeros((1, 3)))[0] == pytest.approx(math.sqrt(2 * field.n_waves))


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_periodicity(axis):
    params = FoamParameters("sc", 1.0, 12, 0.3, h2=54, n_waves=480, seed=3)
    field = GaussianRandomField.from_parameters(params)
    rng = np.random.default_rng(0)
    x = rng.uniform(0, params.period, size=(200, 3))
    shift = np.zeros(3)
    shift[axis] = params.period
    np.testing.assert_allclose(field(x + shift), field(x), atol=1e-9)
    np.testing.assert_allclose(field(x + 3 * shift), field(x), atol=1e-9)


def test_wavevector_norm():
    params = FoamParameters("fcc", 4.08, 10, 0.4, h2=161, n_waves=960, seed=0)
    field = GaussianRandomField.from_parameters(params)
    norms = np.linalg.norm(field.wavevectors, axis=1)
    np.testing.assert_allclose(norms, params.q0)
    assert field.q0 == pytest.approx(params.q0)


def test_ensemble_statistics():
    """Over realisations, f(x) ~ N(0, 1) at any fixed point."""
    x = np.array([[0.3, 1.7, 2.2], [5.0, 5.0, 5.0]])
    samples = np.array(
        [
            GaussianRandomField.from_parameters(
                FoamParameters("sc", 1.0, 8, 0.5, h2=14, n_waves=240, seed=s)
            )(x)
            for s in range(600)
        ]
    )
    assert abs(samples.mean()) < 0.1
    assert samples.var() == pytest.approx(1.0, abs=0.12)


def test_reproducible_from_seed():
    kw = dict(lattice="sc", lattice_parameter=1.0, cells=6, solid_fraction=0.3, h2=9)
    x = np.random.default_rng(1).uniform(0, 6, size=(50, 3))
    f1 = GaussianRandomField.from_parameters(FoamParameters(**kw, seed=5))(x)
    f2 = GaussianRandomField.from_parameters(FoamParameters(**kw, seed=5))(x)
    f3 = GaussianRandomField.from_parameters(FoamParameters(**kw, seed=6))(x)
    np.testing.assert_array_equal(f1, f2)
    assert not np.allclose(f1, f3)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        (
            dict(directions=np.zeros((3, 2)), phases=np.zeros((3, 1)), period=1.0),
            "directions",
        ),
        (
            dict(directions=np.zeros((3, 3)), phases=np.zeros((2, 1)), period=1.0),
            "phases",
        ),
        (
            dict(directions=np.zeros((3, 3)), phases=np.zeros((3, 1)), period=0.0),
            "period",
        ),
    ],
)
def test_invalid_field(kwargs, match):
    with pytest.raises(ValueError, match=match):
        GaussianRandomField(**kwargs)


def test_unknown_backend():
    d = miller_indices(3)
    field = GaussianRandomField(d, np.zeros((len(d), 1)), period=1.0)
    with pytest.raises(ValueError, match="unknown backend"):
        field(np.zeros((1, 3)), backend="nope")
