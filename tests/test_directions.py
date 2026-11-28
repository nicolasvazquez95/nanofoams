from __future__ import annotations

import itertools
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from nanofoams.directions import (
    is_representable,
    miller_indices,
    n_directions,
    valid_h2,
)

LEGACY = Path(__file__).resolve().parents[1] / "legacy"


@pytest.fixture(scope="module")
def legacy_h_generator():
    sys.path.insert(0, str(LEGACY))
    try:
        import H_generator

        yield H_generator
    finally:
        sys.path.remove(str(LEGACY))


def brute_force_full_set(h2: int) -> set[tuple[int, int, int]]:
    m = math.isqrt(h2)
    r = range(-m, m + 1)
    return {v for v in itertools.product(r, r, r) if sum(c * c for c in v) == h2}


@pytest.mark.parametrize("h2", [1, 2, 3, 6, 9, 14, 54, 62, 161])
def test_half_set_covers_full_set(h2):
    v = miller_indices(h2)
    half = {tuple(int(c) for c in row) for row in v}
    assert len(half) == len(v)  # unique
    assert not any(tuple(-c for c in row) in half for row in half)  # no antipodes
    assert half | {tuple(-c for c in row) for row in half} == brute_force_full_set(h2)


@pytest.mark.parametrize(("h2", "expected"), [(54, 48), (62, 48), (161, 96), (3, 4)])
def test_known_counts(h2, expected):
    """Counts used in the thesis (H^2 = 54 -> 48 directions, 161 -> 96)."""
    assert n_directions(h2) == expected


def test_counts_match_legacy_generator(legacy_h_generator):
    for h2 in range(1, 301):
        legacy = len(legacy_h_generator.total_directions(h2, unpack=True))
        assert n_directions(h2) == legacy, h2


@pytest.mark.parametrize("h2", [7, 15, 23, 28, 60, 112])
def test_non_representable(h2):
    assert not is_representable(h2)
    assert n_directions(h2) == 0
    with pytest.raises(ValueError, match="sum of three squares"):
        miller_indices(h2)


def test_representability_agrees_with_enumeration():
    for h2 in range(1, 400):
        assert is_representable(h2) == (n_directions(h2) > 0)


@pytest.mark.parametrize("bad", [0, -4, 2.0, "9", True])
def test_invalid_input(bad):
    with pytest.raises(ValueError):
        miller_indices(bad)


def test_deterministic_and_read_only():
    a, b = miller_indices(54), miller_indices(54)
    np.testing.assert_array_equal(a, b)
    with pytest.raises(ValueError):
        a[0, 0] = 99


def test_valid_h2():
    v = valid_h2(500, min_directions=48)
    assert 54 in v and 161 in v
    assert all(n_directions(int(h)) >= 48 for h in v)
    assert 7 not in valid_h2(20)
