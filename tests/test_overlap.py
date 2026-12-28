"""Is three standard errors three standard errors? (§5.4)"""

from __future__ import annotations

import numpy as np
import pytest

from quant.math.stats.overlap import overlapping_t_stat

HORIZON = 21


def overlapping_noise(seed: int, sessions: int = 1500) -> np.ndarray:
    """Daily readings of a 21-session sum with no edge in it at all."""
    steps = np.random.default_rng(seed).normal(0, 1, sessions + HORIZON)
    return np.convolve(steps, np.ones(HORIZON), mode="valid")


def test_without_overlap_it_is_the_ordinary_statistic():
    values = np.random.default_rng(1).normal(0.1, 1, 400)
    plain = values.mean() / (values.std(ddof=1) / np.sqrt(values.size))
    assert overlapping_t_stat(values, 1) == pytest.approx(plain)


def test_noise_rarely_clears_three():
    """Ignoring the overlap, most of these pure-noise signals clear it."""
    cleared = [abs(overlapping_t_stat(overlapping_noise(s), HORIZON)) >= 3 for s in range(200)]
    ignoring = [abs(overlapping_t_stat(overlapping_noise(s), 1)) >= 3 for s in range(200)]
    assert np.mean(ignoring) > 0.4
    assert np.mean(cleared) < 0.05


def test_a_real_effect_still_clears_it():
    assert overlapping_t_stat(overlapping_noise(3) + 5.0, HORIZON) > 3


@pytest.mark.parametrize("values", [[], [1.0], [0.3] * 50])
def test_no_spread_is_no_evidence(values):
    assert overlapping_t_stat(np.array(values, dtype=np.float64), HORIZON) == 0.0
