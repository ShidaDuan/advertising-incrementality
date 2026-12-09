import numpy as np
import pytest
from scipy import stats as sps

from upliftlab import stats


def test_diff_in_means_matches_welch_t_test():
    rng = np.random.default_rng(0)
    y1, y0 = rng.normal(1.0, 2.0, 3000), rng.normal(0.8, 1.0, 2000)
    res = stats.diff_in_means(y1, y0)
    welch = sps.ttest_ind(y1, y0, equal_var=False)
    assert res["diff"] == pytest.approx(y1.mean() - y0.mean())
    assert res["diff"] / res["se"] == pytest.approx(welch.statistic)


def test_ci_coverage_on_binary_outcome():
    rng = np.random.default_rng(1)
    hits = 0
    for _ in range(400):
        y1, y0 = rng.random(2000) < 0.06, rng.random(2000) < 0.05
        lo, hi = stats.diff_in_means(y1, y0)["ci"]
        hits += lo <= 0.01 <= hi
    assert 0.92 <= hits / 400 <= 0.98


def test_holm_is_monotone_and_bounded():
    p = np.array([0.01, 0.04, 0.03, 0.2])
    adj = stats.holm(p)
    assert np.all(adj >= p) and np.all(adj <= 1)
    assert adj[0] == pytest.approx(0.04)  # smallest p times 4


def test_cuped_reduces_variance_by_rho_squared():
    rng = np.random.default_rng(2)
    n = 200_000
    x = rng.normal(size=n)
    t = rng.integers(0, 2, n)
    y = 0.6 * x + 0.8 * rng.normal(size=n) + 0.1 * t  # corr(y, x) ~ 0.6
    res = stats.cuped(y, t, x)
    assert res["variance_reduction"] == pytest.approx(0.36, abs=0.01)
    assert res["diff_cuped"] == pytest.approx(0.1, abs=0.01)


def test_power_formulas_are_consistent():
    n = stats.n_per_arm(1.0, 1.0, effect=0.1)
    assert stats.mde(1.0, 1.0, n, n) == pytest.approx(0.1, rel=0.01)
