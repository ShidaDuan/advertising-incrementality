import numpy as np
import pytest

from upliftlab import metrics


def _data(n=4000, seed=0):
    """RCT where the true effect is 0.10 for x > 0 and 0 otherwise."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    t = rng.integers(0, 2, n)
    y = (rng.random(n) < 0.1 + 0.1 * t * (x > 0)).astype(float)
    return x, t, y


def test_qini_curve_matches_brute_force():
    x, t, y = _data(500)
    xs, q = metrics.qini_curve(y, t, x)
    order = np.argsort(-x)
    for k in (50, 200, 500):
        top = order[:k]
        yt = y[top][t[top] == 1].sum()
        yc = y[top][t[top] == 0].sum()
        expected = (yt - yc * (t[top] == 1).sum() / (t[top] == 0).sum()) / len(y)
        assert q[k] == pytest.approx(expected)
        assert xs[k] == pytest.approx(k / len(y))


def test_qini_coefficient_orders_informative_random_and_perfect():
    x, t, y = _data()
    perfect = y * t - y * (1 - t)
    assert metrics.qini_coefficient(y, t, perfect) == pytest.approx(1.0)
    assert metrics.qini_coefficient(y, t, x) > 0.1
    assert metrics.qini_coefficient(y, t, -x) < -0.1
    # A constant score is one tie group: exactly the random line.
    assert metrics.qini_coefficient(y, t, np.zeros_like(x)) == pytest.approx(0.0, abs=1e-12)


def test_ties_do_not_depend_on_row_order():
    x, t, y = _data()
    rule = (x > 0).astype(float)
    perm = np.random.default_rng(1).permutation(len(y))
    a = metrics.qini_coefficient(y, t, rule)
    b = metrics.qini_coefficient(y[perm], t[perm], rule[perm])
    assert a == pytest.approx(b)


def test_uplift_at_k_recovers_true_effect():
    x, t, y = _data(n=200_000)
    assert metrics.uplift_at_k(y, t, x, 0.5) == pytest.approx(0.10, abs=0.01)


def test_auuc_zero_for_constant_score():
    x, t, y = _data()
    assert metrics.auuc(y, t, np.zeros_like(x)) == pytest.approx(0.0, abs=1e-12)


def test_weighted_qini_matches_unweighted_and_duplication():
    x, t, y = _data(2000)
    rule = (x > 0).astype(float)
    for score in (x, rule):
        order, last = metrics._sort(score)
        area, end = metrics._weighted_qini_area(y, t, np.ones(len(y)), order, last)
        p_order, p_last = metrics._sort(y * t - y * (1 - t))
        area_p, end_p = metrics._weighted_qini_area(y, t, np.ones(len(y)), p_order, p_last)
        assert (area - end / 2) / (area_p - end_p / 2) == pytest.approx(metrics.qini_coefficient(y, t, score))
    # integer weights are equivalent to duplicating rows
    w = np.random.default_rng(3).integers(0, 3, len(y)).astype(float)
    rep = np.repeat(np.arange(len(y)), w.astype(int))
    order, last = metrics._sort(x)
    area, end = metrics._weighted_qini_area(y, t, w, order, last)
    xd, qd = metrics.qini_curve(y[rep], t[rep], x[rep])
    assert area == pytest.approx(metrics._area(xd, qd))
