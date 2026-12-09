"""Policy-value and observational estimators on simulated data with a known answer."""

import numpy as np
import pytest

from upliftlab import observational as obs
from upliftlab import policy


def _rct(n=200_000, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    t = rng.integers(0, 2, n)
    tau = 0.05 * (x > 0)  # only x > 0 responds
    y = (rng.random(n) < 0.1 + tau * t).astype(float)
    return x, t, y


def test_ipw_policy_value_is_unbiased():
    x, t, y = _rct()
    pi = (x > 0).astype(float)
    # E[pi * tau] = P(x > 0) * 0.05 = 0.025
    assert policy.value(pi, y, t) == pytest.approx(0.025, abs=0.003)
    assert policy.value(np.zeros_like(x), y, t) == 0.0


def test_top_share_selects_exact_count():
    pi = policy.top_share(np.arange(100.0), 0.3)
    assert pi.sum() == 30 and pi[-30:].sum() == 30


def test_confounded_sample_keeps_covariate_distribution():
    rng = np.random.default_rng(1)
    n = 400_000
    s = rng.normal(size=n)
    t = rng.integers(0, 2, n)
    keep, p = obs.confounded_sample(t, s, gamma=1.5, seed=2)
    assert keep.mean() == pytest.approx(0.5, abs=0.005)
    assert s[keep].mean() == pytest.approx(s.mean(), abs=0.01)  # profile x kept w.p. 1/2
    # treated share among kept units with high s should follow p(s)
    hi = keep & (s > 1)
    assert t[hi].mean() == pytest.approx(p[s > 1].mean(), abs=0.01)


def _confounded(n=20_000, seed=0, tau=0.08):
    """Binary outcome, confounding through x1; constant effect tau."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    e = 1 / (1 + np.exp(-1.2 * X[:, 0]))
    t = (rng.random(n) < e).astype(int)
    base = 1 / (1 + np.exp(-(-1.5 + 0.8 * X[:, 0] + 0.3 * X[:, 1])))
    y = (rng.random(n) < np.clip(base + tau * t, 0, 1)).astype(float)
    return X, t, y, tau


@pytest.mark.parametrize("name", ["regression", "matching", "ipw", "aipw", "dml_plr"])
def test_adjusted_estimators_remove_confounding(name):
    X, t, y, tau = _confounded()
    est, se = obs.ESTIMATORS[name](X, t, y)
    naive, _ = obs.naive(X, t, y)
    assert naive - tau > 0.1  # the naive comparison is badly biased
    assert abs(est - tau) < 4 * se  # adjusted estimate is consistent with the truth


def test_kish_ess():
    assert obs.kish_ess(np.ones(50)) == pytest.approx(50)
    assert obs.kish_ess(np.r_[np.ones(9), 0.0]) == pytest.approx(9)


def test_within_arm_variance_never_pairs_a_unit_with_itself():
    """Every score appears twice with opposite outcomes: each unit's twin must be its
    duplicate, giving variance 1/2. Pairing a unit with itself would give 0."""
    score = np.repeat(np.linspace(-2, 2, 500), 2)
    y = np.tile([0.0, 1.0], 500)
    assert np.all(obs.within_arm_sigma2(score, y) == 0.5)
