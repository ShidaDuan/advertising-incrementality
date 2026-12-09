"""Extensions: semi-synthetic estimands, PLR's target, CACE, and pooling baselines."""

import numpy as np
import pandas as pd
import pytest

from upliftlab import bayes, criteo
from upliftlab import observational as obs
from upliftlab import simulation as sim


def _pop(n=20_000, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "recency": rng.integers(1, 13, n), "history": rng.lognormal(5, 0.8, n),
        "mens": rng.integers(0, 2, n), "womens": rng.integers(0, 2, n),
        "newbie": rng.integers(0, 2, n),
        "zip_code": rng.choice(["Surburban", "Urban", "Rural"], n),
        "channel": rng.choice(["Web", "Phone", "Multichannel"], n)})
    return sim.population(df)


def test_estimands_without_selection_coincide():
    est = sim.estimands(_pop(), gamma=0.0)
    assert est["oate"] == pytest.approx(est["ate"])
    assert est["e_min"] == est["e_max"] == 0.5


def test_selection_does_not_change_ate_but_changes_oate():
    pop = _pop()
    a, b = sim.estimands(pop, gamma=0.0), sim.estimands(pop, gamma=1.0)
    assert b["ate"] == pytest.approx(a["ate"])
    assert b["oate"] < b["ate"] - 0.003  # effect grows with s, weights favor middle of s


def test_dml_plr_targets_overlap_weighted_ate():
    pop = _pop(seed=1)
    truth = sim.estimands(pop, gamma=1.0)
    X, t, y = sim.draw(pop, 100_000, gamma=1.0, seed=2)
    theta, se = obs.dml_plr(X, t, y)
    assert abs(theta - truth["oate"]) < 3 * se
    assert abs(theta - truth["ate"]) > 3 * se


def test_cace_equals_itt_over_compliance():
    rng = np.random.default_rng(0)
    n = 400_000
    t = (rng.random(n) < 0.8).astype(int)
    complier = rng.random(n) < 0.25
    d = t * complier  # one-sided non-compliance
    y = (rng.random(n) < 0.05 + 0.04 * d).astype(float)  # effect only through exposure
    res = criteo.cace(y, t, d)
    assert res["cace"] == pytest.approx(0.04, abs=3 * res["se"])
    assert res["itt"] == pytest.approx(0.01, abs=0.002)


def test_pooling_baselines():
    n0, y0, n1, y1 = np.array([100, 1000]), np.array([0, 10]), np.array([100, 1000]), np.array([2, 20])
    nop = bayes.no_pooling(n0, y0, n1, y1)
    assert nop["mean"] == pytest.approx([0.02, 0.01])
    assert np.all(nop["lo"] < nop["mean"]) and np.all(nop["hi"] > nop["mean"])  # zero cell OK
    cp = bayes.complete_pooling(n0, y0, n1, y1)
    assert cp["mean"] == pytest.approx(np.full(2, 22 / 1100 - 10 / 1100))
