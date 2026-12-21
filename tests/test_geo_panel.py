"""Semi-synthetic geographic panel: reproducibility, assignment, ground truth, leakage."""

import numpy as np
import pandas as pd
import pytest

from upliftlab.quasi import did
from upliftlab.quasi import geo_panel as gp


def _customers(n=5_000, seed=0):
    """Stand-in for calibrated Hillstrom customers (tests do not download data)."""
    rng = np.random.default_rng(seed)
    s = rng.normal(size=n)
    return pd.DataFrame({"l0": -5.2 + 0.3 * s + rng.normal(0, 0.3, n), "s": s})


CFG = gp.load_config(None)


def test_same_seed_same_panel_different_seed_different_panel():
    a, ta = gp.simulate(_customers(), 100.0, CFG, seed=1)
    b, tb = gp.simulate(_customers(), 100.0, CFG, seed=1)
    c, _ = gp.simulate(_customers(), 100.0, CFG, seed=2)
    pd.testing.assert_frame_equal(a, b)
    pd.testing.assert_frame_equal(ta, tb)
    assert not a["conversion_count"].equals(c["conversion_count"])


def test_assignment_and_panel_shape():
    panel, _ = gp.simulate(_customers(), 100.0, CFG, seed=3)
    assert len(panel) == CFG["n_geos"] * CFG["n_weeks"]
    assert panel.groupby("geo_id")["treated"].first().sum() == CFG["n_treated"]
    assert (panel["post"] == (panel["week"] >= CFG["treatment_start"])).all()
    assert (panel["treatment"] == panel["treated"] * panel["post"]).all()
    # Market-level attributes are constant within a market.
    assert (panel.groupby("geo_id")[["treated", "population", "eligibility_score"]].nunique() == 1).all().all()


def test_estimator_frame_contains_no_ground_truth():
    panel, truth = gp.simulate(_customers(), 100.0, CFG, seed=4)
    assert list(panel.columns) == gp.PANEL_COLUMNS
    assert not set(panel.columns) & (set(truth.columns) - {"geo_id", "week"})


def test_ground_truth_is_consistent_and_rates_are_probabilities():
    panel, truth = gp.simulate(_customers(), 100.0, CFG, seed=5)
    np.testing.assert_allclose(truth["true_y1"] - truth["true_y0"], truth["true_treatment_effect"])
    assert truth["true_y0"].min() > 0 and truth["true_y1"].max() < 1
    assert panel["conversion_rate"].between(0, 1).all()
    # Expected outcome decomposes into its documented components.
    base = panel["baseline_propensity"]
    parts = base + truth["geo_effect"] + truth["trend"] + truth["seasonality"] + truth["week_shock"] + truth["noise"]
    np.testing.assert_allclose(truth["true_y0"], parts)
    att = gp.att(panel, truth)
    assert att["equal"] == pytest.approx(truth.loc[panel["treatment"] == 1, "true_treatment_effect"].mean())


def test_zero_effect_setting_gives_exactly_zero_truth():
    _, truth = gp.simulate(_customers(), 100.0, {**CFG, "effect_logit": 0.0}, seed=6)
    assert (truth["true_treatment_effect"] == 0).all()


def test_pre_treatment_variables_do_not_depend_on_the_campaign():
    """Assignment, eligibility, baseline and Y(0) are identical whatever the effect size,
    so no post-treatment information enters them."""
    a, ta = gp.simulate(_customers(), 100.0, {**CFG, "effect_logit": 0.0}, seed=7)
    b, tb = gp.simulate(_customers(), 100.0, {**CFG, "effect_logit": 1.0}, seed=7)
    for col in ["treated", "eligibility_score", "baseline_propensity", "population"]:
        pd.testing.assert_series_equal(a[col], b[col])
    pd.testing.assert_series_equal(ta["true_y0"], tb["true_y0"])


def test_invalid_config_is_rejected():
    with pytest.raises(ValueError, match="unknown config keys"):
        gp.load_config(None, n_markets=30)
    with pytest.raises(ValueError, match="treatment_start"):
        gp.load_config(None, treatment_start=1)
    with pytest.raises(ValueError, match="treated"):
        gp.load_config(None, n_treated=30)
    with pytest.raises(ValueError, match="left \\(0, 1\\)"):
        gp.simulate(_customers(), 100.0, {**CFG, "noise_sd": 5.0}, seed=0)


def test_stochastic_did_is_unbiased_under_the_null():
    """Seeded simulation check (not a deterministic unit test): with no campaign effect and
    valid parallel trends, the mean DiD over 60 panels is within 4 MC SEs of zero."""
    cfg = {**CFG, "effect_logit": 0.0}
    est = [did.did_market_level(gp.simulate(_customers(), 100.0, cfg, seed=s)[0])["estimate"]
           for s in range(60)]
    assert abs(np.mean(est)) < 4 * np.std(est, ddof=1) / np.sqrt(len(est))
