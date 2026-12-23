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


# ---------------------------------------------------------------- Phase 2 scenario settings

def _pair(seed=8, **overrides):
    base = gp.simulate(_customers(), 100.0, CFG, seed=seed)
    alt = gp.simulate(_customers(), 100.0, {**CFG, **overrides}, seed=seed)
    return base, alt


SCENARIO_SETTINGS = [{"trend_by_baseline": 0.1}, {"time_scale": "logit"},
                     {"effect_by_eligibility": 0.1}, {"effect_decay": 0.8},
                     {"shock_size": 0.3}, {"shock_size": 0.3, "shock_target": "treated"},
                     {"spillover_share": 0.3}]


@pytest.mark.parametrize("overrides", SCENARIO_SETTINGS)
def test_scenarios_share_the_baseline_markets_and_assignment(overrides):
    (a, _), (b, _) = _pair(**overrides)
    for col in ["treated", "population", "eligibility_score", "baseline_propensity"]:
        pd.testing.assert_series_equal(a[col], b[col])


def test_differential_trend_adds_exactly_the_documented_term():
    (a, ta), (b, tb) = _pair(trend_by_baseline=0.1)
    base = a.groupby("geo_id")["baseline_propensity"].first()
    z = ((base - base.mean()) / base.std(ddof=0)).loc[a["geo_id"]].to_numpy()
    frac = (a["week"] - 1) / (CFG["n_weeks"] - 1)
    np.testing.assert_allclose(tb["true_y0"] - ta["true_y0"], 0.1 * base.mean() * z * frac)


def test_logit_time_scale_gives_parallel_log_odds_not_parallel_rates():
    quiet = {"noise_sd": 0.0, "week_shock_sd": 0.0}
    rate, _ = gp.simulate(_customers(), 100.0, {**CFG, **quiet}, seed=9)
    _, t_rate = gp.simulate(_customers(), 100.0, {**CFG, **quiet}, seed=9)
    _, t_logit = gp.simulate(_customers(), 100.0, {**CFG, **quiet, "time_scale": "logit"}, seed=9)

    def change(truth, f):          # week 40 minus week 10, per market
        y = truth.pivot(index="geo_id", columns="week", values="true_y0")
        return f(y[40]) - f(y[10])

    lo = lambda p: np.log(p / (1 - p))
    assert np.ptp(change(t_rate, lambda p: p)) < 1e-15          # rates move in parallel
    assert np.ptp(change(t_logit, lo)) < 1e-12                  # log-odds move in parallel
    assert np.ptp(change(t_logit, lambda p: p)) > 1e-5          # ... but rates do not


def test_temporary_effect_decays_geometrically():
    _, (b, tb) = _pair(effect_decay=0.5)
    eff = tb.assign(week=b["week"]).pivot(index="geo_id", columns="week", values="true_treatment_effect")
    s = CFG["treatment_start"]
    np.testing.assert_allclose(eff[s + 3], eff[s] * 0.5 ** 3)
    np.testing.assert_allclose(eff[s - 1], eff[s])


@pytest.mark.parametrize("target", ["random", "treated"])
def test_market_shock_hits_one_market_after_launch_only(target):
    (a, ta), (b, tb) = _pair(seed=10, shock_size=0.3, shock_target=target)
    d = (tb["true_y0"] - ta["true_y0"]).to_numpy()
    hit = a.loc[d != 0, "geo_id"].unique()
    assert len(hit) == 1
    assert (a.loc[d != 0, "post"] == 1).all()
    level = (a["baseline_propensity"] + ta["geo_effect"])[a["geo_id"] == hit[0]].iloc[0]
    assert np.abs(d[d != 0]) == pytest.approx(0.3 * level)
    if target == "treated":
        assert a.loc[a["geo_id"] == hit[0], "treated"].iloc[0] == 1 and (d[d != 0] > 0).all()


def test_spillover_reaches_only_post_launch_controls_and_leaves_att_unchanged():
    (a, ta), (b, tb) = _pair(spillover_share=0.3)
    cell = (b["treated"] == 0) & (b["post"] == 1)
    np.testing.assert_allclose(tb.loc[cell, "true_spillover"], 0.3 * tb.loc[cell, "true_treatment_effect"])
    assert (tb.loc[~cell, "true_spillover"] == 0).all()
    att_a, att_b = gp.att(a, ta), gp.att(b, tb)
    assert att_b["equal"] == pytest.approx(att_a["equal"])
    assert att_b["did_contrast_with_spillover"] == pytest.approx(att_b["equal"] - att_b["spillover_on_controls"])


def test_effect_by_eligibility_makes_selected_markets_respond_more():
    _, (b, tb) = _pair(effect_by_eligibility=0.2)
    first = b.assign(eff=tb["true_treatment_effect"]).groupby("geo_id").first()
    assert np.corrcoef(first["eligibility_score"], first["eff"] / first["baseline_propensity"])[0, 1] > 0.9


def test_invalid_scenario_settings_are_rejected():
    for bad in [{"time_scale": "log"}, {"shock_target": "control"}, {"effect_decay": 0.0},
                {"spillover_share": 1.5}]:
        with pytest.raises(ValueError):
            gp.load_config(None, **bad)
