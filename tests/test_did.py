"""Difference-in-differences on deterministic toy panels with known answers."""

import numpy as np
import pandas as pd
import pytest

from upliftlab.quasi import did


# Noise-free toy data fit exactly, so the SE is sqrt(~0) and statsmodels warns; only
# point estimates are checked in these tests.
exact_fit = pytest.mark.filterwarnings("ignore:invalid value encountered in sqrt")


def _toy(tau=(0.03, 0.03), trend=0.01, gap=0.05, n_weeks=6, start=4, population=None):
    """Two treated and two control markets; exact parallel trends, no noise.
    y = level_g + trend * week + tau_g * D."""
    levels = [0.10 + gap, 0.12 + gap, 0.10, 0.12]
    taus = list(tau) + [0.0, 0.0]
    population = population or [1, 1, 1, 1]
    rows = []
    for g in range(4):
        for w in range(1, n_weeks + 1):
            tr, post = int(g < 2), int(w >= start)
            rows.append({"geo_id": g, "week": w, "treated": tr, "post": post,
                         "treatment": tr * post, "population": population[g],
                         "treatment_start": start,
                         "conversion_rate": levels[g] + trend * w + taus[g] * tr * post})
    return pd.DataFrame(rows)


def test_two_by_two_by_hand():
    # treated: pre 0.10 -> post 0.15; control: pre 0.08 -> post 0.10. DiD = 0.05 - 0.02.
    p = pd.DataFrame({"geo_id": [0, 0, 1, 1], "week": [1, 2, 1, 2], "treated": [1, 1, 0, 0],
                      "post": [0, 1, 0, 1], "treatment": [0, 1, 0, 0],
                      "conversion_rate": [0.10, 0.15, 0.08, 0.10]})
    out = did.naive_and_did(p)
    assert out["did_2x2"] == pytest.approx(0.03)
    assert out["before_after"] == pytest.approx(0.05)
    assert out["treated_vs_control_post"] == pytest.approx(0.05)


@exact_fit
def test_all_did_estimators_recover_a_known_effect_and_naive_ones_do_not():
    p = _toy()
    naive = did.naive_and_did(p)
    assert naive["did_2x2"] == pytest.approx(0.03)
    # Before-after picks up the trend: 3 post weeks vs 3 pre weeks are 3 weeks apart.
    assert naive["before_after"] == pytest.approx(0.03 + 0.01 * 3)
    assert naive["treated_vs_control_post"] == pytest.approx(0.03 + 0.05)
    for est in [did.interaction_regression(p), did.twfe(p), did.did_market_level(p)]:
        assert est["estimate"] == pytest.approx(0.03, abs=1e-12)


def test_interaction_and_twfe_coincide_with_common_timing():
    rng = np.random.default_rng(0)
    p = _toy()
    p["conversion_rate"] += rng.normal(0, 0.01, len(p))
    a, b = did.interaction_regression(p), did.twfe(p)
    assert a["estimate"] == pytest.approx(b["estimate"], abs=1e-12)
    assert a["estimate"] == pytest.approx(did.naive_and_did(p)["did_2x2"], abs=1e-12)


@exact_fit
def test_population_weighted_twfe_targets_population_weighted_att():
    p = _toy(tau=(0.01, 0.05), population=[3, 1, 1, 1])
    assert did.twfe(p)["estimate"] == pytest.approx(0.03)                      # equal weights
    assert did.twfe(p, "population")["estimate"] == pytest.approx((3 * 0.01 + 0.05) / 4)


def test_wild_bootstrap_p_value_is_valid():
    rng = np.random.default_rng(1)
    big = pd.concat([_toy().assign(geo_id=lambda d, k=k: d["geo_id"] + 4 * k) for k in range(5)])
    big["conversion_rate"] += rng.normal(0, 0.002, len(big))
    p = did.wild_bootstrap_p(big, n_boot=999)
    assert 1 / 1000 <= p <= 0.01


def test_invalid_panels_are_rejected():
    p = _toy()
    with pytest.raises(ValueError, match="missing"):
        did.twfe(p.drop(columns="post"))
    with pytest.raises(ValueError, match="treated x post"):
        did.twfe(p.assign(treatment=p["treated"]))
    with pytest.raises(ValueError, match="balanced"):
        did.twfe(p.iloc[1:])
    with pytest.raises(ValueError, match="need treated and control"):
        did.twfe(p.assign(treated=1, treatment=p["post"]))


# ------------------------------------------------ walkthrough toy panel (docs/phase1_walkthrough.md)

def walkthrough_panel():
    """Markets A, B treated; C, D control; weeks 1-2 pre, 3-4 post (per 10,000)."""
    values = {"A": [30, 32, 40, 42], "B": [26, 28, 35, 37], "C": [20, 22, 23, 25], "D": [24, 26, 26, 28]}
    rows = []
    for g, (name, v) in enumerate(values.items()):
        for w in range(4):
            tr, post = int(name in "AB"), int(w >= 2)
            rows.append({"geo_id": g, "week": w + 1, "treated": tr, "post": post,
                         "treatment": tr * post, "treatment_start": 3, "conversion_rate": float(v[w])})
    return pd.DataFrame(rows)


@exact_fit
def test_walkthrough_toy_panel_numbers():
    p = walkthrough_panel()
    out = did.naive_and_did(p)
    assert (out["before_after"], out["treated_vs_control_post"], out["did_2x2"]) == (9.5, 13.0, 7.0)
    assert did.collapse(p)["delta"].tolist() == [10.0, 9.0, 3.0, 2.0]
    m = did.did_market_level(p)
    assert m["estimate"] == pytest.approx(7.0)
    assert m["se"] == pytest.approx(np.sqrt(0.5))
    assert m["df"] == pytest.approx(2.0)
    assert did.twfe(p)["estimate"] == pytest.approx(7.0)
    # With 4 markets only 16 sign patterns exist; two of them reproduce |t| = 9.9, so the
    # exact wild bootstrap p-value is 2/16 however large the effect.
    assert did.wild_bootstrap_p(p, n_boot=20_000) == pytest.approx(0.125, abs=0.01)


# ------------------------------------------------------------------- Phase 2: dynamics

def _noisy_panel(n_geos=12, n_weeks=16, start=13, seed=0, slope_treated=0.0):
    rng = np.random.default_rng(seed)
    rows = []
    for g in range(n_geos):
        tr = int(g < n_geos // 2)
        level = rng.normal(0.1, 0.01)
        for w in range(1, n_weeks + 1):
            post = int(w >= start)
            y = level + 0.001 * w + slope_treated * tr * w + 0.02 * tr * post + rng.normal(0, 0.002)
            rows.append({"geo_id": g, "week": w, "treated": tr, "post": post, "treatment": tr * post,
                         "treatment_start": start, "conversion_rate": y})
    return pd.DataFrame(rows)


def test_event_study_coefficients_equal_the_hand_formula():
    p = _noisy_panel()
    es = did.event_study(p).set_index("event_time")
    c = p.pivot_table(index="treated", columns="week", values="conversion_rate")
    gap = c.loc[1] - c.loc[0]
    for k in [-12, -5, 0, 3]:
        assert es.loc[k, "estimate"] == pytest.approx(gap[13 + k] - gap[12], abs=1e-12)
    assert es.loc[-1, "estimate"] == 0.0


def test_hotelling_contrasts_equal_regression_lead_coefficients():
    p = _noisy_panel()
    res = did.pretrend_tests(p, bin_weeks=4)        # 12 pre weeks -> 2 non-reference blocks
    pre = p[p["post"] == 0]
    c = pre.assign(block=(12 - pre["week"]) // 4).pivot_table(
        index="treated", columns="block", values="conversion_rate")
    gap = c.loc[1] - c.loc[0]
    np.testing.assert_allclose(res["block_contrasts"], [gap[1] - gap[0], gap[2] - gap[0]], atol=1e-12)
    assert res["joint_df"] == [2, 12 - 2 - 1]
    assert 0 < res["joint_p"] < 1 and 0 < res["linear_p"] < 1


def test_pretrend_tests_detect_a_strong_differential_trend():
    p = _noisy_panel(slope_treated=0.002)
    res = did.pretrend_tests(p, bin_weeks=4)
    assert res["joint_p"] < 0.01 and res["linear_p"] < 0.01
    assert res["linear_slope"] == pytest.approx(0.002, rel=0.2)


@exact_fit
def test_placebo_uses_only_pre_launch_weeks():
    """Exact parallel trends plus a real effect after launch: the placebo DiD is exactly
    zero, so the real effect cannot leak into it."""
    p = _toy(n_weeks=10, start=7)
    assert did.placebo_launch(p, fake_start=4)["estimate"] == pytest.approx(0.0, abs=1e-12)
    with pytest.raises(ValueError, match="pre-launch"):
        did.placebo_launch(p, fake_start=7)
