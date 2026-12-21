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
