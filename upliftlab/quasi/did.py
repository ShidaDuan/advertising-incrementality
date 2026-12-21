"""Difference-in-differences with a common launch date.

Estimand: the ATT over treated market-weeks after launch, either equally weighted across
markets (unweighted estimators) or weighted by market population (weights="population").

Identification (parallel trends): absent the campaign, the average outcome of treated
markets would have moved by the same amount as that of control markets. Level
differences between the groups are allowed; differences in trends are not.

All estimators read only the estimator-facing panel (never the ground-truth frame).
"""

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

Y = "conversion_rate"


def _check(panel: pd.DataFrame) -> None:
    missing = {"geo_id", "week", "treated", "post", "treatment", Y} - set(panel.columns)
    if missing:
        raise ValueError(f"panel is missing columns: {sorted(missing)}")
    if not (panel["treatment"] == panel["treated"] * panel["post"]).all():
        raise ValueError("treatment must equal treated x post (common launch date)")
    if panel["treated"].nunique() != 2 or panel["post"].nunique() != 2:
        raise ValueError("need treated and control markets, and pre and post weeks")
    if panel.groupby("geo_id")["week"].nunique().nunique() != 1:
        raise ValueError("panel must be balanced: every market observed every week")


def cell_means(panel: pd.DataFrame) -> pd.DataFrame:
    """2 x 2 table of mean outcomes (rows: control/treated, columns: pre/post)."""
    _check(panel)
    return panel.pivot_table(index="treated", columns="post", values=Y, aggfunc="mean")


def naive_and_did(panel: pd.DataFrame) -> dict:
    """The two naive comparisons and the 2 x 2 DiD, all from the four cell means."""
    c = cell_means(panel)
    return {"before_after": c.loc[1, 1] - c.loc[1, 0],
            "treated_vs_control_post": c.loc[1, 1] - c.loc[0, 1],
            "did_2x2": (c.loc[1, 1] - c.loc[1, 0]) - (c.loc[0, 1] - c.loc[0, 0])}


def collapse(panel: pd.DataFrame) -> pd.DataFrame:
    """One row per market: pre mean, post mean, and their difference."""
    _check(panel)
    g = panel.pivot_table(index="geo_id", columns="post", values=Y, aggfunc="mean")
    out = pd.DataFrame({"pre": g[0], "post": g[1], "delta": g[1] - g[0]})
    first = panel.groupby("geo_id").first()
    out["treated"] = first["treated"]
    if "population" in first:
        out["population"] = first["population"]
    return out


def _welch(delta, treated) -> tuple[float, float, float]:
    a, b = delta[treated == 1], delta[treated == 0]
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    return a.mean() - b.mean(), np.sqrt(va + vb), df


def did_market_level(panel: pd.DataFrame) -> dict:
    """DiD as a two-sample comparison of market-level changes (Welch t).

    With a common launch date and a balanced panel this equals the 2 x 2 DiD exactly.
    Each market contributes one number, so serial correlation within a market is handled
    automatically, and inference has (roughly) as many degrees of freedom as markets.
    """
    c = collapse(panel)
    est, se, df = _welch(c["delta"].to_numpy(), c["treated"].to_numpy())
    q = stats.t.ppf(0.975, df)
    return {"estimate": est, "se": se, "df": df, "ci": [est - q * se, est + q * se],
            "p_value": 2 * stats.t.sf(abs(est / se), df)}


def wild_bootstrap_p(panel: pd.DataFrame, n_boot: int = 9999, seed: int = 0) -> float:
    """Wild cluster bootstrap p-value (Rademacher weights, null imposed) for the
    market-level Welch t. A check on t-based inference when clusters are few."""
    c = collapse(panel)
    d, tr = c["delta"].to_numpy(), c["treated"].to_numpy()
    est, se, _ = _welch(d, tr)
    resid = d - d.mean()                       # residuals of the model with tau = 0
    v = np.random.default_rng(seed).choice([-1.0, 1.0], size=(n_boot, len(d)))
    t_star = np.array([np.divide(*_welch(d.mean() + vi * resid, tr)[:2]) for vi in v])
    return (1 + np.sum(np.abs(t_star) >= abs(est / se))) / (n_boot + 1)


def _fit(formula: str, panel: pd.DataFrame, weights: str | None):
    if weights is None:
        model = smf.ols(formula, data=panel)
    else:
        model = smf.wls(formula, data=panel, weights=panel[weights])
    return model.fit(cov_type="cluster", cov_kwds={"groups": panel["geo_id"]}, use_t=True)


def _report(fit, term: str, panel: pd.DataFrame) -> dict:
    # statsmodels uses G - 1 degrees of freedom for clustered t inference.
    lo, hi = fit.conf_int().loc[term]
    return {"estimate": fit.params[term], "se": fit.bse[term], "ci": [lo, hi],
            "p_value": fit.pvalues[term], "n_clusters": panel["geo_id"].nunique()}


def interaction_regression(panel: pd.DataFrame, weights: str | None = None) -> dict:
    """Y = a + b Treated + g Post + d (Treated x Post) + e, geo-clustered SEs."""
    _check(panel)
    fit = _fit(f"{Y} ~ treated + post + treated:post", panel, weights)
    return _report(fit, "treated:post", panel)


def twfe(panel: pd.DataFrame, weights: str | None = None) -> dict:
    """Y = alpha_geo + lambda_week + tau D + e, geo-clustered SEs.

    Market dummies absorb treated (a market-level constant) and week dummies absorb post
    (a week-level constant), so with one launch date tau is the interaction coefficient.
    """
    _check(panel)
    fit = _fit(f"{Y} ~ C(geo_id) + C(week) + treatment", panel, weights)
    return _report(fit, "treatment", panel)


def twfe_iid_se(panel: pd.DataFrame) -> float:
    """Conventional (non-clustered) SE of the TWFE coefficient, kept only to show why
    clustering matters: it treats the 52 weekly rows of a market as independent even
    though market-level shocks are serially correlated."""
    return smf.ols(f"{Y} ~ C(geo_id) + C(week) + treatment", data=panel).fit().bse["treatment"]
