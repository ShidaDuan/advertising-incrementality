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


def _welch_rows(d: np.ndarray, treated: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Welch difference and SE for every row of a (replications x markets) matrix."""
    a, b = d[:, treated == 1], d[:, treated == 0]
    se = np.sqrt(a.var(axis=1, ddof=1) / a.shape[1] + b.var(axis=1, ddof=1) / b.shape[1])
    return a.mean(axis=1) - b.mean(axis=1), se


def wild_bootstrap_p(panel: pd.DataFrame, n_boot: int = 9999, seed: int = 0,
                     null: float = 0.0) -> float:
    """Wild cluster bootstrap p-value for H0: tau = null, on the market-level Welch t.

    Restricted model (null imposed): delta_g = a + null * treated_g + u_g. Each bootstrap
    sample flips the sign of every market's restricted residual with probability 1/2
    (Rademacher weights), keeping a market's residual intact, and recomputes the t
    statistic. With G markets there are only 2^G distinct sign patterns.
    """
    c = collapse(panel)
    d, tr = c["delta"].to_numpy(), c["treated"].to_numpy()
    est, se, _ = _welch(d, tr)
    a_hat = np.mean(d - null * tr)
    resid = d - null * tr - a_hat
    v = np.random.default_rng(seed).choice([-1.0, 1.0], size=(n_boot, len(d)))
    est_star, se_star = _welch_rows(a_hat + null * tr + v * resid, tr)
    t_star = (est_star - null) / se_star
    return (1 + np.sum(np.abs(t_star) >= abs((est - null) / se))) / (n_boot + 1)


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


# ---------------------------------------------------------------- Phase 2: dynamics

def _event_time(panel: pd.DataFrame) -> pd.Series:
    return panel["week"] - panel["treatment_start"]


def event_study(panel: pd.DataFrame, ref: int = -1) -> pd.DataFrame:
    """Y = alpha_geo + lambda_week + sum_{k != ref} beta_k Treated x 1(event time = k) + e.

    beta_k compares the treated-control gap in event week k with the gap in the reference
    week (default: the last week before launch). With one launch date, beta_k equals
    (mean_T,k - mean_T,ref) - (mean_C,k - mean_C,ref). Geo-clustered SEs, t with G-1 df;
    intervals are pointwise (each covers its own beta_k 95% of the time, not all jointly).
    """
    _check(panel)
    k = _event_time(panel)
    names, d = [], panel[["geo_id", "week", Y]].copy()
    for e in sorted(k.unique()):
        if e == ref:
            continue
        name = f"ev_m{-e}" if e < 0 else f"ev_p{e}"
        d[name] = ((k == e) & (panel["treated"] == 1)).astype(float)
        names.append((e, name))
    fit = smf.ols(f"{Y} ~ C(geo_id) + C(week) + " + " + ".join(n for _, n in names), data=d).fit(
        cov_type="cluster", cov_kwds={"groups": d["geo_id"]}, use_t=True)
    ci = fit.conf_int()
    rows = [{"event_time": e, "estimate": fit.params[n], "se": fit.bse[n],
             "ci_low": ci.loc[n, 0], "ci_high": ci.loc[n, 1]} for e, n in names]
    rows.append({"event_time": ref, "estimate": 0.0, "se": 0.0, "ci_low": 0.0, "ci_high": 0.0})
    return pd.DataFrame(rows).sort_values("event_time").reset_index(drop=True)


def pretrend_tests(panel: pd.DataFrame, bin_weeks: int = 4) -> dict:
    """Pre-trend diagnostics on pre-launch weeks only.

    Leads are binned into `bin_weeks`-week blocks; the block just before launch is the
    reference. For each market, d_g = (mean of each earlier block - mean of the reference
    block), a vector of q numbers. Under parallel trends the treated and control groups
    have the same expected d_g.

    joint (Hotelling): two-sample Hotelling T^2 on the d_g vectors with pooled covariance,
           F = (n - q - 1) / (q (n - 2)) T^2 ~ F(q, n - q - 1), n = number of markets.
           One vector per market, so serial correlation is handled as in the market-level
           DiD; exact under normal, equal-covariance market vectors.
    joint_cluster (for comparison only): Wald test of the same block coefficients in a
           TWFE regression with geo-clustered covariance and F(q, G - 1). With 30 clusters
           and 7 restrictions the clustered covariance is too noisy and this test rejects
           far too often under the null (see docs). A test of all 31 weekly leads is not
           possible at all: the clustered covariance has rank <= G - 1 = 29.
    linear: slope of a treated-specific linear trend, Treated x week, geo-clustered, t with
           G - 1 df. More powerful against steady divergence, blind to other shapes.
    """
    _check(panel)
    pre = panel[panel["post"] == 0].copy()
    G = pre["geo_id"].nunique()
    k = _event_time(pre)                              # -T0 .. -1
    pre["block"] = (-k - 1) // bin_weeks              # 0 = reference block

    # Hotelling T^2 on market-level block contrasts.
    means = pre.pivot_table(index="geo_id", columns="block", values=Y, aggfunc="mean")
    d = means.drop(columns=0).sub(means[0], axis=0)
    tr = pre.groupby("geo_id")["treated"].first().loc[d.index].to_numpy()
    a, b = d[tr == 1].to_numpy(), d[tr == 0].to_numpy()
    n1, n2, q = len(a), len(b), d.shape[1]
    if n1 + n2 - q - 1 < 1:
        raise ValueError("too few markets for the joint test; use wider blocks")
    diff = a.mean(axis=0) - b.mean(axis=0)
    S = ((n1 - 1) * np.cov(a, rowvar=False) + (n2 - 1) * np.cov(b, rowvar=False)) / (n1 + n2 - 2)
    T2 = n1 * n2 / (n1 + n2) * diff @ np.linalg.solve(S, diff)
    F = (n1 + n2 - q - 1) / (q * (n1 + n2 - 2)) * T2

    # Same block coefficients from TWFE with clustered covariance (comparison only).
    names = []
    for blk in sorted(pre["block"].unique()):
        if blk == 0:
            continue
        pre[f"lead_b{blk}"] = ((pre["block"] == blk) & (pre["treated"] == 1)).astype(float)
        names.append(f"lead_b{blk}")
    cl = {"cov_type": "cluster", "cov_kwds": {"groups": pre["geo_id"]}, "use_t": True}
    fit = smf.ols(f"{Y} ~ C(geo_id) + C(week) + " + " + ".join(names), data=pre).fit(**cl)
    beta, V = fit.params[names].to_numpy(), fit.cov_params().loc[names, names].to_numpy()
    F_cl = float(beta @ np.linalg.solve(V, beta) / q)

    pre["trend_treated"] = pre["treated"] * pre["week"]
    lin = smf.ols(f"{Y} ~ C(geo_id) + C(week) + trend_treated", data=pre).fit(**cl)
    return {"block_contrasts": diff.tolist(),
            "joint_F": float(F), "joint_df": [q, n1 + n2 - q - 1],
            "joint_p": float(stats.f.sf(F, q, n1 + n2 - q - 1)),
            "joint_cluster_F": F_cl, "joint_cluster_df": [q, G - 1],
            "joint_cluster_p": float(stats.f.sf(F_cl, q, G - 1)),
            "linear_slope": lin.params["trend_treated"], "linear_se": lin.bse["trend_treated"],
            "linear_p": lin.pvalues["trend_treated"]}


def placebo_launch(panel: pd.DataFrame, fake_start: int) -> dict:
    """DiD with a fake launch week, using only weeks before the real launch, so no
    treated observation is ever labelled 'pre' or 'post' incorrectly. Under parallel trends
    the estimate should be zero up to noise."""
    start = panel["treatment_start"].iloc[0]
    if not 1 < fake_start < start:
        raise ValueError("fake_start must fall strictly inside the pre-launch period")
    pre = panel[panel["week"] < start].copy()
    pre["post"] = (pre["week"] >= fake_start).astype(int)
    pre["treatment"] = pre["treated"] * pre["post"]
    pre["treatment_start"] = fake_start
    return did_market_level(pre)
