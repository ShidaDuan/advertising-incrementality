"""Statistics for a randomized A/B readout.

All effects are differences in means between a treated and a control group. Standard
errors use the unpooled (Welch) variance, which is the right choice when the two arms
can have different variances, e.g. a binary outcome with different rates.
"""

import numpy as np
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.multitest import multipletests

Z = stats.norm.ppf(0.975)


def diff_in_means(y1, y0) -> dict:
    """Absolute and relative lift with normal-approximation (Welch) inference."""
    y1, y0 = np.asarray(y1, float), np.asarray(y0, float)
    m1, m0 = y1.mean(), y0.mean()
    v1, v0 = y1.var(ddof=1) / len(y1), y0.var(ddof=1) / len(y0)
    diff, se = m1 - m0, np.sqrt(v1 + v0)
    # Relative lift m1/m0 - 1: delta-method CI on the log ratio, then exponentiate.
    # The log scale makes the sampling distribution closer to normal and keeps the
    # interval's lower end above -100%. Defined only for positive means.
    if m1 > 0 and m0 > 0:
        log_ratio, se_log = np.log(m1 / m0), np.sqrt(v1 / m1**2 + v0 / m0**2)
    else:
        log_ratio, se_log = np.nan, np.nan
    return {
        "mean_treatment": m1, "mean_control": m0, "n_treatment": len(y1),
        "n_control": len(y0), "diff": diff, "se": se,
        "ci": [diff - Z * se, diff + Z * se],
        "p_value": 2 * stats.norm.sf(abs(diff / se)),
        "relative_lift": m1 / m0 - 1,
        "relative_lift_ci": [np.exp(log_ratio - Z * se_log) - 1,
                             np.exp(log_ratio + Z * se_log) - 1],
    }


def bootstrap_diff_ci(y1, y0, n_boot: int = 5000, seed: int = 0,
                      chunk: int = 250) -> list[float]:
    """Percentile bootstrap CI for a difference in means (arms resampled independently)."""
    y1, y0 = np.asarray(y1, float), np.asarray(y0, float)
    rng = np.random.default_rng(seed)
    draws = []
    for start in range(0, n_boot, chunk):
        b = min(chunk, n_boot - start)
        m1 = y1[rng.integers(0, len(y1), (b, len(y1)))].mean(axis=1)
        m0 = y0[rng.integers(0, len(y0), (b, len(y0)))].mean(axis=1)
        draws.append(m1 - m0)
    return np.quantile(np.concatenate(draws), [0.025, 0.975]).tolist()


def holm(p_values) -> np.ndarray:
    """Holm step-down adjustment: controls the family-wise error rate under any dependence."""
    return multipletests(p_values, method="holm")[1]


def srm_test(counts, expected_shares) -> dict:
    """Chi-square goodness-of-fit test for sample ratio mismatch."""
    counts = np.asarray(counts, float)
    expected = counts.sum() * np.asarray(expected_shares, float)
    chi2, p = stats.chisquare(counts, expected)
    return {"counts": counts.astype(int).tolist(), "chi2": chi2, "p_value": p}


def smd(x1, x0) -> float:
    """Standardized mean difference with the average-variance denominator."""
    x1, x0 = np.asarray(x1, float), np.asarray(x0, float)
    return (x1.mean() - x0.mean()) / np.sqrt((x1.var(ddof=1) + x0.var(ddof=1)) / 2)


def mde(sd1: float, sd0: float, n1: int, n0: int, alpha=0.05, power=0.8) -> float:
    """Minimum detectable effect of a two-sided level-alpha z-test at the given power."""
    z = stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)
    return z * np.sqrt(sd1**2 / n1 + sd0**2 / n0)


def n_per_arm(sd1: float, sd0: float, effect: float, alpha=0.05, power=0.8) -> int:
    """Customers needed per arm (equal allocation) to detect `effect` at the given power."""
    z = stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)
    return int(np.ceil(z**2 * (sd1**2 + sd0**2) / effect**2))


def cuped(y, t, x) -> dict:
    """CUPED: subtract theta * (x - mean x) with theta = Cov(y, x) / Var(x).

    x must be pre-treatment, so its distribution is identical across arms and the
    adjusted difference in means stays unbiased. theta is estimated on the pooled sample.
    The variance of the estimate shrinks by a factor (1 - rho^2), rho = corr(y, x).
    """
    y, t, x = np.asarray(y, float), np.asarray(t, int), np.asarray(x, float)
    theta = np.cov(y, x)[0, 1] / x.var(ddof=1)
    y_adj = y - theta * (x - x.mean())
    raw = diff_in_means(y[t == 1], y[t == 0])
    adj = diff_in_means(y_adj[t == 1], y_adj[t == 0])
    return {"theta": theta, "corr": np.corrcoef(y, x)[0, 1],
            "diff_raw": raw["diff"], "se_raw": raw["se"],
            "diff_cuped": adj["diff"], "se_cuped": adj["se"],
            "variance_reduction": 1 - (adj["se"] / raw["se"]) ** 2}


def regression_adjusted(y, t, X) -> dict:
    """Lin (2013) estimator: OLS of y on t, centered X and t x centered X, HC2 errors.

    The coefficient on t is the ATE. The interactions let the adjustment differ by arm,
    which guarantees no loss of asymptotic precision versus the unadjusted estimate.
    """
    y, t = np.asarray(y, float), np.asarray(t, float)
    Xc = np.asarray(X, float) - np.asarray(X, float).mean(axis=0)
    design = sm.add_constant(np.column_stack([t, Xc, t[:, None] * Xc]), has_constant="add")
    fit = sm.OLS(y, design).fit(cov_type="HC2")
    return {"diff": fit.params[1], "se": fit.bse[1]}
