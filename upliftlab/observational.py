"""Observational causal inference benchmark: break the randomization on purpose.

Confounded sample
-----------------
Start from one email arm + control (assignment probability 1/2 by design). Let

    p(x) = sigmoid(gamma * s(x)),   s(x) = z(log(1 + history)) - z(recency),

and keep each treated customer with probability p(x) and each control customer with
probability 1 - p(x). In the kept sample:

1. P(T = 1 | X = x) = p(x): high-value, recent customers are mostly "emailed", as a
   marketer targeting by hand would do. Those customers also visit more, so the naive
   comparison is biased upward. gamma controls the strength of confounding.
2. Each profile x is kept with probability (p + 1 - p) / 2 = 1/2, so the covariate
   distribution, and hence the ATE, is the same as in the RCT. The full-sample RCT
   estimate is therefore an empirical benchmark for the confounded-sample estimators.

The benchmark is the RCT *estimate*, not the true effect: it carries its own sampling
error (SE ~0.34 pp for Mens -> visit), and the confounded samples are subsets of the same
customers. Known-truth evaluations require simulated outcomes (Part 2, Extension B).

Every estimator returns (ATE estimate, standard error) for a binary treatment t.
"""

import numpy as np
from lightgbm import LGBMClassifier
from scipy import stats as sps
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from upliftlab import stats

CLIP = 0.01  # propensity scores are clipped to [CLIP, 1 - CLIP]
LGBM = dict(n_estimators=200, learning_rate=0.05, num_leaves=15, min_child_samples=100,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
            verbose=-1, n_jobs=1)


# ------------------------------------------------------------------ confounding


def selection_score(history, recency) -> np.ndarray:
    lh, rec = np.log1p(np.asarray(history, float)), np.asarray(recency, float)
    return (lh - lh.mean()) / lh.std() - (rec - rec.mean()) / rec.std()


def confounded_sample(t, score, gamma: float, seed: int):
    """Boolean keep-mask and the true propensity p(x) in the kept sample."""
    p = 1 / (1 + np.exp(-gamma * np.asarray(score, float)))
    u = np.random.default_rng(seed).random(len(p))
    keep = np.where(np.asarray(t) == 1, u < p, u < 1 - p)
    return keep, p


# ------------------------------------------------------------------ nuisance models


def propensity(X, t) -> np.ndarray:
    """Logistic regression on standardized covariates (well specified for this design)."""
    Z = StandardScaler().fit_transform(X)
    e = LogisticRegression(C=1e6, max_iter=2000).fit(Z, t).predict_proba(Z)[:, 1]
    return np.clip(e, CLIP, 1 - CLIP)


def crossfit_nuisances(X, t, y, n_folds=5, seed=0):
    """Out-of-fold mu0(x), mu1(x), E[Y|x] (LightGBM) and e(x) (logistic)."""
    mu0, mu1, ell, e = (np.empty(len(y)) for _ in range(4))
    for tr, te in StratifiedKFold(n_folds, shuffle=True, random_state=seed).split(X, 2 * t + y):
        Xtr, ttr, ytr = X[tr], t[tr], y[tr]
        mu0[te] = LGBMClassifier(**LGBM, random_state=seed).fit(Xtr[ttr == 0], ytr[ttr == 0]).predict_proba(X[te])[:, 1]
        mu1[te] = LGBMClassifier(**LGBM, random_state=seed).fit(Xtr[ttr == 1], ytr[ttr == 1]).predict_proba(X[te])[:, 1]
        ell[te] = LGBMClassifier(**LGBM, random_state=seed).fit(Xtr, ytr).predict_proba(X[te])[:, 1]
        sc = StandardScaler().fit(Xtr)
        lr = LogisticRegression(C=1e6, max_iter=2000).fit(sc.transform(Xtr), ttr)
        e[te] = lr.predict_proba(sc.transform(X[te]))[:, 1]
    return mu0, mu1, ell, np.clip(e, CLIP, 1 - CLIP)


# ------------------------------------------------------------------ estimators


def naive(X, t, y):
    r = stats.diff_in_means(y[t == 1], y[t == 0])
    return r["diff"], r["se"]


def regression(X, t, y):
    """Lin regression adjustment: OLS with treatment x centered-covariate interactions,
    so the treatment coefficient is the ATE even if effects vary with X."""
    r = stats.regression_adjusted(y, t, X)
    return r["diff"], r["se"]


def matching(X, t, y):
    """1-nearest-neighbour matching on the logit propensity score, with replacement.

    Each unit's missing potential outcome is imputed by its closest match in the other
    arm. The standard error is Abadie & Imbens (2006): it accounts for units being reused
    as matches (K_i times) with conditional variances estimated by matching within arm.
    It ignores the estimation of the propensity score itself.
    """
    e = propensity(X, t)
    lp = np.log(e / (1 - e))
    idx = {a: np.flatnonzero(t == a) for a in (0, 1)}
    y_hat = {1: y.astype(float).copy(), 0: y.astype(float).copy()}
    K = np.zeros(len(y))
    sigma2 = np.zeros(len(y))
    for a in (0, 1):
        donors, recipients = idx[a], idx[1 - a]
        nn = NearestNeighbors(n_neighbors=1).fit(lp[donors, None])
        match = donors[nn.kneighbors(lp[recipients, None])[1][:, 0]]
        y_hat[a][recipients] = y[match]
        np.add.at(K, match, 1)
        sigma2[donors] = within_arm_sigma2(lp[donors], y[donors])
    effect = y_hat[1] - y_hat[0]
    ate = effect.mean()
    var = (np.sum((effect - ate) ** 2) + np.sum((K**2 + K) * sigma2)) / len(y) ** 2
    return ate, np.sqrt(var)


def within_arm_sigma2(score, y) -> np.ndarray:
    """Conditional variance by matching within one arm: (y_i - y_j)^2 / 2, with j the
    nearest *other* unit on the score. kneighbors() without a query excludes each point
    itself, even when several units share the same score (passing the points back in
    can return the unit itself and set its variance to zero)."""
    nn = NearestNeighbors(n_neighbors=1).fit(np.asarray(score, float)[:, None])
    twin = nn.kneighbors()[1][:, 0]
    return (y - y[twin]) ** 2 / 2


def ipw(X, t, y):
    """Normalized (Hajek) inverse propensity weighting; influence-function SE that treats
    the estimated propensity as known (conservative for the ATE)."""
    e = propensity(X, t)
    w1, w0 = t / e, (1 - t) / (1 - e)
    m1, m0 = np.sum(w1 * y) / np.sum(w1), np.sum(w0 * y) / np.sum(w0)
    phi = w1 * (y - m1) / w1.mean() - w0 * (y - m0) / w0.mean()
    return m1 - m0, phi.std(ddof=1) / np.sqrt(len(y))


def aipw(X, t, y, seed=0, nuisances=None):
    """Augmented IPW (doubly robust), cross-fitted. Score:
    psi = mu1 - mu0 + t (y - mu1) / e - (1 - t)(y - mu0) / (1 - e);  ATE = mean(psi)."""
    mu0, mu1, _, e = nuisances if nuisances is not None else crossfit_nuisances(X, t, y, seed=seed)
    psi = mu1 - mu0 + t * (y - mu1) / e - (1 - t) * (y - mu0) / (1 - e)
    return psi.mean(), psi.std(ddof=1) / np.sqrt(len(y))


def dml_plr(X, t, y, seed=0, nuisances=None):
    """Double ML, partially linear model (Chernozhukov et al. 2018), cross-fitted:
    theta = sum(y~ t~) / sum(t~^2) with y~ = y - E[y|x], t~ = t - E[t|x].

    Under heterogeneous effects theta is NOT the ATE but the overlap-weighted average
    E[w(X) tau(X)] / E[w(X)] with w = e(1 - e): customers whose propensity is near 1/2
    get the most weight."""
    _, _, ell, e = nuisances if nuisances is not None else crossfit_nuisances(X, t, y, seed=seed)
    yt, tt = y - ell, t - e
    theta = np.sum(yt * tt) / np.sum(tt**2)
    psi = (yt - theta * tt) * tt
    se = np.sqrt(np.mean(psi**2) / np.mean(tt**2) ** 2 / len(y))
    return theta, se


ESTIMATORS = {"naive": naive, "regression": regression, "matching": matching, "ipw": ipw,
              "aipw": aipw, "dml_plr": dml_plr}


# ------------------------------------------------------------------ diagnostics


def kish_ess(w) -> float:
    """Kish effective sample size of a set of weights: (sum w)^2 / sum w^2."""
    w = np.asarray(w, float)
    return float(w.sum() ** 2 / np.sum(w**2))


def summarize(estimates, ses, truth) -> dict:
    est, se = np.asarray(estimates), np.asarray(ses)
    z = sps.norm.ppf(0.975)
    return {"mean": est.mean(), "bias": est.mean() - truth,
            "relative_bias": (est.mean() - truth) / truth, "sd": est.std(ddof=1),
            "mc_se_of_bias": est.std(ddof=1) / np.sqrt(len(est)),
            "rmse": np.sqrt(np.mean((est - truth) ** 2)),
            "coverage": np.mean(np.abs(est - truth) <= z * se),
            "mean_se": se.mean(), "n_reps": len(est)}
