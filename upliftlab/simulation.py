"""Semi-synthetic observational data: real Hillstrom covariates, simulated treatment and
outcomes with explicitly known potential-outcome probabilities.

Covariates X are resampled from the 64,000 real customers. Given X (and, in the
unobserved-confounding scenario, a latent U ~ N(0, 1)):

  potential outcomes (a visit-like binary outcome)
    logit mu0(x, u) = -2.6 + 0.35 zh - 0.25 zr + 0.5 mens + 0.5 womens
                      - 0.25 phone - 0.2 multichannel + 0.6 u
    logit mu1(x, u) = logit mu0(x, u) + 0.45 + 0.25 zh - 0.15 zr
    Y(t) ~ Bernoulli(mu_t)

  treatment assignment
    logit e(x, u) = gamma * s(x) + eta * (2 newbie - 1) + rho * u,    s = zh - zr

zh = standardized log(1 + past-year spend), zr = standardized recency. Coefficients are
rounded from a logistic fit to the RCT (Mens email -> visit), except that the effect
heterogeneity (0.25 zh - 0.15 zr) is deliberately stronger than estimated, so that the
effect grows with the same index that drives targeting. That makes the ATE and the
overlap-weighted estimand differ materially.

Knobs
  gamma: strength of selection on s(x). Because s also drives outcomes, this is the
         strength of (observed) confounding; large gamma also worsens overlap.
  eta:   selection on `newbie`, which does NOT enter the outcome model. It pushes
         propensities toward 0 / 1 (poor overlap) without adding confounding bias.
  rho:   selection on the latent U, which also raises outcomes and is never given to the
         estimators (unobserved confounding).

Known estimands, computed over the covariate population with U integrated out:
  ATE  = E[mu1 - mu0]
  OATE = E[e(1 - e)(mu1 - mu0)] / E[e(1 - e)]   (overlap-weighted ATE; the probability
         limit of partially linear DML when e is the true propensity given its inputs)
"""

import numpy as np
import pandas as pd

from upliftlab import data

B0 = {"const": -2.6, "zh": 0.35, "zr": -0.25, "mens": 0.5, "womens": 0.5,
      "phone": -0.25, "multi": -0.2, "u": 0.6}
TAU = {"const": 0.45, "zh": 0.25, "zr": -0.15}


def _sigmoid(z):
    return 1 / (1 + np.exp(-z))


def population(df: pd.DataFrame) -> dict:
    """Covariate arrays for all customers, plus the estimators' adjustment design."""
    lh = np.log1p(df["history"].to_numpy(float))
    rec = df["recency"].to_numpy(float)
    pop = {"zh": (lh - lh.mean()) / lh.std(), "zr": (rec - rec.mean()) / rec.std(),
           "mens": df["mens"].to_numpy(float), "womens": df["womens"].to_numpy(float),
           "phone": (df["channel"] == "Phone").to_numpy(float),
           "multi": (df["channel"] == "Multichannel").to_numpy(float),
           "newbie": df["newbie"].to_numpy(float)}
    # Observed adjustment set: the same design as the Part 1 benchmark.
    pop["X"] = np.column_stack([data.features(df)[:, data.LINEAR_COLS], lh])
    return pop


def logit_mu0(pop, idx, u):
    return (B0["const"] + B0["zh"] * pop["zh"][idx] + B0["zr"] * pop["zr"][idx]
            + B0["mens"] * pop["mens"][idx] + B0["womens"] * pop["womens"][idx]
            + B0["phone"] * pop["phone"][idx] + B0["multi"] * pop["multi"][idx] + B0["u"] * u)


def logit_effect(pop, idx):
    return TAU["const"] + TAU["zh"] * pop["zh"][idx] + TAU["zr"] * pop["zr"][idx]


def propensity(pop, idx, u, gamma, eta=0.0, rho=0.0):
    s = pop["zh"][idx] - pop["zr"][idx]
    return _sigmoid(gamma * s + eta * (2 * pop["newbie"][idx] - 1) + rho * u)


def estimands(pop, gamma, eta=0.0, rho=0.0, n_u=64, seed=0) -> dict:
    """ATE and overlap-weighted ATE over the covariate population (U integrated by Monte
    Carlo with n_u draws per customer when rho != 0; U does not matter otherwise)."""
    n = len(pop["zh"])
    idx = np.tile(np.arange(n), n_u)
    u = np.random.default_rng(seed).normal(size=n * n_u)
    l0 = logit_mu0(pop, idx, u)
    tau = _sigmoid(l0 + logit_effect(pop, idx)) - _sigmoid(l0)
    e = propensity(pop, idx, u, gamma, eta, rho)
    w = e * (1 - e)
    return {"ate": tau.mean(), "oate": np.sum(w * tau) / np.sum(w),
            "mean_mu0": _sigmoid(l0).mean(), "e_min": e.min(), "e_max": e.max(),
            "share_e_outside_05_95": np.mean((e < 0.05) | (e > 0.95))}


def draw(pop, n, gamma, eta=0.0, rho=0.0, seed=0):
    """One observational sample: (X observed, t, y)."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(pop["zh"]), n)
    u = rng.normal(size=n)
    t = (rng.random(n) < propensity(pop, idx, u, gamma, eta, rho)).astype(int)
    logit = logit_mu0(pop, idx, u) + t * logit_effect(pop, idx)
    y = (rng.random(n) < _sigmoid(logit)).astype(float)
    return pop["X"][idx], t, y
