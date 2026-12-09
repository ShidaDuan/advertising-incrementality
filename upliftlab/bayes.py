"""Subgroup treatment effects for a rare binary outcome: no pooling, complete pooling, and
a Bayesian hierarchical logistic model (partial pooling).

Data are sufficient statistics per subgroup g: control (n0_g, y0_g) and treated (n1_g, y1_g).

Hierarchical model (non-centered parameterization):
    y0_g ~ Binomial(n0_g, sigmoid(alpha_g)),   y1_g ~ Binomial(n1_g, sigmoid(alpha_g + beta_g))
    alpha_g = mu_alpha + sigma_alpha * z_alpha_g,     beta_g = mu_beta + sigma_beta * z_beta_g
    mu_alpha ~ N(logit 0.01, 1),  sigma_alpha ~ HalfNormal(1)
    mu_beta  ~ N(0, 1),           sigma_beta  ~ HalfNormal(0.5)
    z ~ N(0, 1)

beta_g is the subgroup effect on the log-odds scale. The reported effect is on the
probability scale, tau_g = sigmoid(alpha_g + beta_g) - sigmoid(alpha_g). sigma_beta is
learned from the data: if subgroups look alike it is small and estimates are pulled
strongly toward mu_beta; if they clearly differ, little pooling happens.
"""

import arviz as az
import numpy as np
import pymc as pm
from scipy import stats

Z = stats.norm.ppf(0.975)
DEFAULT_PRIOR = {"mu_alpha": (np.log(0.01 / 0.99), 1.0), "sigma_alpha": 1.0,
                 "mu_beta_sd": 1.0, "sigma_beta": 0.5}


def build_model(n0, y0, n1, y1, prior=None) -> pm.Model:
    p = DEFAULT_PRIOR | (prior or {})
    G = len(n0)
    with pm.Model() as model:
        data = {k: pm.Data(k, np.asarray(v, dtype="int64")) for k, v in
                {"n0": n0, "y0": y0, "n1": n1, "y1": y1}.items()}
        mu_a = pm.Normal("mu_alpha", *p["mu_alpha"])
        s_a = pm.HalfNormal("sigma_alpha", p["sigma_alpha"])
        mu_b = pm.Normal("mu_beta", 0.0, p["mu_beta_sd"])
        s_b = pm.HalfNormal("sigma_beta", p["sigma_beta"])
        alpha = mu_a + s_a * pm.Normal("z_alpha", 0, 1, shape=G)
        beta = pm.Deterministic("beta", mu_b + s_b * pm.Normal("z_beta", 0, 1, shape=G))
        p0 = pm.math.sigmoid(alpha)
        p1 = pm.math.sigmoid(alpha + beta)
        pm.Deterministic("tau", p1 - p0)
        pm.Binomial("obs0", n=data["n0"], p=p0, observed=data["y0"], shape=G)
        pm.Binomial("obs1", n=data["n1"], p=p1, observed=data["y1"], shape=G)
    return model


def sample(model, seed=0, draws=1000, tune=1000, chains=4, cores=4):
    with model:
        return pm.sample(draws=draws, tune=tune, chains=chains, cores=cores,
                         target_accept=0.95, random_seed=seed, progressbar=False)


def posterior_tau(idata) -> dict:
    tau = idata.posterior["tau"].values.reshape(-1, idata.posterior["tau"].shape[-1])
    return {"mean": tau.mean(0), "lo": np.quantile(tau, 0.025, axis=0),
            "hi": np.quantile(tau, 0.975, axis=0), "p_positive": (tau > 0).mean(0)}


def diagnostics(idata) -> dict:
    s = az.summary(idata, var_names=["mu_alpha", "sigma_alpha", "mu_beta", "sigma_beta",
                                     "z_alpha", "z_beta"])
    return {"max_r_hat": float(s["r_hat"].max()), "min_ess_bulk": float(s["ess_bulk"].min()),
            "min_ess_tail": float(s["ess_tail"].min()),
            "divergences": int(idata.sample_stats["diverging"].values.sum())}


def no_pooling(n0, y0, n1, y1) -> dict:
    """Per-subgroup difference in proportions; Agresti-Caffo interval (add one success and
    one failure per arm), which stays sensible when a cell has zero conversions."""
    n0, y0, n1, y1 = (np.asarray(a, float) for a in (n0, y0, n1, y1))
    q0, q1 = (y0 + 1) / (n0 + 2), (y1 + 1) / (n1 + 2)
    se = np.sqrt(q1 * (1 - q1) / (n1 + 2) + q0 * (1 - q0) / (n0 + 2))
    return {"mean": y1 / n1 - y0 / n0, "lo": q1 - q0 - Z * se, "hi": q1 - q0 + Z * se}


def complete_pooling(n0, y0, n1, y1) -> dict:
    """One effect for every subgroup: the overall difference in proportions (Wald CI)."""
    N0, Y0, N1, Y1 = (float(np.sum(a)) for a in (n0, y0, n1, y1))
    r0, r1 = Y0 / N0, Y1 / N1
    se = np.sqrt(r1 * (1 - r1) / N1 + r0 * (1 - r0) / N0)
    G = len(n0)
    return {"mean": np.full(G, r1 - r0), "lo": np.full(G, r1 - r0 - Z * se),
            "hi": np.full(G, r1 - r0 + Z * se)}
