"""Phase 1 methodological audit: facts behind the simulator and the DiD inference.

A. How Hillstrom customers populate markets (with-replacement draws, duplication).
B. The baseline conversion model: specification, fit, calibration, events per variable.
C. How +0.10 on the logit scale becomes a market-level rate effect.
D. Whether expected rates stay in (0, 1): what is guaranteed and what is only empirical.
E. Assignment uses only pre-treatment information (outcome settings varied, assignment fixed).
F. Wild cluster bootstrap: false-positive rate and CI coverage (by test inversion).
G. Market-level Welch inference when effects vary across markets.
H. Common random numbers: dependence between scenarios vs bias within a scenario.

Output: results/quasi_did_audit.json
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from joblib import Parallel, delayed
from scipy import stats
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from upliftlab import data
from upliftlab import simulation as sim
from upliftlab.quasi import did
from upliftlab.quasi import geo_panel as gp

REPS = 500          # same seeds as experiments/geo_did.py
N_BOOT = 999
BOUND_SEEDS = 2000


def composition(customers: pd.DataFrame, cfg: dict) -> dict:
    """Replays the composition step of gp.simulate (same RNG order) to see which customers
    each market received."""
    rng = np.random.default_rng(cfg["seed"])
    s, n = customers["s"].to_numpy(), len(customers)
    tilt = rng.normal(0, cfg["composition_sd"], cfg["n_geos"])
    draws, kish = [], []
    for g in range(cfg["n_geos"]):
        w = np.exp(tilt[g] * s)
        w /= w.sum()
        draws.append(rng.choice(n, size=cfg["customers_per_geo"], p=w))
        kish.append(1 / np.sum(w ** 2) / n)
    within_unique = [len(np.unique(d)) / len(d) for d in draws]
    counts = np.bincount(np.concatenate([np.unique(d) for d in draws]), minlength=n)
    used = counts[counts > 0]
    return {"draws_per_market": cfg["customers_per_geo"], "hillstrom_customers": n,
            "with_replacement": True,
            "share_unique_within_market": [min(within_unique), float(np.mean(within_unique)), max(within_unique)],
            "distinct_customers_used": int(len(used)),
            "share_of_used_customers_in_2plus_markets": float(np.mean(used >= 2)),
            "max_markets_sharing_one_customer": int(used.max()),
            "kish_share_of_sampling_weights": [min(kish), float(np.mean(kish)), max(kish)],
            "tilt_range": [float(tilt.min()), float(tilt.max())]}


def logit_model(df: pd.DataFrame) -> dict:
    pop = sim.population(df)
    names = ["const", "zh", "zr", "mens", "womens", "phone", "multi"]
    X = np.column_stack([np.ones(len(df))] + [pop[k] for k in names[1:]])
    ctrl = (df["arm"] == "control").to_numpy()
    Xc, yc = X[ctrl], df["conversion"].to_numpy(float)[ctrl]
    fit = sm.Logit(yc, Xc).fit(disp=0)
    p = fit.predict(Xc)
    # Out-of-fold AUC, 5 stratified folds.
    oof = np.empty(len(yc))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(Xc, yc):
        oof[te] = sm.Logit(yc[tr], Xc[tr]).fit(disp=0).predict(Xc[te])
    p_all = 1 / (1 + np.exp(-(X @ fit.params)))          # every customer, all arms
    q = pd.qcut(p, 5, labels=False)
    calib = [{"quintile": int(k), "n": int(np.sum(q == k)), "mean_predicted": p[q == k].mean(),
              "observed": yc[q == k].mean(), "conversions": int(yc[q == k].sum())} for k in range(5)]
    return {"model": "unpenalized maximum-likelihood logistic regression (statsmodels Logit)",
            "sample": "Hillstrom control arm", "n": int(ctrl.sum()), "events": int(yc.sum()),
            "parameters_excluding_intercept": len(names) - 1,
            "events_per_parameter": yc.sum() / (len(names) - 1),
            "coefficients": {k: {"estimate": fit.params[i], "se": fit.bse[i], "p_value": fit.pvalues[i]}
                             for i, k in enumerate(names)},
            "mcfadden_pseudo_r2": fit.prsquared, "auc_in_sample": roc_auc_score(yc, p),
            "auc_5fold_out_of_fold": roc_auc_score(yc, oof),
            "mean_predicted_vs_observed": [p.mean(), yc.mean()],
            "calibration_by_quintile": calib,
            "predicted_two_week_rate_all_customers": {
                "min": float(p_all.min()), "max": float(p_all.max())}}


def effect_conversion(customers: pd.DataFrame, cfg: dict) -> dict:
    l0 = customers["l0"].to_numpy()
    mu0 = 0.5 / (1 + np.exp(-l0))
    mu1 = 0.5 / (1 + np.exp(-(l0 + cfg["effect_logit"])))
    tau = mu1 - mu0
    approx = cfg["effect_logit"] * mu0 * (1 - 2 * mu0)      # first-order Taylor
    return {"customer_weekly_mu0": [mu0.min(), mu0.mean(), mu0.max()],
            "customer_weekly_tau": [tau.min(), tau.mean(), tau.max()],
            "customer_relative_lift": [(tau / mu0).min(), (tau / mu0).mean(), (tau / mu0).max()],
            "exp_effect_minus_1": np.exp(cfg["effect_logit"]) - 1,
            "max_abs_error_first_order_approx_relative": float(np.max(np.abs(approx - tau) / tau))}


def bounds(customers, aov, cfg) -> dict:
    lo, hi, fails = [], [], 0
    for s in range(BOUND_SEEDS):
        try:
            panel, truth = gp.simulate(customers, aov, cfg, seed=100_000 + s)
        except ValueError:
            fails += 1
            continue
        m = panel["baseline_propensity"].mean()
        lo.append(truth["true_y0"].min() / m)
        hi.append(truth["true_y1"].max())
    return {"seeds": BOUND_SEEDS, "failures": fails,
            "min_y0_over_mean_baseline": [float(np.min(lo)), float(np.percentile(lo, 1))],
            "max_y1": float(np.max(hi))}


def assignment_invariance(customers, aov, cfg) -> dict:
    """Change every outcome-side setting; assignment and eligibility must not move."""
    ref, _ = gp.simulate(customers, aov, cfg, seed=11)
    changed = {"effect_logit": 0.5, "trend": -0.2, "season_amplitude": 0.0,
               "noise_sd": 0.01, "noise_ar": 0.9, "week_shock_sd": 0.0}
    alt, _ = gp.simulate(customers, aov, {**cfg, **changed}, seed=11)
    same = all(ref[c].equals(alt[c]) for c in ["treated", "eligibility_score", "baseline_propensity"])
    return {"settings_changed": changed, "assignment_and_scores_identical": bool(same),
            "outcomes_changed": bool(not ref["conversion_count"].equals(alt["conversion_count"]))}


def inference_rep(customers, aov, cfg, seed):
    panel, truth = gp.simulate(customers, aov, cfg, seed=seed)
    att = gp.att(panel, truth)["equal"]
    m = did.did_market_level(panel)
    tau_treated = truth.loc[(panel["treatment"] == 1) & (panel["week"] == cfg["treatment_start"]),
                            "true_treatment_effect"]
    return {"att": att, "est": m["estimate"], "se": m["se"], "df": m["df"],
            "tau_sd_treated": tau_treated.std(ddof=1),
            "se_twfe_cluster": did.twfe(panel)["se"],
            "p_wild_zero": did.wild_bootstrap_p(panel, N_BOOT, seed=seed),
            "p_wild_at_truth": did.wild_bootstrap_p(panel, N_BOOT, seed=seed, null=att)}


def inference(customers, aov, cfg) -> tuple[dict, pd.DataFrame]:
    out, frames = {}, {}
    for label, c in [("effect", cfg), ("null", {**cfg, "effect_logit": 0.0})]:
        r = pd.DataFrame(Parallel(n_jobs=-1)(
            delayed(inference_rep)(customers, aov, c, 100_000 + s) for s in range(REPS)))
        frames[label] = r

        def rate(x):
            return {"rate": float(x.mean()), "mc_se": float(np.sqrt(x.mean() * (1 - x.mean()) / len(x)))}

        q = stats.t.ppf(0.975, r["df"])
        mean_att = r["att"].mean()
        out[label] = {
            "wild_bootstrap": {"n_boot": N_BOOT,
                               "coverage_by_test_inversion": rate(r["p_wild_at_truth"] > 0.05),
                               "rejection_rate_h0_zero": rate(r["p_wild_zero"] < 0.05)},
            "welch": {"coverage_of_panel_att": rate(np.abs(r["est"] - r["att"]) <= q * r["se"]),
                      "coverage_of_mean_att_over_panels": rate(np.abs(r["est"] - mean_att) <= q * r["se"]),
                      "sd_of_error_vs_panel_att": r["est"].sub(r["att"]).std(ddof=1),
                      "sd_of_estimate": r["est"].std(ddof=1),
                      "sd_of_panel_att": r["att"].std(ddof=1),
                      "rms_se": float(np.sqrt(np.mean(r["se"] ** 2))),
                      "mean_sd_of_tau_g_within_treated": r["tau_sd_treated"].mean()},
            "twfe_cluster_se_over_welch_se": float((r["se_twfe_cluster"] / r["se"]).mean())}
    err_e = frames["effect"]["est"] - frames["effect"]["att"]
    err_n = frames["null"]["est"] - frames["null"]["att"]
    out["common_random_numbers"] = {
        "corr_of_errors_effect_vs_null": float(np.corrcoef(err_e, err_n)[0, 1]),
        "note": "same seeds in both scenarios -> errors nearly identical; not two pieces of evidence"}
    return out, frames


def main() -> dict:
    df = data.load()
    customers, facts = gp.calibrate(df)
    aov = facts["average_order_value"]
    cfg = gp.load_config()
    inf, _ = inference(customers, aov, cfg)
    out = {"composition": composition(customers, cfg), "logit_model": logit_model(df),
           "effect_conversion": effect_conversion(customers, cfg),
           "probability_bounds": bounds(customers, aov, cfg),
           "assignment_invariance": assignment_invariance(customers, aov, cfg),
           "ground_truth_separation": {"panel_columns": gp.PANEL_COLUMNS,
                                       "truth_columns": gp.TRUTH_COLUMNS},
           "inference": inf}
    data.save_json(out, "quasi_did_audit.json")
    return out


if __name__ == "__main__":
    import json
    print(json.dumps(main(), indent=1, default=data._to_builtin))
