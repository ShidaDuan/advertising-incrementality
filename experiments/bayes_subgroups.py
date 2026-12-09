"""Extension A - Bayesian hierarchical lift estimation for subgroups with rare conversions.

Subgroups: past-year spend tier x purchase channel (19 non-empty segments, 114-3,840
customers per arm, 0-36 conversions per cell). Outcome: conversion.

1. Real data (Womens and Mens email): no pooling vs complete pooling vs hierarchical;
   convergence diagnostics, posterior predictive checks, prior sensitivity (Womens).
2. Semi-synthetic study with known subgroup effects and the real segment sizes:
   bias, RMSE and 95% interval coverage of the three approaches under two truths.

Run from the repository root:  python -m experiments.bayes_subgroups
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pymc as pm
from joblib import Parallel, delayed

from upliftlab import bayes, data

PRIORS = {
    "default": {},
    "tight sigma_beta ~ HN(0.1)": {"sigma_beta": 0.1},
    "loose sigma_beta ~ HN(2)": {"sigma_beta": 2.0},
    "all wide": {"mu_alpha": (np.log(0.01 / 0.99), 2.5), "sigma_alpha": 2.5,
                 "mu_beta_sd": 2.5, "sigma_beta": 2.5},
}
N_SIM, N_WORKERS = 100, 10
SMALL = 500  # segments with fewer customers per arm than this are "small"


def segment_counts(pair: pd.DataFrame) -> pd.DataFrame:
    g = (pair.groupby(["history_segment", "channel", "treatment"])["conversion"]
         .agg(["size", "sum"]).unstack())
    return pd.DataFrame({"n0": g[("size", 0)], "y0": g[("sum", 0)],
                         "n1": g[("size", 1)], "y1": g[("sum", 1)]}).reset_index()


def counts(seg):
    return [seg[c].to_numpy() for c in ("n0", "y0", "n1", "y1")]


# ------------------------------------------------------------------ real data


def ppc(model, idata, seg, seed) -> dict:
    """Posterior predictive checks: per-cell 95% intervals, and the between-segment spread
    of observed lifts (does the model reproduce the heterogeneity we see?)."""
    with model:
        pp = pm.sample_posterior_predictive(idata, random_seed=seed, progressbar=False)
    r0 = pp.posterior_predictive["obs0"].values.reshape(-1, len(seg))
    r1 = pp.posterior_predictive["obs1"].values.reshape(-1, len(seg))
    n0, y0, n1, y1 = counts(seg)
    inside = [(np.quantile(r, 0.025, 0) <= y) & (y <= np.quantile(r, 0.975, 0))
              for r, y in ((r0, y0), (r1, y1))]
    stat_obs = np.std(y1 / n1 - y0 / n0)
    stat_rep = np.std(r1 / n1 - r0 / n0, axis=1)
    return {"share_cells_in_95pct_ppi": float(np.mean(np.concatenate(inside))),
            "lift_sd_observed": stat_obs, "lift_sd_ppp": float(np.mean(stat_rep >= stat_obs)),
            "total_conversions_observed": int(y0.sum() + y1.sum()),
            "total_conversions_ppi": np.quantile(r0.sum(1) + r1.sum(1), [0.025, 0.975]).tolist()}


def real_data(df) -> dict:
    out = {}
    for arm in ["womens", "mens"]:
        seg = segment_counts(data.arm_pair(df, arm))
        model = bayes.build_model(*counts(seg))
        idata = bayes.sample(model, seed=1)
        hier = bayes.posterior_tau(idata)
        nop, cp = bayes.no_pooling(*counts(seg)), bayes.complete_pooling(*counts(seg))
        post = idata.posterior
        res = {"segments": seg.assign(
                   raw=nop["mean"], raw_lo=nop["lo"], raw_hi=nop["hi"],
                   hier=hier["mean"], hier_lo=hier["lo"], hier_hi=hier["hi"],
                   p_positive=hier["p_positive"]).to_dict(orient="records"),
               "complete_pooling": {"mean": cp["mean"][0], "ci": [cp["lo"][0], cp["hi"][0]]},
               "sigma_beta_posterior": np.quantile(post["sigma_beta"].values, [0.025, 0.5, 0.975]).tolist(),
               "mu_beta_posterior": np.quantile(post["mu_beta"].values, [0.025, 0.5, 0.975]).tolist(),
               "sd_across_segments": {"raw": float(np.std(nop["mean"])), "hier": float(np.std(hier["mean"]))},
               "ci_width_median": {"raw": float(np.median(nop["hi"] - nop["lo"])),
                                   "hier": float(np.median(hier["hi"] - hier["lo"]))},
               "n_segments_raw_ci_excludes_0": int(np.sum(nop["lo"] > 0)),
               "n_segments_p_positive_gt_095": int(np.sum(hier["p_positive"] > 0.95)),
               "diagnostics": bayes.diagnostics(idata), "ppc": ppc(model, idata, seg, seed=2)}
        if arm == "womens":
            res["prior_sensitivity"] = prior_sensitivity(seg, hier["mean"])
        plot_shrinkage(seg, nop, hier, cp, arm)
        out[arm] = res
    return out


def prior_sensitivity(seg, default_mean) -> dict:
    out = {}
    for name, prior in PRIORS.items():
        idata = bayes.sample(bayes.build_model(*counts(seg), prior=prior), seed=3)
        h = bayes.posterior_tau(idata)
        out[name] = {"sigma_beta_median": float(np.median(idata.posterior["sigma_beta"].values)),
                     "segment_means": h["mean"].tolist(),
                     "max_abs_change_vs_default_pp": float(np.max(np.abs(h["mean"] - default_mean)) * 100),
                     "sd_across_segments": float(np.std(h["mean"])),
                     "n_p_positive_gt_095": int(np.sum(h["p_positive"] > 0.95)),
                     "diagnostics": bayes.diagnostics(idata)}
    return out


def plot_shrinkage(seg, nop, hier, cp, arm) -> None:
    data.FIG_DIR.mkdir(parents=True, exist_ok=True)
    order = np.argsort(seg["n0"] + seg["n1"])
    y = np.arange(len(seg))
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.errorbar(nop["mean"][order] * 100, y + 0.15,
                xerr=[(nop["mean"] - nop["lo"])[order] * 100, (nop["hi"] - nop["mean"])[order] * 100],
                fmt="o", color="#a0aec0", ms=4, label="no pooling (Agresti-Caffo 95% CI)")
    ax.errorbar(hier["mean"][order] * 100, y - 0.15,
                xerr=[(hier["mean"] - hier["lo"])[order] * 100, (hier["hi"] - hier["mean"])[order] * 100],
                fmt="o", color="#2b6cb0", ms=4, label="hierarchical (95% credible interval)")
    ax.axvline(cp["mean"][0] * 100, color="#c53030", lw=1, label="complete pooling")
    ax.axvline(0, color="grey", lw=0.6)
    labels = [f"{s.split(') ')[1]} / {c} (n={n0 + n1:,})".replace("$", r"\$") for s, c, n0, n1 in
              seg[["history_segment", "channel", "n0", "n1"]].to_numpy()[order]]
    ax.set_yticks(y, labels, fontsize=7)
    ax.set_xlabel("conversion lift (pp)")
    ax.set_title(f"{arm} email: conversion lift by segment (largest at top)")
    ax.legend(fontsize=7, loc="upper right")
    fig.tight_layout()
    fig.savefig(data.FIG_DIR / f"bayes_shrinkage_{arm}.png", dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------ semi-synthetic


def true_effects(regime, G, rng):
    if regime == "exchangeable":  # matches the model's assumption
        return rng.normal(0.45, 0.35, G)
    beta = np.full(G, 0.2)  # "outliers": three random segments respond strongly
    beta[rng.choice(G, 3, replace=False)] = 1.5
    return beta


def sim_chunk(regime, seeds, n0, n1, alpha):
    """Fit many simulated datasets with one compiled model (data swapped in place)."""
    G = len(n0)
    model = bayes.build_model(n0, np.zeros(G), n1, np.zeros(G))
    rows = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        beta = true_effects(regime, G, rng)
        p0, p1 = 1 / (1 + np.exp(-alpha)), 1 / (1 + np.exp(-(alpha + beta)))
        y0, y1 = rng.binomial(n0, p0), rng.binomial(n1, p1)
        with model:
            pm.set_data({"y0": y0, "y1": y1})
        idata = bayes.sample(model, seed=seed, draws=500, tune=500, cores=1)
        est = {"no_pooling": bayes.no_pooling(n0, y0, n1, y1),
               "complete_pooling": bayes.complete_pooling(n0, y0, n1, y1),
               "hierarchical": bayes.posterior_tau(idata)}
        diag = bayes.diagnostics(idata)
        for name, e in est.items():
            for g in range(G):
                rows.append({"regime": regime, "seed": seed, "method": name, "segment": g,
                             "n_per_arm": (n0[g] + n1[g]) / 2, "outlier": beta[g] > 1,
                             "truth": p1[g] - p0[g], "est": e["mean"][g],
                             "lo": e["lo"][g], "hi": e["hi"][g],
                             "max_r_hat": diag["max_r_hat"], "divergences": diag["divergences"]})
    return rows


def semi_synthetic(df) -> dict:
    seg = segment_counts(data.arm_pair(df, "womens"))
    n0, y0, n1, y1 = counts(seg)
    # Baseline log-odds per segment: smoothed pooled conversion rate, kept fixed.
    alpha = np.log((y0 + y1 + 0.5) / (n0 + n1 - y0 - y1 + 0.5)) - 0.25
    jobs = [(regime, list(range(1000 * r + w, 1000 * r + N_SIM, N_WORKERS)))
            for r, regime in enumerate(["exchangeable", "outliers"]) for w in range(N_WORKERS)]
    chunks = Parallel(n_jobs=N_WORKERS)(delayed(sim_chunk)(reg, s, n0, n1, alpha) for reg, s in jobs)
    sim = pd.DataFrame([row for c in chunks for row in c])
    sim["err"] = sim["est"] - sim["truth"]
    sim["covered"] = (sim["lo"] <= sim["truth"]) & (sim["truth"] <= sim["hi"])
    sim["width"] = sim["hi"] - sim["lo"]
    sim["size"] = np.where(sim["n_per_arm"] < SMALL, "small", "large")
    sim.to_csv(data.RESULTS_DIR / "bayes_simulation_rows.csv", index=False)

    def agg(d):
        return pd.Series({"rmse_pp": np.sqrt(np.mean(d["err"] ** 2)) * 100,
                          "mean_bias_pp": d["err"].mean() * 100,
                          "coverage": d["covered"].mean(), "mean_width_pp": d["width"].mean() * 100})

    overall = sim.groupby(["regime", "method"]).apply(agg, include_groups=False).reset_index()
    by_size = sim.groupby(["regime", "method", "size"]).apply(agg, include_groups=False).reset_index()
    by_outlier = (sim[sim["regime"] == "outliers"].groupby(["method", "outlier"])
                  .apply(agg, include_groups=False).reset_index())
    hier = sim[sim["method"] == "hierarchical"].drop_duplicates("seed")
    return {"n_sim_per_regime": N_SIM, "overall": overall.to_dict(orient="records"),
            "by_segment_size": by_size.to_dict(orient="records"),
            "outlier_regime_by_segment_type": by_outlier.to_dict(orient="records"),
            "sampler": {"max_r_hat": float(hier["max_r_hat"].max()),
                        "fits_with_divergences": int((hier["divergences"] > 0).sum()),
                        "total_divergences": int(hier["divergences"].sum())}}


def main() -> dict:
    df = data.load()
    out = {"real_data": real_data(df), "semi_synthetic": semi_synthetic(df)}
    data.save_json(out, "bayes_subgroups.json")
    return out


if __name__ == "__main__":
    out = main()
    for arm, r in out["real_data"].items():
        print(f"\n== {arm}: complete pooling {r['complete_pooling']}")
        print({k: r[k] for k in ("sigma_beta_posterior", "mu_beta_posterior", "sd_across_segments",
                                 "ci_width_median", "n_segments_raw_ci_excludes_0",
                                 "n_segments_p_positive_gt_095", "diagnostics", "ppc")})
        seg = pd.DataFrame(r["segments"])
        cols = ["history_segment", "channel", "n0", "y0", "n1", "y1", "raw", "raw_lo", "raw_hi",
                "hier", "hier_lo", "hier_hi", "p_positive"]
        with pd.option_context("display.width", 220):
            print(seg[cols].round(4).to_string(index=False))
        for name, p in r.get("prior_sensitivity", {}).items():
            print(name, {k: v for k, v in p.items() if k != "segment_means"})
    s = out["semi_synthetic"]
    with pd.option_context("display.width", 200):
        for key in ("overall", "by_segment_size", "outlier_regime_by_segment_type"):
            print(f"\n{key}\n", pd.DataFrame(s[key]).round(4).to_string(index=False))
    print(s["sampler"])
