"""Phase 1: semi-synthetic geographic panel and baseline difference-in-differences.

1. One illustrative panel: naive comparisons, 2 x 2 DiD, interaction regression, TWFE,
   market-level Welch t, wild cluster bootstrap, against the known ATT.
2. Validation Monte Carlo (valid parallel trends): bias, RMSE and CI coverage, plus the
   false-positive rate when the true effect is zero.

Outputs: results/quasi_did.json, results/quasi_geo_panel_dictionary.csv,
results/figures/quasi_did_trends.png.
"""

import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats

from upliftlab import data
from upliftlab.quasi import did
from upliftlab.quasi import geo_panel as gp

REPS = 500

DICTIONARY = {
    "geo_id": ("panel", "simulated market identifier"),
    "week": ("panel", "simulated week, 1..52"),
    "population": ("panel", "simulated eligible customers in the market (constant over weeks)"),
    "treated": ("panel", "market is in the campaign group (simulated assignment)"),
    "post": ("panel", "week is on or after the launch week"),
    "treatment": ("panel", "campaign running in this market-week = treated x post"),
    "treatment_start": ("panel", "launch week (common to all treated markets)"),
    "conversion_count": ("panel", "simulated conversions, Binomial(population, rate)"),
    "conversion_rate": ("panel", "conversion_count / population"),
    "revenue": ("panel", "conversion_count x Hillstrom control-arm average order value"),
    "baseline_propensity": ("panel", "mean calibrated weekly conversion probability of the "
                            "market's (real) Hillstrom customers; pre-treatment"),
    "eligibility_score": ("panel", "pre-treatment campaign score in (0, 1); drives assignment"),
    "seasonality": ("truth", "common seasonal component of the rate"),
    "trend": ("truth", "common linear trend of the rate"),
    "week_shock": ("truth", "common week-specific shock"),
    "geo_effect": ("truth", "market-specific random level effect alpha_g"),
    "noise": ("truth", "market-week AR(1) shock e_gt"),
    "true_y0": ("truth", "expected rate without the campaign, Y_gt(0)"),
    "true_y1": ("truth", "expected rate with the campaign, Y_gt(1)"),
    "true_treatment_effect": ("truth", "Y_gt(1) - Y_gt(0) = tau_g"),
}


def estimate_all(panel: pd.DataFrame) -> dict:
    out = did.naive_and_did(panel)
    m, tw, twp = did.did_market_level(panel), did.twfe(panel), did.twfe(panel, "population")
    return {**out, "did_market": m["estimate"], "se_market_welch": m["se"],
            "df_market_welch": m["df"], "twfe": tw["estimate"], "se_twfe_cluster": tw["se"],
            "se_twfe_iid": did.twfe_iid_se(panel), "twfe_pop": twp["estimate"],
            "se_twfe_pop_cluster": twp["se"]}


def one_rep(customers, aov, cfg, seed):
    panel, truth = gp.simulate(customers, aov, cfg, seed=seed)
    return {**estimate_all(panel), **{f"att_{k}": v for k, v in gp.att(panel, truth).items()}}


def summarize(reps: pd.DataFrame, n_geos: int) -> dict:
    """Bias / SD / RMSE against each replication's own ATT; coverage of 95% CIs."""
    z = stats.norm.ppf(0.975)
    t_welch = stats.t.ppf(0.975, reps["df_market_welch"])
    t_cl = stats.t.ppf(0.975, n_geos - 1)   # clustered t uses G - 1 df
    rows = {}
    for name, truth in [("before_after", "att_equal"), ("treated_vs_control_post", "att_equal"),
                        ("did_market", "att_equal"), ("twfe", "att_equal"),
                        ("twfe_pop", "att_population")]:
        err = reps[name] - reps[truth]
        rows[name] = {"bias": err.mean(), "mc_se_of_bias": err.std(ddof=1) / np.sqrt(len(err)),
                      "sd": reps[name].std(ddof=1), "rmse": np.sqrt(np.mean(err ** 2))}
    cover = {
        "did_market_welch_t": (np.abs(reps["did_market"] - reps["att_equal"])
                               <= t_welch * reps["se_market_welch"]),
        "twfe_cluster_t": np.abs(reps["twfe"] - reps["att_equal"]) <= t_cl * reps["se_twfe_cluster"],
        "twfe_iid_normal": np.abs(reps["twfe"] - reps["att_equal"]) <= z * reps["se_twfe_iid"],
        "twfe_pop_cluster_t": (np.abs(reps["twfe_pop"] - reps["att_population"])
                                 <= t_cl * reps["se_twfe_pop_cluster"])}
    coverage = {k: {"coverage": v.mean(), "mc_se": np.sqrt(v.mean() * (1 - v.mean()) / len(v))}
                for k, v in cover.items()}
    return {"estimators": rows, "coverage": coverage,
            "sd_over_mean_se": {"twfe_cluster": reps["twfe"].std() / reps["se_twfe_cluster"].mean(),
                                "twfe_iid": reps["twfe"].std() / reps["se_twfe_iid"].mean()}}


def rejection_rate(reps: pd.DataFrame, n_geos: int) -> dict:
    """Share of replications with p < 0.05 (false-positive rate when the effect is 0)."""
    out = {}
    for name, est, se, df in [("did_market_welch_t", "did_market", "se_market_welch", reps["df_market_welch"]),
                              ("twfe_cluster_t", "twfe", "se_twfe_cluster", n_geos - 1),
                              ("twfe_iid_normal", "twfe", "se_twfe_iid", np.inf)]:
        rej = 2 * stats.t.sf(np.abs(reps[est] / reps[se]), df) < 0.05
        out[name] = {"rate": rej.mean(), "mc_se": np.sqrt(rej.mean() * (1 - rej.mean()) / len(rej))}
    return out


def plot(panel, truth, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [2.2, 1]})
    ax = axes[0]
    wk = panel.groupby(["treated", "week"])["conversion_rate"].mean().unstack(0) * 100
    cf = truth[panel["treated"] == 1].groupby("week")["true_y0"].mean() * 100
    ax.plot(wk.index, wk[0], color="#4a5568", label="control markets (observed)")
    ax.plot(wk.index, wk[1], color="#c53030", label="treated markets (observed)")
    ax.plot(cf.index, cf, color="#c53030", ls="--", lw=1.2,
            label="treated markets, true Y(0) (simulation only)")
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo - 0.45 * (hi - lo), hi)          # room for the legend below the lines
    start = panel["treatment_start"].iloc[0]
    ax.axvline(start - 0.5, color="grey", lw=0.8)
    ax.text(start - 0.2, hi, " launch", va="top", fontsize=8, color="grey")
    ax.set_xlabel("week")
    ax.set_ylabel("weekly conversion rate (%)")
    ax.set_title("Market averages: level gap before launch, extra gap after")
    ax.legend(fontsize=8, loc="lower left", handlelength=3)
    ax = axes[1]
    c = did.collapse(panel)
    for t, color, label in [(0, "#4a5568", "control"), (1, "#c53030", "treated")]:
        d = c.loc[c["treated"] == t, "delta"] * 100
        ax.scatter(np.full(len(d), t) + np.random.default_rng(t).uniform(-0.12, 0.12, len(d)),
                   d, color=color, s=18, label=label)
        ax.hlines(d.mean(), t - 0.25, t + 0.25, color=color)
    ax.set_xticks([0, 1], ["control", "treated"])
    ax.set_ylabel("post mean - pre mean (pp)")
    ax.set_title("DiD = gap between group means\nof market-level changes")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> dict:
    customers, facts = gp.calibrate(data.load())
    aov = facts["average_order_value"]
    cfg = gp.load_config()

    panel, truth = gp.simulate(customers, aov, cfg)
    single = {"att": gp.att(panel, truth), "cell_means": did.cell_means(panel).to_dict(),
              "estimates": estimate_all(panel),
              "interaction_regression": did.interaction_regression(panel),
              "market_level": did.did_market_level(panel),
              "wild_bootstrap_p": did.wild_bootstrap_p(panel),
              "treated_vs_control_pre": {
                  k: panel.groupby("treated")[k].mean().to_dict()
                  for k in ["baseline_propensity", "eligibility_score", "population"]},
              "rate_range": [truth["true_y0"].min(), truth["true_y1"].max()]}
    data.FIG_DIR.mkdir(parents=True, exist_ok=True)
    plot(panel, truth, data.FIG_DIR / "quasi_did_trends.png")
    pd.DataFrame([{"column": k, "frame": v[0], "description": v[1]} for k, v in DICTIONARY.items()]
                 ).to_csv(data.RESULTS_DIR / "quasi_geo_panel_dictionary.csv", index=False)

    mc = {}
    for label, overrides in [("effect", {}), ("null", {"effect_logit": 0.0})]:
        c = {**cfg, **overrides}
        t0 = time.perf_counter()
        reps = pd.DataFrame(Parallel(n_jobs=-1)(
            delayed(one_rep)(customers, aov, c, 100_000 + r) for r in range(REPS)))
        mc[label] = {"config": c, "reps": REPS, "seconds": time.perf_counter() - t0,
                     "mean_att_equal": reps["att_equal"].mean(),
                     "mean_att_population": reps["att_population"].mean(),
                     **summarize(reps, c["n_geos"]),
                     "rejection_rate_p05": rejection_rate(reps, c["n_geos"])}

    out = {"calibration": facts, "config": cfg, "single_panel": single, "monte_carlo": mc}
    data.save_json(out, "quasi_did.json")
    return out


if __name__ == "__main__":
    res = main()
    s = res["single_panel"]
    print("ATT", s["att"])
    for k, v in s["estimates"].items():
        print(f"  {k:28s} {v:.6g}")
    print("market-level", s["market_level"], "wild p", s["wild_bootstrap_p"])
    for label, m in res["monte_carlo"].items():
        print(label, f"{m['seconds']:.1f}s", "mean ATT", m["mean_att_equal"])
        for k, v in m["estimators"].items():
            print(f"  {k:26s} bias {v['bias']:+.3g} (MC SE {v['mc_se_of_bias']:.2g}) "
                  f"sd {v['sd']:.3g} rmse {v['rmse']:.3g}")
        for k, v in m["coverage"].items():
            print(f"  cover {k:22s} {v['coverage']:.3f} ± {v['mc_se']:.3f}")
        for k, v in m["rejection_rate_p05"].items():
            print(f"  reject {k:21s} {v['rate']:.3f} ± {v['mc_se']:.3f}")
        print("  sd/mean_se", m["sd_over_mean_se"])
