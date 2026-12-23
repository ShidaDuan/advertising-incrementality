"""Phase 2: event study and robustness scenarios for difference-in-differences.

Each scenario changes ONE setting of the Phase 1 baseline (experiments/configs/geo_panel.json)
and reuses the same seeds, so differences between scenarios come from that change alone.
The predicted direction and source of bias is written down below, before any result.

Outputs: results/quasi_did_scenarios.json, results/figures/quasi_event_study.png,
results/figures/quasi_did_scenarios.png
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
SEED0 = 100_000            # same seeds as Phase 1, so "baseline" reproduces it
PLACEBO_START = 17         # fake launch: weeks 1-16 vs 17-32, all before the real launch

# kind: identification = an identifying assumption fails (bias for the ATT);
#       estimand       = DiD stays valid, but the number it estimates differs from
#                        another quantity one might care about;
#       precision      = no bias in expectation, more noise.
SCENARIOS = [
    {"name": "baseline", "overrides": {}, "kind": "none",
     "change": "Phase 1 baseline: parallel trends holds on the rate scale",
     "prediction": "Unbiased for the ATT; pre-trend and placebo tests reject ~5%."},
    {"name": "differential_trend", "overrides": {"trend_by_baseline": 0.08},
     "kind": "identification",
     "change": "Y(0) trend grows with the market's baseline rate (kappa = 0.08)",
     "prediction": "Positive bias. Treated markets were selected for high baselines, so their "
                   "Y(0) rises faster than controls'. Bias = kappa m (zbar_T - zbar_C) x 26/51, "
                   "where 26/51 is the gap between the mean post and mean pre position on the "
                   "trend. Pre-trend tests have some power: the divergence is already visible "
                   "before launch."},
    {"name": "logit_time_scale", "overrides": {"time_scale": "logit"},
     "kind": "identification",
     "change": "Common time effects and shocks act on log-odds, not rates",
     "prediction": "Negative bias on the rate scale, small. A common log-odds shift moves a "
                   "market's rate in proportion to p(1-p); treated markets have higher p, and "
                   "the post period is on net lower than the pre period (seasonal trough), so "
                   "treated markets would have fallen more. DiD on log-odds is unbiased for the "
                   "log-odds ATT. Rate effects are still additive, so neither scale is exact."},
    {"name": "heterogeneous_effect", "overrides": {"effect_by_eligibility": 0.10},
     "kind": "estimand",
     "change": "Markets with higher eligibility respond more (effect varies with selection)",
     "prediction": "Unbiased for the ATT; above the all-market ATE, because the markets chosen "
                   "for the campaign are the ones that respond most. Not an identification "
                   "failure: with one launch date, DiD averages treated effects."},
    {"name": "temporary_effect", "overrides": {"effect_decay": 0.8},
     "kind": "estimand",
     "change": "Effect decays 20% per week after launch (persistent in baseline)",
     "prediction": "Unbiased for the post-period average ATT, which is now much smaller "
                   "than the launch-week effect and depends on the post-window length. "
                   "The event study shows the decay."},
    {"name": "shock_random_market", "overrides": {"shock_size": 0.3, "shock_target": "random"},
     "kind": "precision",
     "change": "One random market (either group) shifts by +/-30% of its own level from launch",
     "prediction": "No bias on average (the shock is independent of treatment and mean zero); "
                   "larger spread of the estimate, because one market's change jumps."},
    {"name": "shock_treated_market", "overrides": {"shock_size": 0.3, "shock_target": "treated"},
     "kind": "identification",
     "change": "One treated market rises by 30% of its own level from launch (e.g. local event)",
     "prediction": "Positive bias = 0.3 x (level of the hit market) / 10 treated markets, i.e. "
                   "0.3 x mean treated level / 10 on average. Pre-trend tests and pre-period "
                   "placebos cannot detect it: the shock starts exactly at launch."},
    {"name": "spillover", "overrides": {"spillover_share": 0.3},
     "kind": "identification",
     "change": "Control markets receive 30% of their own effect after launch (interference)",
     "prediction": "Negative bias for the direct ATT, = - mean spillover in controls. DiD "
                   "estimates the contrast (direct effect - spillover), not the campaign effect. "
                   "Invisible to pre-trend tests."},
]


def predicted_bias(name, cfg, panel, truth):
    """Bias formulas evaluated with this panel's markets (None where no closed form)."""
    m = panel.groupby("geo_id")["baseline_propensity"].first()
    tr = panel.groupby("geo_id")["treated"].first()
    if name == "differential_trend":
        z = (m - m.mean()) / m.std(ddof=0)
        T = cfg["n_weeks"]
        post_w = np.arange(cfg["treatment_start"], T + 1)
        pre_w = np.arange(1, cfg["treatment_start"])
        gap = ((post_w - 1).mean() - (pre_w - 1).mean()) / (T - 1)
        return cfg["trend_by_baseline"] * m.mean() * (z[tr == 1].mean() - z[tr == 0].mean()) * gap
    if name == "shock_treated_market":
        # Expected over which treated market is hit (uniform): 0.3 x mean treated level / n_T.
        level = m + truth.groupby("geo_id")["geo_effect"].first()
        return cfg["shock_size"] * level[tr == 1].mean() / cfg["n_treated"]
    if name == "spillover":
        return -gp.att(panel, truth)["spillover_on_controls"]
    if name in ("baseline", "heterogeneous_effect", "temporary_effect", "shock_random_market"):
        return 0.0
    return None


def _logit_panel(panel):
    p = (panel["conversion_count"] + 0.5) / (panel["population"] + 1)
    return panel.assign(conversion_rate=np.log(p / (1 - p)))


def one_rep(customers, aov, name, cfg, seed):
    panel, truth = gp.simulate(customers, aov, cfg, seed=seed)
    est = did.did_market_level(panel)
    pt = did.pretrend_tests(panel)
    pl = did.placebo_launch(panel, PLACEBO_START)
    lg = did.did_market_level(_logit_panel(panel))
    a = gp.att(panel, truth)
    return {"est": est["estimate"], "se": est["se"], "df": est["df"], "p": est["p_value"],
            "logit_est": lg["estimate"], "logit_se": lg["se"], "logit_df": lg["df"],
            "joint_p": pt["joint_p"], "joint_cluster_p": pt["joint_cluster_p"],
            "linear_p": pt["linear_p"],
            "placebo_est": pl["estimate"], "placebo_p": pl["p_value"],
            "predicted_bias": predicted_bias(name, cfg, panel, truth),
            **{f"truth_{k}": v for k, v in a.items()}}


def _mean(x):
    x = np.asarray(x, float)
    return {"mean": float(x.mean()), "mc_se": float(x.std(ddof=1) / np.sqrt(len(x)))}


def _rate(x):
    x = np.asarray(x, bool)
    return {"rate": float(x.mean()), "mc_se": float(np.sqrt(x.mean() * (1 - x.mean()) / len(x)))}


def summarize(r: pd.DataFrame) -> dict:
    q = stats.t.ppf(0.975, r["df"])
    ql = stats.t.ppf(0.975, r["logit_df"])
    err = r["est"] - r["truth_equal"]
    passed = r["joint_p"] > 0.05
    out = {
        "att": _mean(r["truth_equal"]),
        "ate_all_markets": _mean(r["truth_ate_all_markets"]),
        "did_contrast_with_spillover": _mean(r["truth_did_contrast_with_spillover"]),
        "did_estimate": _mean(r["est"]),
        "bias_vs_att": _mean(err),
        "bias_vs_ate_all_markets": _mean(r["est"] - r["truth_ate_all_markets"]),
        "bias_vs_spillover_contrast": _mean(r["est"] - r["truth_did_contrast_with_spillover"]),
        "predicted_bias": None if r["predicted_bias"].isna().any() else _mean(r["predicted_bias"]),
        "sd": float(r["est"].std(ddof=1)), "rmse": float(np.sqrt(np.mean(err ** 2))),
        "mean_se": float(r["se"].mean()),
        "sd_of_error_vs_att": float(err.std(ddof=1)),
        "coverage_att": _rate(np.abs(err) <= q * r["se"]),
        "power_h0_zero": _rate(r["p"] < 0.05),
        "pretrend_joint_reject": _rate(r["joint_p"] < 0.05),
        "pretrend_joint_cluster_wald_reject": _rate(r["joint_cluster_p"] < 0.05),
        "pretrend_linear_reject": _rate(r["linear_p"] < 0.05),
        "placebo_reject": _rate(r["placebo_p"] < 0.05),
        "placebo_estimate": _mean(r["placebo_est"]),
        "share_passing_joint_pretrend": float(passed.mean()),
        "bias_vs_att_given_joint_pretrend_passed": _mean(err[passed]),
        "log_odds": {"att": _mean(r["truth_att_log_odds"]),
                     "bias": _mean(r["logit_est"] - r["truth_att_log_odds"]),
                     "coverage": _rate(np.abs(r["logit_est"] - r["truth_att_log_odds"]) <= ql * r["logit_se"])},
    }
    return out


def expected_rates(panel, truth):
    """Expected observed rate per market-week (simulation only): what the data would be
    without binomial noise."""
    return truth["true_y0"] + panel["treatment"] * truth["true_treatment_effect"] + truth["true_spillover"]


def noise_free_event_path(panel, truth, ref=-1):
    e = panel.assign(expected=expected_rates(panel, truth))
    k = e["week"] - e["treatment_start"]
    g = e.assign(k=k).pivot_table(index="k", columns="treated", values="expected")
    gap = g[1] - g[0]
    return gap - gap.loc[ref]


def true_effect_path(panel, truth):
    k = panel["week"] - panel["treatment_start"]
    eff = truth["true_treatment_effect"].where(k >= 0, 0.0)
    return eff[panel["treated"] == 1].groupby(k[panel["treated"] == 1]).mean()


def plot_event_studies(customers, aov, cfg, path):
    shown = ["baseline", "differential_trend", "temporary_effect", "shock_treated_market"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.5), sharex=True, sharey=True)
    out = {}
    for ax, name in zip(axes.ravel(), shown):
        sc = next(s for s in SCENARIOS if s["name"] == name)
        panel, truth = gp.simulate(customers, aov, {**cfg, **sc["overrides"]})
        es = did.event_study(panel)
        pt = did.pretrend_tests(panel)
        out[name] = {"event_study": es.to_dict(orient="list"), "pretrend": pt}
        k = es["event_time"]
        ax.fill_between(k, es["ci_low"] * 1e4, es["ci_high"] * 1e4, color="#90cdf4", alpha=0.5,
                        lw=0, label="pointwise 95% CI")
        ax.plot(k, es["estimate"] * 1e4, "o", ms=2.5, color="#2b6cb0", label="estimate")
        nf = noise_free_event_path(panel, truth)
        ax.plot(nf.index, nf * 1e4, color="k", lw=1, ls=":", label="value without binomial noise (simulation only)")
        te = true_effect_path(panel, truth)
        ax.plot(te.index, te * 1e4, color="#c53030", lw=1.4, label="true effect on treated")
        ax.axhline(0, color="grey", lw=0.6)
        ax.axvline(-0.5, color="grey", lw=0.6)
        ax.set_title(f"{name.replace('_', ' ')}  (joint pre-trend p = {pt['joint_p']:.2f})", fontsize=10)
    for ax in axes[1]:
        ax.set_xlabel("weeks since launch (reference: week -1)")
    for ax in axes[:, 0]:
        ax.set_ylabel("per 10,000 per week")
    axes[0, 0].legend(fontsize=7, loc="upper left", handlelength=3)
    fig.suptitle("Event studies on one simulated panel per scenario (same seed)", y=1.0)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_scenarios(summary, path):
    names = [s["name"] for s in SCENARIOS]
    y = np.arange(len(names))[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1.3, 1]})
    ax = axes[0]
    b = np.array([summary[n]["bias_vs_att"]["mean"] for n in names]) * 1e4
    se = np.array([summary[n]["bias_vs_att"]["mc_se"] for n in names]) * 1e4
    sd = np.array([summary[n]["sd_of_error_vs_att"] for n in names]) * 1e4
    ax.errorbar(b, y, xerr=sd, fmt="none", ecolor="#cbd5e0", elinewidth=6,
                label="± 1 SD of (estimate − ATT)")
    ax.errorbar(b, y, xerr=1.96 * se, fmt="o", color="#2b6cb0", ms=4, capsize=2,
                label="mean bias ± 1.96 MC SE")
    ax.axvline(0, color="grey", lw=0.8)
    ax.set_yticks(y, [n.replace("_", " ") for n in names])
    ax.set_xlabel("DiD bias vs ATT (per 10,000 per week)")
    att = {n: summary[n]["att"]["mean"] * 1e4 for n in names}
    ax.set_title(f"Bias for the ATT (mean ATT {att['baseline']:.2f}; heterogeneous "
                 f"{att['heterogeneous_effect']:.2f}; temporary {att['temporary_effect']:.2f})",
                 fontsize=10)
    ax.legend(fontsize=7, loc="lower right")
    ax = axes[1]
    for j, (key, label, color) in enumerate([("pretrend_joint_reject", "joint pre-trend (Hotelling)", "#2b6cb0"),
                                             ("pretrend_linear_reject", "linear pre-trend", "#805ad5"),
                                             ("placebo_reject", "placebo launch (wk 17)", "#dd6b20")]):
        r = [summary[n][key]["rate"] for n in names]
        ax.barh(y + (1 - j) * 0.27, r, height=0.25, color=color, label=label)
    ax.axvline(0.05, color="grey", lw=0.8, ls="--")
    ax.set_yticks(y, [""] * len(names))
    ax.set_xlim(0, 0.4)
    ax.set_xlabel("share of panels rejecting at 5%")
    ax.set_title("Do the diagnostics notice?")
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> dict:
    customers, facts = gp.calibrate(data.load())
    aov = facts["average_order_value"]
    base_cfg = gp.load_config()
    summary, timing = {}, {}
    for sc in SCENARIOS:
        cfg = {**base_cfg, **sc["overrides"]}
        t0 = time.perf_counter()
        reps = pd.DataFrame(Parallel(n_jobs=-1)(
            delayed(one_rep)(customers, aov, sc["name"], cfg, SEED0 + r) for r in range(REPS)))
        timing[sc["name"]] = time.perf_counter() - t0
        summary[sc["name"]] = {**{k: sc[k] for k in ("change", "kind", "prediction", "overrides")},
                               **summarize(reps)}
    data.FIG_DIR.mkdir(parents=True, exist_ok=True)
    single = plot_event_studies(customers, aov, base_cfg, data.FIG_DIR / "quasi_event_study.png")
    plot_scenarios(summary, data.FIG_DIR / "quasi_did_scenarios.png")
    out = {"reps": REPS, "seed0": SEED0, "placebo_start": PLACEBO_START,
           "pretrend_bin_weeks": 4, "seconds": timing, "scenarios": summary,
           "single_panel_event_studies": single}
    data.save_json(out, "quasi_did_scenarios.json")
    return out


if __name__ == "__main__":
    res = main()
    for n, s in res["scenarios"].items():
        f = lambda d: f"{d['mean'] * 1e4:+.3f} ({d['mc_se'] * 1e4:.3f})"
        pb = s["predicted_bias"]
        print(f"{n:22s} ATT {s['att']['mean'] * 1e4:.3f} bias {f(s['bias_vs_att'])} "
              f"pred {'-' if pb is None else f(pb)} sd {s['sd'] * 1e4:.3f} "
              f"cov {s['coverage_att']['rate']:.3f} joint {s['pretrend_joint_reject']['rate']:.3f} "
              f"clW {s['pretrend_joint_cluster_wald_reject']['rate']:.3f} "
              f"lin {s['pretrend_linear_reject']['rate']:.3f} plac {s['placebo_reject']['rate']:.3f} "
              f"| vsATE {f(s['bias_vs_ate_all_markets'])} vsContrast {f(s['bias_vs_spillover_contrast'])} "
              f"| bias|pass {f(s['bias_vs_att_given_joint_pretrend_passed'])} "
              f"| logodds bias {s['log_odds']['bias']['mean']:+.4f} ({s['log_odds']['bias']['mc_se']:.4f}) "
              f"cov {s['log_odds']['coverage']['rate']:.3f}")
    print(res["seconds"])
