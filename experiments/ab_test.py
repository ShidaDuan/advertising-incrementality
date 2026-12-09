"""Part 1.1 - A/B readout of the Hillstrom experiment.

Run from the repository root:  python -m experiments.ab_test
"""

import matplotlib.pyplot as plt
import numpy as np

from upliftlab import data, stats

N_BOOT = 5000
EMAILS = ["mens", "womens"]


def main() -> dict:
    df = data.load()
    X = data.features(df)
    out = {"n_customers": len(df)}

    # --- Data summary
    out["summary"] = (df.groupby("arm")[data.OUTCOMES].mean()
                      .assign(n=df.groupby("arm").size()).round(6).to_dict(orient="index"))
    out["n_buyers"] = int(df["conversion"].sum())

    # --- Randomization checks: sample ratio and covariate balance
    arms = ["control", "mens", "womens"]
    out["srm"] = stats.srm_test([(df["arm"] == a).sum() for a in arms], [1 / 3] * 3)
    out["balance_smd"] = {
        arm: {f: stats.smd(X[df["arm"] == arm, j], X[df["arm"] == "control", j])
              for j, f in enumerate(data.FEATURES)}
        for arm in EMAILS
    }
    out["max_abs_smd"] = max(abs(v) for d in out["balance_smd"].values() for v in d.values())

    # --- Effects vs control (primary family: 2 emails x 3 metrics, Holm-adjusted)
    def effect(a, b, metric, seed):
        y1 = df.loc[df["arm"] == a, metric].to_numpy(float)
        y0 = df.loc[df["arm"] == b, metric].to_numpy(float)
        res = stats.diff_in_means(y1, y0)
        res["boot_ci"] = stats.bootstrap_diff_ci(y1, y0, N_BOOT, seed)
        return {"comparison": f"{a} - {b}", "metric": metric, **res}

    primary = [effect(arm, "control", m, seed=i)
               for i, (arm, m) in enumerate((a, m) for a in EMAILS for m in data.OUTCOMES)]
    for row, p in zip(primary, stats.holm([r["p_value"] for r in primary])):
        row["p_holm"] = p
    out["effects"] = primary

    # --- Head-to-head (secondary family of 3 tests, Holm-adjusted separately)
    h2h = [effect("mens", "womens", m, seed=100 + i) for i, m in enumerate(data.OUTCOMES)]
    for row, p in zip(h2h, stats.holm([r["p_value"] for r in h2h])):
        row["p_holm"] = p
    out["head_to_head"] = h2h

    # --- Variance reduction: CUPED on past-year spend, and Lin regression on all covariates
    out["variance_reduction"] = []
    for arm in EMAILS:
        pair = data.arm_pair(df, arm)
        Xp = data.features(pair)[:, data.LINEAR_COLS]
        for m in data.OUTCOMES:
            y, t = pair[m].to_numpy(float), pair["treatment"].to_numpy()
            c = stats.cuped(y, t, pair["history"].to_numpy(float))
            c_log = stats.cuped(y, t, np.log1p(pair["history"].to_numpy(float)))
            lin = stats.regression_adjusted(y, t, Xp)
            out["variance_reduction"].append({
                "arm": arm, "metric": m,
                "corr_history": c["corr"], "cuped_history_var_reduction": c["variance_reduction"],
                "cuped_log_history_var_reduction": c_log["variance_reduction"],
                "lin_all_covariates_var_reduction": 1 - (lin["se"] / c["se_raw"]) ** 2,
                "diff_raw": c["diff_raw"], "diff_cuped": c["diff_cuped"], "diff_lin": lin["diff"],
            })

    # --- Power: what this design could detect, and what a future test would need
    ctrl = df[df["arm"] == "control"]
    n_arm = int((df["arm"] == "control").sum())
    out["power"] = []
    for m in data.OUTCOMES:
        sd0, base = ctrl[m].std(), ctrl[m].mean()
        row = {"metric": m, "baseline": base, "n_per_arm": n_arm,
               "mde_abs": stats.mde(sd0, sd0, n_arm, n_arm)}
        row["mde_relative"] = row["mde_abs"] / base
        for lift in (0.05, 0.10, 0.20):
            # Binary: the treated-arm SD follows from the hypothesized rate.
            # Spend: assume equal SDs (a planning approximation).
            sd1 = np.sqrt(base * (1 + lift) * (1 - base * (1 + lift))) if m != "spend" else sd0
            row[f"n_per_arm_for_{int(lift * 100)}pct_lift"] = stats.n_per_arm(sd1, sd0, base * lift)
        out["power"].append(row)

    plot_effects(primary)
    data.save_json(out, "ab_test.json")
    return out


def plot_effects(rows) -> None:
    data.FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(11, 2.8))
    scale = {"visit": (100, "pp"), "conversion": (100, "pp"), "spend": (1, "$ / customer")}
    for ax, m in zip(axes, data.OUTCOMES):
        k, unit = scale[m]
        sub = [r for r in rows if r["metric"] == m]
        for i, r in enumerate(sub):
            lo, hi = r["boot_ci"]
            ax.errorbar(r["diff"] * k, i, xerr=[[(r["diff"] - lo) * k], [(hi - r["diff"]) * k]],
                        fmt="o", color="#2b6cb0", capsize=4)
        ax.axvline(0, color="grey", lw=0.8)
        ax.set_yticks(range(len(sub)), [r["comparison"].split(" - ")[0] for r in sub])
        ax.set_ylim(-0.6, len(sub) - 0.4)
        ax.set_title(f"{m} ({unit})")
    fig.suptitle("Effect of each email vs no email, 95% bootstrap CI", y=1.02)
    fig.tight_layout()
    fig.savefig(data.FIG_DIR / "ab_effects.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    res = main()
    print(f"SRM p = {res['srm']['p_value']:.3f}, max |SMD| = {res['max_abs_smd']:.4f}")
    for r in res["effects"] + res["head_to_head"]:
        print(f"{r['comparison']:16s} {r['metric']:10s} diff={r['diff']:+.5f} "
              f"CI=[{r['ci'][0]:+.5f},{r['ci'][1]:+.5f}] boot=[{r['boot_ci'][0]:+.5f},"
              f"{r['boot_ci'][1]:+.5f}] rel={r['relative_lift']:+.1%} p_holm={r['p_holm']:.2g}")
    for r in res["variance_reduction"]:
        print(f"{r['arm']:7s} {r['metric']:10s} corr={r['corr_history']:.4f} "
              f"CUPED={r['cuped_history_var_reduction']:.3%} "
              f"CUPED(log)={r['cuped_log_history_var_reduction']:.3%} "
              f"Lin={r['lin_all_covariates_var_reduction']:.3%}")
    for r in res["power"]:
        print({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()})
