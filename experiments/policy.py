"""Part 1.3 - Targeting policies valued on the untouched holdout.

Economic assumptions (not in the data; stated so they can be challenged):
- Gross margin on revenue: 30%.
- Cost per email: $0.10 (sending plus an allowance for fatigue / unsubscribes).
  Sensitivity to this cost is reported.
- Value of one incremental conversion (used only by the threshold rule):
  margin x average order value of buyers in the training set.
Profit = margin x incremental revenue - cost x emails sent, vs emailing no one.

The model policies use conversion-uplift scores from models fit on the training set; the
model was selected by cross-fitted Qini on the training set. The holdout was not used for
any choice, so the values below are honest estimates for these fixed policies.

Run from the repository root (after experiments.uplift):  python -m experiments.policy
"""

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from upliftlab import data, metrics, policy

MARGIN, COST, TOP, PER = 0.30, 0.10, 0.30, 10_000
COSTS = [0.02, 0.05, 0.10, 0.25, 0.50]
N_BOOT = 1000


def main() -> dict:
    df = data.load()
    train, holdout = data.holdout_split(df)
    aov = train.loc[train["conversion"] == 1, "spend"].mean()
    value_per_conversion = MARGIN * aov
    uplift = json.loads((data.RESULTS_DIR / "uplift.json").read_text())
    scores = pd.read_csv(data.RESULTS_DIR / "uplift_holdout_scores.csv")
    out = {"assumptions": {"margin": MARGIN, "cost_per_email": COST, "top_share": TOP,
                           "per_customers": PER, "aov_train": aov,
                           "value_per_conversion": value_per_conversion, "n_boot": N_BOOT},
           "arms": {}}

    for arm in ["womens", "mens"]:
        ho = data.arm_pair(holdout, arm).merge(scores[scores["arm"] == arm], on="id")
        t, conv, spend = ho["treatment"].to_numpy(), ho["conversion"].to_numpy(float), ho["spend"].to_numpy(float)
        model = next(r["selected_by_oof_qini"] for r in uplift["results"]
                     if r["arm"] == arm and r["outcome"] == "conversion")
        tau = ho[f"conversion__{model}"].to_numpy()

        policies = {
            "email everyone": np.ones(len(ho)),
            "email no one": np.zeros(len(ho)),
            "random 30%": np.full(len(ho), TOP),  # expected value of a random 30% draw
            f"rule: bought {arm} category": ho[arm].to_numpy(float),
            f"model top 30% ({model})": policy.top_share(tau, TOP),
            f"model: uplift x value > cost ({model})": (tau * value_per_conversion > COST).astype(float),
        }
        for m in uplift["models"]:
            if m != "simple_rule":
                policies[f"top 30% by {m}"] = policy.top_share(ho[f"conversion__{m}"].to_numpy(), TOP)

        draws = policy.bootstrap(policies, conv, spend, t, MARGIN, COST, N_BOOT, seed=3)
        rows = []
        for name, pi in policies.items():
            r = policy.evaluate(pi, conv, spend, t, MARGIN, COST)
            rows.append({"policy": name, "emails": r["emails"] * PER,
                         "conversions": r["conversions"] * PER,
                         "conversions_ci": (np.array(metrics.ci(draws[name]["conversions"])) * PER).tolist(),
                         "profit": r["profit"] * PER,
                         "profit_ci": (np.array(metrics.ci(draws[name]["profit"])) * PER).tolist()})

        top_name = f"model top 30% ({model})"
        share = draws[top_name]["conversions"] / draws["email everyone"]["conversions"]
        rule_name = f"rule: bought {arm} category"
        sensitivity = {
            name: {c: policy.evaluate(policies[name], conv, spend, t, MARGIN, c)["profit"] * PER
                   for c in COSTS}
            for name in ["email everyone", rule_name, top_name]
        }
        out["arms"][arm] = {
            "model": model, "n_holdout": len(ho), "policies": rows,
            "top30_share_of_incremental_conversions": {
                "estimate": rows[4]["conversions"] / rows[0]["conversions"],
                "ci": metrics.ci(share)},
            "top30_minus_rule_profit_ci": (np.array(metrics.ci(
                draws[top_name]["profit"] - draws[rule_name]["profit"])) * PER).tolist(),
            "top30_minus_everyone_profit_ci": (np.array(metrics.ci(
                draws[top_name]["profit"] - draws["email everyone"]["profit"])) * PER).tolist(),
            "profit_by_cost_per_email": sensitivity,
        }
        plot(rows[:6], arm)

    data.save_json(out, "policy.json")
    return out


def plot(rows, arm) -> None:
    data.FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), sharey=True)
    labels = [r["policy"] for r in rows]
    for ax, key, title in zip(axes, ["conversions", "profit"],
                              ["incremental conversions", "profit ($)"]):
        vals = [r[key] for r in rows]
        lo = [r[key] - r[f"{key}_ci"][0] for r in rows]
        hi = [r[f"{key}_ci"][1] - r[key] for r in rows]
        ax.barh(range(len(rows)), vals, xerr=[lo, hi], color="#2b6cb0", alpha=0.8, capsize=3)
        ax.axvline(0, color="grey", lw=0.8)
        ax.set_title(f"{title} per 10,000 customers")
    axes[0].set_yticks(range(len(rows)), labels, fontsize=8)
    axes[0].invert_yaxis()
    fig.suptitle(f"{arm} email: targeting policies on the holdout (95% bootstrap CI)")
    fig.tight_layout()
    fig.savefig(data.FIG_DIR / f"policy_{arm}.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    res = main()
    print(res["assumptions"])
    for arm, a in res["arms"].items():
        print(f"\n== {arm} (model {a['model']}, holdout n={a['n_holdout']})")
        for r in a["policies"]:
            print(f"  {r['policy']:42s} emails={r['emails']:7.0f} conv={r['conversions']:6.1f} "
                  f"[{r['conversions_ci'][0]:6.1f},{r['conversions_ci'][1]:6.1f}] "
                  f"profit={r['profit']:7.0f} [{r['profit_ci'][0]:7.0f},{r['profit_ci'][1]:7.0f}]")
        s = a["top30_share_of_incremental_conversions"]
        print(f"  top30 share of incremental conversions: {s['estimate']:.2f} CI {s['ci']}")
        print(f"  top30 - rule profit CI: {a['top30_minus_rule_profit_ci']}")
        print(f"  top30 - everyone profit CI: {a['top30_minus_everyone_profit_ci']}")
        print(f"  cost sensitivity: {a['profit_by_cost_per_email']}")
