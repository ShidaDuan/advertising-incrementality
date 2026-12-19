"""Extension B - Causal robustness on semi-synthetic data with known estimands.

Three scenarios (see upliftlab/simulation.py for the data-generating process):
  1. confounding strength: gamma in {0, 0.25, 0.5, 0.75, 1.0}
  2. poor overlap:         gamma = 0.5, eta in {0, 1, 2, 3}   (selection on an outcome-irrelevant covariate)
  3. unobserved confounder: gamma = 0.5, rho in {0, 0.5, 1.0, 1.5}

Each setting: 200 independent samples of 10,000 customers. Every estimator is scored
against its own target: DML (partially linear) against the overlap-weighted ATE, all
others against the ATE. DML is also reported against the ATE for contrast.

Run from the repository root:  python -m experiments.robustness
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from upliftlab import data
from upliftlab import observational as obs
from upliftlab import simulation as sim

N, REPS = 10_000, 200
SETTINGS = (
    [("confounding", dict(gamma=g)) for g in (0.0, 0.25, 0.5, 0.75, 1.0)]
    + [("overlap", dict(gamma=0.5, eta=e)) for e in (0.0, 1.0, 2.0, 3.0)]
    + [("unobserved", dict(gamma=0.5, rho=r)) for r in (0.0, 0.5, 1.0, 1.5)]
)
TARGET = {name: "ate" for name in obs.ESTIMATORS} | {"dml_plr": "oate"}


def one_rep(pop, params, seed):
    X, t, y = sim.draw(pop, N, seed=seed, **params)
    nuis = obs.crossfit_nuisances(X, t, y, seed=seed)
    out = {}
    for name, f in obs.ESTIMATORS.items():
        out[name] = f(X, t, y, nuisances=nuis) if name in ("aipw", "dml_plr") else f(X, t, y)
    e = obs.propensity(X, t)
    w = np.where(t == 1, 1 / e, 1 / (1 - e))
    out["diag"] = {"ess_share": (obs.kish_ess(w[t == 1]) + obs.kish_ess(w[t == 0])) / N,
                   "share_clipped": np.mean((e <= obs.CLIP) | (e >= 1 - obs.CLIP)),
                   "max_weight": w.max(), "share_treated": t.mean()}
    return out


def main() -> dict:
    pop = sim.population(data.load())
    tasks = [(i, rep) for i in range(len(SETTINGS)) for rep in range(REPS)]
    reps = Parallel(n_jobs=-1)(
        delayed(one_rep)(pop, SETTINGS[i][1], seed=10_000 * i + rep) for i, rep in tasks)

    rows, settings_out = [], []
    for i, (scenario, params) in enumerate(SETTINGS):
        truth = sim.estimands(pop, **params, n_u=32 if params.get("rho") else 1)
        res = [r for (j, _), r in zip(tasks, reps) if j == i]
        diag = {k: float(np.mean([r["diag"][k] for r in res])) for k in res[0]["diag"]}
        settings_out.append({"scenario": scenario, **params, **truth, **diag})
        for name in obs.ESTIMATORS:
            est = [r[name][0] for r in res]
            se = [r[name][1] for r in res]
            targets = [TARGET[name]] + (["ate"] if name == "dml_plr" else [])
            for target in targets:
                s = obs.summarize(est, se, truth[target])
                rows.append({"scenario": scenario, **params, "estimator": name,
                             "target": target, "truth": truth[target], **s,
                             "se_over_sd": s["mean_se"] / s["sd"], **diag})

    table = pd.DataFrame(rows).fillna({"eta": 0.0, "rho": 0.0})
    table.to_csv(data.RESULTS_DIR / "robustness_summary.csv", index=False)
    out = {"n": N, "reps": REPS, "coefficients": {"mu0": sim.B0, "logit_effect": sim.TAU},
           "settings": settings_out, "summary": table.to_dict(orient="records")}
    data.save_json(out, "robustness.json")
    plot(table)
    return out


def plot(table: pd.DataFrame) -> None:
    """Figure 1: bias / RMSE / coverage of adjusted estimators against their own target
    (naive omitted: its bias of 3-11 pp would flatten every other line).
    Figure 2: what DML-PLR estimates, and how much data IPW effectively uses."""
    data.FIG_DIR.mkdir(parents=True, exist_ok=True)
    own = table[(table["estimator"].map(TARGET) == table["target"]) & (table["estimator"] != "naive")]
    scen = [("confounding", "gamma", "selection strength gamma"),
            ("overlap", "eta", "overlap stress eta (gamma = 0.5)"),
            ("unobserved", "rho", "unobserved confounding rho (gamma = 0.5)")]
    rows = [("bias", "bias (pp)", 100), ("rmse", "RMSE (pp)", 100), ("coverage", "95% CI coverage", 1)]
    fig, axes = plt.subplots(3, 3, figsize=(12, 8.5), sharex="col")
    for c, (s, knob, label) in enumerate(scen):
        sub = own[own["scenario"] == s]
        for r, (m, mlabel, k) in enumerate(rows):
            ax = axes[r, c]
            for name in [n for n in obs.ESTIMATORS if n != "naive"]:
                d = sub[sub["estimator"] == name].sort_values(knob)
                ax.plot(d[knob], d[m] * k, marker="o", ms=3, label=name)
            ax.axhline({"bias": 0, "rmse": 0, "coverage": 0.95}[m], color="grey", lw=0.8, ls="--")
            if m == "coverage":
                ax.set_ylim(0, 1.02)
            if c == 0:
                ax.set_ylabel(mlabel)
            if r == 2:
                ax.set_xlabel(label)
        axes[0, c].set_title(s)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Semi-synthetic benchmark, n = 10,000, 200 reps per point. "
                 "DML-PLR scored vs the overlap-weighted ATE, others vs the ATE", y=1.0)
    fig.tight_layout()
    fig.savefig(data.FIG_DIR / "robustness.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    for s, knob, ls, mk in [("confounding", "gamma", "-", "o"), ("overlap", "eta", "--", "s")]:
        d = table[(table["scenario"] == s) & (table["estimator"] == "dml_plr")]
        for target, color in [("ate", "#c53030"), ("oate", "#2b6cb0")]:
            dd = d[d["target"] == target].sort_values(knob)
            axes[0].plot(dd[knob], dd["bias"] * 100, ls=ls, marker=mk, ms=3, color=color,
                         label=f"vs {target.upper()}, {s} ({knob})")
        e = table[(table["scenario"] == s) & (table["estimator"] == "ipw")].sort_values(knob)
        axes[1].plot(e[knob], e["ess_share"], ls=ls, marker=mk, ms=3, color="k", label=f"{s} ({knob})")
    axes[0].axhline(0, color="grey", lw=0.8)
    axes[0].set_xlabel("gamma or eta")
    axes[0].set_ylabel("DML-PLR bias (pp)")
    axes[0].set_title("DML-PLR is unbiased for the OATE, not the ATE")
    axes[0].legend(fontsize=7, handlelength=4)
    axes[1].set_xlabel("gamma or eta")
    axes[1].set_ylabel("Kish ESS of IPW weights / n")
    axes[1].set_ylim(0, 1.05)
    axes[1].set_title("Effective sample size of inverse-propensity weights")
    axes[1].legend(fontsize=7, handlelength=4)
    fig.tight_layout()
    fig.savefig(data.FIG_DIR / "robustness_estimand_ess.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    out = main()
    for s in out["settings"]:
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in s.items()})
    t = pd.DataFrame(out["summary"])
    cols = ["scenario", "gamma", "eta", "rho", "estimator", "target", "truth", "bias",
            "mc_se_of_bias", "rmse", "coverage", "se_over_sd"]
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(t[cols].round(4).to_string(index=False))
