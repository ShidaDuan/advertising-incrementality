"""Criteo v2.1 on all 13,979,592 rows: do the 2% sample's findings hold?

Reads the Parquet table written by experiments.criteo_spark and reuses the same
estimators as the 2% analysis (stats, observational.aipw, criteo.cace, learners,
metrics). Models are trained on one machine (LightGBM, multi-threaded); Spark is not used
for training.

Differences from the 2% protocol, forced by scale and stated here:
- No 5-fold cross-fitting for uplift *model selection*: with a 4.2M-row holdout, every
  model is reported and compared with paired intervals; nothing is selected.
- Qini intervals use a Poisson bootstrap (100 replicates) instead of row resampling.
- The null distribution of the treatment-prediction AUC is the analytic Mann-Whitney
  standard error instead of 200 permutations.

Run from the repository root (after experiments.criteo_spark):
    python -m experiments.criteo_full
"""

import json
from functools import partial

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from upliftlab import bench, criteo, data, learners, metrics, stats
from upliftlab import observational as obs
from experiments.criteo_spark import PARQUET

THREADS = 12
# Same hyperparameters as everywhere else; only the thread count changes for 14M rows.
learners.LGBM["n_jobs"] = THREADS
obs.LGBM["n_jobs"] = THREADS
OUTCOMES = ["visit", "conversion"]
N_BOOT = 100
BENCH_FRACTIONS = [0.01, 0.1]


def response_model(X, t, y, X_new, seed=0):
    """Baseline targeting score: P(outcome | x), ignoring treatment."""
    return learners._clf(seed).fit(X, y).predict_proba(X_new)[:, 1]


def models(e):
    return {"s_learner": learners.s_learner, "t_learner": learners.t_learner,
            "x_learner": partial(learners.x_learner, propensity=e), "response_model": response_model}


def treatment_predictability(X, t) -> dict:
    p = np.empty(len(t))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(X, t):
        p[te] = LGBMClassifier(**learners.LGBM, random_state=0).fit(X[tr], t[tr]).predict_proba(X[te])[:, 1]
    auc = roc_auc_score(t, p)
    n1, n0 = t.sum(), len(t) - t.sum()
    se0 = np.sqrt((n1 + n0 + 1) / (12 * n1 * n0))  # SE of AUC under H0: no signal
    return {"cv_auc": auc, "null_se": se0, "z": (auc - 0.5) / se0}


def main() -> dict:
    timings = {}
    with bench.track() as tm:
        df = pd.read_parquet(PARQUET)
    timings["load_parquet"] = tm
    X, t = df[criteo.FEATURES].to_numpy(float), df["treatment"].to_numpy()
    d = df["exposure"].to_numpy(float)
    out = {"n": len(df), "treated_share": t.mean(), "rates": df[["visit", "conversion", "exposure"]].mean().to_dict()}

    with bench.track() as tm:
        out["treatment_predictability"] = treatment_predictability(X, t)
    timings["treatment_auc_5fold"] = tm

    out["itt"], out["cace"] = {}, {}
    with bench.track() as tm:
        nuis_d = obs.crossfit_nuisances(X, t, d)
        d_aipw, _ = obs.aipw(X, t, d, nuisances=nuis_d)
    timings["aipw_exposure"] = tm
    for m in OUTCOMES:
        y = df[m].to_numpy(float)
        res = stats.diff_in_means(y[t == 1], y[t == 0])
        with bench.track() as tm:
            res["lin_adjusted"] = stats.regression_adjusted(y, t, X)
        timings[f"lin_{m}"] = tm
        with bench.track() as tm:
            a, a_se = obs.aipw(X, t, y)
        timings[f"aipw_{m}"] = tm
        res["aipw_adjusted"] = {"diff": a, "se": a_se, "ci": [a - 1.959964 * a_se, a + 1.959964 * a_se]}
        out["itt"][m] = res
        out["cace"][m] = criteo.cace(y, t, d) | {"cace_aipw_point": a / d_aipw}
        print(m, "raw", res["diff"], "lin", res["lin_adjusted"]["diff"], "aipw", a, flush=True)

    # --- Uplift: train on the Spark split's training rows, evaluate on its holdout
    tr, ho = df[df["holdout"] == 0], df[df["holdout"] == 1]
    X_tr, X_ho = tr[criteo.FEATURES].to_numpy(float), ho[criteo.FEATURES].to_numpy(float)
    t_tr, t_ho = tr["treatment"].to_numpy(), ho["treatment"].to_numpy()
    out["uplift"] = []
    for m in OUTCOMES:
        y_tr, y_ho = tr[m].to_numpy(float), ho[m].to_numpy(float)
        scores = {}
        for name, f in models(t_tr.mean()).items():
            with bench.track() as tm:
                scores[name] = f(X_tr, t_tr, y_tr, X_ho)
            timings[f"fit_predict_{name}_{m}"] = tm
            print(name, m, round(tm["seconds"], 1), flush=True)
        with bench.track() as tm:
            draws = metrics.bootstrap_poisson(y_ho, t_ho, scores, n_boot=N_BOOT, seed=5)
        timings[f"poisson_bootstrap_{m}"] = tm
        res = {"outcome": m, "n_train": len(tr), "n_holdout": len(ho), "events_holdout": int(y_ho.sum())}
        for name, s in scores.items():
            res[name] = metrics.evaluate(y_ho, t_ho, s) | {"qini_ci": metrics.ci(draws[name])}
            if name != "response_model":
                res[name]["qini_minus_response_ci"] = metrics.ci(draws[name] - draws["response_model"])
        out["uplift"].append(res)
        plot_qini(y_ho, t_ho, scores, m)

    out["model_scaling"] = model_scaling(tr)
    out["timings"] = timings
    out["comparison_with_2pct"] = compare_with_sample(out)
    data.save_json(out, "criteo_full.json")
    return out


def model_scaling(tr: pd.DataFrame) -> list:
    """Single-node training cost vs data size: T-learner (visit) and cross-fitted AIPW."""
    rows = []
    for frac in BENCH_FRACTIONS:
        sub = tr.sample(frac=frac, random_state=1)
        X, t, y = sub[criteo.FEATURES].to_numpy(float), sub["treatment"].to_numpy(), sub["visit"].to_numpy(float)
        with bench.track() as a:
            learners.t_learner(X, t, y, X)
        with bench.track() as b:
            obs.aipw(X, t, y)
        rows.append({"fraction_of_train": frac, "rows": len(sub), "t_learner_seconds": a["seconds"],
                     "t_learner_extra_rss_gb": a["peak_rss_gb"] - a["start_rss_gb"],
                     "aipw_seconds": b["seconds"], "aipw_extra_rss_gb": b["peak_rss_gb"] - b["start_rss_gb"]})
        print(rows[-1], flush=True)
    return rows


def compare_with_sample(full: dict) -> dict:
    """Side-by-side with the 2% sample (results/criteo.json)."""
    s = json.loads((data.RESULTS_DIR / "criteo.json").read_text())
    out = {"treatment_auc": {"sample": s["treatment_predictability"]["cv_auc"],
                             "full": full["treatment_predictability"]["cv_auc"]}}
    for m in OUTCOMES:
        out[f"itt_{m}"] = {k: {"sample": s["itt"][m][key]["diff"] if key else s["itt"][m]["diff"],
                               "full": full["itt"][m][key]["diff"] if key else full["itt"][m]["diff"]}
                           for k, key in [("raw", None), ("lin", "lin_adjusted"), ("aipw", "aipw_adjusted")]}
        su = next(u for u in s["uplift"] if u["outcome"] == m)["holdout"]
        fu = next(u for u in full["uplift"] if u["outcome"] == m)
        out[f"qini_{m}"] = {name: {"sample": su[name]["qini"], "sample_ci": su[name]["qini_ci"],
                                   "full": fu[name]["qini"], "full_ci": fu[name]["qini_ci"]}
                            for name in ["s_learner", "t_learner", "x_learner", "response_model"]}
    return out


def plot_qini(y, t, scores, outcome) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 4))
    for name, s in scores.items():
        x, q = metrics.qini_curve(y, t, s)
        k = max(1, len(x) // 2000)  # thin the 4M-point curve for plotting
        ax.plot(x[::k], q[::k] * 1e4, label=f"{name} ({metrics.qini_coefficient(y, t, s):.3f})",
                ls="--" if name == "response_model" else "-")
    ax.plot([0, 1], [0, q[-1] * 1e4], color="grey", lw=1, label="random")
    ax.set_xlabel("share of users targeted (by score)")
    ax.set_ylabel(f"incremental {outcome}s per 10,000 users")
    ax.set_title(f"Criteo full data: Qini, {outcome} (4.2M holdout)")
    ax.legend(fontsize=8, title="model (Qini coef.)", title_fontsize=8)
    fig.tight_layout()
    fig.savefig(data.FIG_DIR / f"criteo_full_qini_{outcome}.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    out = main()
    print(json.dumps({k: out[k] for k in ("n", "treated_share", "treatment_predictability",
                                          "comparison_with_2pct", "model_scaling")}, indent=1, default=float))
    for m in OUTCOMES:
        r, c = out["itt"][m], out["cace"][m]
        print(m, "raw", r["diff"], r["ci"], "lin", r["lin_adjusted"], "aipw", r["aipw_adjusted"],
              "cace", c["cace"], c["ci"], "cace_aipw", c["cace_aipw_point"])
    for u in out["uplift"]:
        print(u["outcome"], {k: (round(v["qini"], 4), np.round(v["qini_ci"], 4).tolist(),
                                 np.round(v.get("qini_minus_response_ci", []), 4).tolist())
                             for k, v in u.items() if isinstance(v, dict)})
    print({k: (round(v["seconds"], 1), round(v["peak_rss_gb"], 2)) for k, v in out["timings"].items()})
