"""Criteo uplift v2.1 on a 2% uniform sample: does the Hillstrom framework transfer to
advertising incrementality measurement?

Same steps, same code: randomization checks -> ITT readout (+ exposure-based CACE) ->
uplift models with cross-fitting on 70% and an untouched 30% holdout.
Baseline: a *response* model (ranks users by predicted visit probability, ignoring the
treatment), the usual alternative to uplift targeting in advertising.

Run from the repository root:  python -m experiments.criteo
"""

from functools import partial

import matplotlib.pyplot as plt
import numpy as np
from lightgbm import LGBMClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict, train_test_split

from upliftlab import criteo, data, learners, metrics, stats
from upliftlab import observational as obs

FRACTION, SEED, N_BOOT = 0.02, 0, 300
OUTCOMES = ["visit", "conversion"]


def response_model(X, t, y, X_new, seed=0):
    """Not an uplift model: P(outcome | x) fitted on everyone, used as a targeting score."""
    return learners._clf(seed).fit(X, y).predict_proba(X_new)[:, 1]


def main() -> dict:
    df = criteo.sample(FRACTION, SEED)
    X, t = df[criteo.FEATURES].to_numpy(float), df["treatment"].to_numpy()
    out = {"fraction": FRACTION, "n": len(df), "treated_share": t.mean(),
           "rates": df[["visit", "conversion", "exposure"]].mean().to_dict()}

    # --- Randomization checks. No design ratio is published for the pooled data beyond
    # "85%", so balance and predictability of treatment from features are the main checks.
    out["balance_smd"] = {f: stats.smd(X[t == 1, j], X[t == 0, j]) for j, f in enumerate(criteo.FEATURES)}
    p_hat = cross_val_predict(LGBMClassifier(**learners.LGBM, random_state=0), X, t, cv=5,
                              method="predict_proba")[:, 1]
    auc = roc_auc_score(t, p_hat)
    rng = np.random.default_rng(1)
    auc_perm = [roc_auc_score(rng.permutation(t), p_hat) for _ in range(200)]
    out["treatment_predictability"] = {"cv_auc": auc, "permutation_auc_95pct": float(np.quantile(auc_perm, 0.95))}

    # --- ITT readout and complier effect of exposure
    out["itt"], out["cace"] = {}, {}
    for m in OUTCOMES:
        y = df[m].to_numpy(float)
        res = stats.diff_in_means(y[t == 1], y[t == 0])
        lin = stats.regression_adjusted(y, t, X)
        res["lin_adjusted"] = lin
        res["lin_variance_reduction"] = 1 - (lin["se"] / res["se"]) ** 2
        # Treatment is slightly predictable from features (consistent with pooled tests
        # that had different treatment ratios), so also report an X-adjusted estimate
        # (doubly robust). Neither estimate is claimed to be the true campaign effect.
        a, a_se = obs.aipw(X, t, y)
        res["aipw_adjusted"] = {"diff": a, "se": a_se, "ci": [a - 1.959964 * a_se, a + 1.959964 * a_se]}
        out["itt"][m] = res
        out["cace"][m] = criteo.cace(y, t, df["exposure"].to_numpy())
        # Adjusted CACE point estimate: AIPW ITT on the outcome / AIPW ITT on exposure.
        d_aipw, _ = obs.aipw(X, t, df["exposure"].to_numpy(float))
        out["cace"][m]["cace_aipw_point"] = a / d_aipw
    p = [out["itt"][m]["p_value"] for m in OUTCOMES]
    for m, ph in zip(OUTCOMES, stats.holm(p)):
        out["itt"][m]["p_holm"] = ph

    # --- Uplift: same protocol as Hillstrom
    strata = df["treatment"].astype(str) + df["conversion"].astype(str)
    tr, ho = train_test_split(df, test_size=data.HOLDOUT_SHARE, stratify=strata, random_state=data.SEED)
    e = tr["treatment"].mean()
    models = {"s_learner": learners.s_learner, "t_learner": learners.t_learner,
              "x_learner": partial(learners.x_learner, propensity=e),
              "response_model": response_model}
    X_tr, X_ho = tr[criteo.FEATURES].to_numpy(float), ho[criteo.FEATURES].to_numpy(float)
    t_tr, t_ho = tr["treatment"].to_numpy(), ho["treatment"].to_numpy()
    out["uplift"] = []
    for m in OUTCOMES:
        y_tr, y_ho = tr[m].to_numpy(float), ho[m].to_numpy(float)
        oof = {k: learners.cross_fit(f, X_tr, t_tr, y_tr) for k, f in models.items()}
        fitted = {k: f(X_tr, t_tr, y_tr, X_ho) for k, f in models.items()}
        res = {"outcome": m, "n_train": len(tr), "n_holdout": len(ho),
               "events_holdout": int(y_ho.sum()),
               "selected_by_oof_qini": max((k for k in models if k != "response_model"),
                                           key=lambda k: metrics.qini_coefficient(y_tr, t_tr, oof[k]))}
        for split, (y, tt, sc, seed) in {"cross_fitted_train": (y_tr, t_tr, oof, 1),
                                         "holdout": (y_ho, t_ho, fitted, 2)}.items():
            draws = metrics.bootstrap(y, tt, sc, n_boot=N_BOOT, seed=seed)
            res[split] = {k: metrics.evaluate(y, tt, s) | {"qini_ci": metrics.ci(draws[k])}
                          for k, s in sc.items()}
            best = res["selected_by_oof_qini"]
            res[split][best]["qini_minus_response_ci"] = metrics.ci(draws[best] - draws["response_model"])
        out["uplift"].append(res)
        plot_qini(y_ho, t_ho, fitted, m)

    data.save_json(out, "criteo.json")
    return out


def plot_qini(y, t, scores, outcome) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 4))
    for name, s in scores.items():
        x, q = metrics.qini_curve(y, t, s)
        ax.plot(x, q * 1e4, label=f"{name} ({metrics.qini_coefficient(y, t, s):.3f})",
                ls="--" if name == "response_model" else "-")
    x, q = metrics.qini_curve(y, t, np.zeros(len(y)))
    ax.plot(x, q * 1e4, color="grey", lw=1, label="random")
    ax.set_xlabel("share of users targeted (by score)")
    ax.set_ylabel(f"incremental {outcome}s per 10,000 users")
    ax.set_title(f"Criteo 2% sample: Qini curves, {outcome} (holdout)")
    ax.legend(fontsize=8, title="model (Qini coef.)", title_fontsize=8)
    fig.tight_layout()
    fig.savefig(data.FIG_DIR / f"criteo_qini_{outcome}.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    out = main()
    print({k: out[k] for k in ("n", "treated_share", "rates", "treatment_predictability")})
    print("max |SMD|", max(abs(v) for v in out["balance_smd"].values()))
    for m in OUTCOMES:
        r, c = out["itt"][m], out["cace"][m]
        print(f"{m}: ITT {r['diff']:.5f} CI {np.round(r['ci'], 5)} rel {r['relative_lift']:+.1%} "
              f"CI {np.round(r['relative_lift_ci'], 3)} p_holm {r['p_holm']:.2g} lin_VR {r['lin_variance_reduction']:.1%}; "
              f"CACE {c['cace']:.5f} CI {np.round(c['ci'], 5)} exposure {c['exposure_rate_treated']:.3f}; "
              f"AIPW ITT {r['aipw_adjusted']['diff']:.5f} CI {np.round(r['aipw_adjusted']['ci'], 5)} "
              f"Lin ITT {r['lin_adjusted']['diff']:.5f}; CACE(AIPW) {c['cace_aipw_point']:.5f}")
    for res in out["uplift"]:
        print(f"\n== {res['outcome']} holdout events={res['events_holdout']} selected={res['selected_by_oof_qini']}")
        for split in ("cross_fitted_train", "holdout"):
            for k, v in res[split].items():
                extra = f" minus response {np.round(v['qini_minus_response_ci'], 3)}" if "qini_minus_response_ci" in v else ""
                print(f"  [{split[:5]}] {k:15s} qini={v['qini']:+.3f} {np.round(v['qini_ci'], 3)} "
                      f"u@10={v['uplift_at_10']:+.4f} u@30={v['uplift_at_30']:+.4f}{extra}")
