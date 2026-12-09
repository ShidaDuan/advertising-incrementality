"""Part 1.2 - Uplift models: which customers does each email persuade?

Protocol
- 70% training / 30% untouched holdout (stratified split, fixed seed; see data.py).
- Model comparison uses 5-fold cross-fitted (out-of-fold) scores on the training set only.
- The holdout is scored once, by models refit on the full training set. Its numbers are
  the final, unbiased evaluation (no model choice was made with it).

Run from the repository root:  python -m experiments.uplift
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from upliftlab import data, learners, metrics

ARMS = ["womens", "mens"]
OUTCOMES = ["conversion", "visit"]
N_BOOT = 500
MODELS = list(learners.LEARNERS) + ["simple_rule"]


def rule_score(df: pd.DataFrame, arm: str) -> np.ndarray:
    """Business rule: email customers who bought from that merchandise category last year."""
    return df[arm].to_numpy(float)


def summarize(y, t, scores: dict, seed: int) -> dict:
    draws = metrics.bootstrap(y, t, scores, n_boot=N_BOOT, seed=seed)
    out = {}
    for name, s in scores.items():
        out[name] = metrics.evaluate(y, t, s)
        out[name]["qini_ci"] = metrics.ci(draws[name])
    for name in scores:
        if name != "simple_rule":
            d = draws[name] - draws["simple_rule"]
            out[name]["qini_minus_rule"] = out[name]["qini"] - out["simple_rule"]["qini"]
            out[name]["qini_minus_rule_ci"] = metrics.ci(d)
    return out


def main() -> dict:
    df = data.load()
    train, holdout = data.holdout_split(df)
    results, holdout_scores = [], []

    for arm in ARMS:
        tr, ho = data.arm_pair(train, arm), data.arm_pair(holdout, arm)
        X_tr, X_ho = data.features(tr), data.features(ho)
        t_tr, t_ho = tr["treatment"].to_numpy(), ho["treatment"].to_numpy()
        scores_ho = pd.DataFrame({"id": ho["id"], "arm": arm})

        for outcome in OUTCOMES:
            y_tr, y_ho = tr[outcome].to_numpy(float), ho[outcome].to_numpy(float)
            oof = {m: learners.cross_fit(f, X_tr, t_tr, y_tr) for m, f in learners.LEARNERS.items()}
            oof["simple_rule"] = rule_score(tr, arm)
            fitted = {m: f(X_tr, t_tr, y_tr, X_ho) for m, f in learners.LEARNERS.items()}
            fitted["simple_rule"] = rule_score(ho, arm)

            selected = max(learners.LEARNERS, key=lambda m: metrics.qini_coefficient(y_tr, t_tr, oof[m]))
            res = {
                "arm": arm, "outcome": outcome,
                "n_train": len(tr), "n_holdout": len(ho),
                "events_train": int(y_tr.sum()), "events_holdout": int(y_ho.sum()),
                "ate_train": y_tr[t_tr == 1].mean() - y_tr[t_tr == 0].mean(),
                "ate_holdout": y_ho[t_ho == 1].mean() - y_ho[t_ho == 0].mean(),
                "selected_by_oof_qini": selected,
                "cross_fitted_train": summarize(y_tr, t_tr, oof, seed=1),
                "holdout": summarize(y_ho, t_ho, fitted, seed=2),
            }
            results.append(res)
            for m, s in fitted.items():
                scores_ho[f"{outcome}__{m}"] = s
            if outcome == "conversion":
                plot_qini(y_ho, t_ho, fitted, arm)
            print_result(res)
        holdout_scores.append(scores_ho)

    pd.concat(holdout_scores).to_csv(data.RESULTS_DIR / "uplift_holdout_scores.csv", index=False)
    out = {"models": MODELS, "n_folds": 5, "n_boot": N_BOOT,
           "lightgbm": learners.LGBM, "results": results}
    data.save_json(out, "uplift.json")
    return out


def plot_qini(y, t, scores, arm) -> None:
    data.FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5.5, 4))
    for name, s in scores.items():
        x, q = metrics.qini_curve(y, t, s)
        ax.plot(x, q * 1e4, label=f"{name} ({metrics.qini_coefficient(y, t, s):.3f})",
                ls="--" if name == "simple_rule" else "-")
    x, q = metrics.qini_curve(y, t, np.zeros(len(y)))
    ax.plot(x, q * 1e4, color="grey", lw=1, label="random")
    ax.set_xlabel("share of customers targeted (by score)")
    ax.set_ylabel("incremental conversions per 10,000")
    ax.set_title(f"Qini curves, {arm} email (untouched holdout)")
    ax.legend(fontsize=8, title="model (Qini coef.)", title_fontsize=8)
    fig.tight_layout()
    fig.savefig(data.FIG_DIR / f"qini_{arm}.png", dpi=150)
    plt.close(fig)


def print_result(res) -> None:
    print(f"\n== {res['arm']} / {res['outcome']}: train n={res['n_train']} "
          f"events={res['events_train']}; holdout n={res['n_holdout']} events={res['events_holdout']}; "
          f"selected={res['selected_by_oof_qini']}")
    for split in ("cross_fitted_train", "holdout"):
        print(f"  [{split}]")
        for m, r in res[split].items():
            diff = (f" vs rule {r['qini_minus_rule']:+.3f} [{r['qini_minus_rule_ci'][0]:+.3f},"
                    f"{r['qini_minus_rule_ci'][1]:+.3f}]" if "qini_minus_rule" in r else "")
            print(f"   {m:14s} qini={r['qini']:+.3f} [{r['qini_ci'][0]:+.3f},{r['qini_ci'][1]:+.3f}] "
                  f"auuc={r['auuc']:+.5f} u@30={r['uplift_at_30']:+.4f}{diff}")


if __name__ == "__main__":
    main()
