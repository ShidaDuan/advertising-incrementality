"""Extension C (lightweight) - How stable are uplift model rankings across random splits?

For B = 20 random stratified 70/30 train / test splits (the split seed is also the model
seed), fit each model on the training part and compute its Qini on the test part.

Reported per dataset:
- Qini mean, SD and 2.5-97.5% range across splits;
- how often each model ranks first, and its mean rank;
- Kendall's W, the agreement of model rankings across splits (1 = identical rankings
  in every split, 0 = no agreement);
- top-30% stability: for every pair of splits, the customers present in both test sets
  are ranked by each split's scores, and the Jaccard overlap of the two top-30% sets is
  computed. Independent random selections give 0.3 / (2 - 0.3) = 0.18.

Datasets: Hillstrom (Womens and Mens email, conversion; S/T/X-learner, causal forest,
business rule) and the Criteo 2% sample (visit; S/T/X-learner, response model).

Run from the repository root:  python -m experiments.stability
"""

from functools import partial
from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import train_test_split

from upliftlab import criteo, data, learners, metrics

B = 20
RANDOM_JACCARD = 0.3 / (2 - 0.3)


def response_model(X, t, y, X_new, seed=0):
    return learners._clf(seed).fit(X, y).predict_proba(X_new)[:, 1]


def one_split(df, X, t, y, model_fns, rule, seed):
    idx = np.arange(len(y))
    tr, te = train_test_split(idx, test_size=0.3, stratify=2 * t + y, random_state=seed)
    scores = {name: f(X[tr], t[tr], y[tr], X[te], seed=seed) for name, f in model_fns.items()}
    if rule is not None:
        scores["simple_rule"] = rule[te]
    qini = {name: metrics.qini_coefficient(y[te], t[te], s) for name, s in scores.items()}
    return {"seed": seed, "test_ids": te, "qini": qini,
            "scores": {k: v for k, v in scores.items() if k != "simple_rule"}}


def kendalls_w(ranks: np.ndarray) -> float:
    """ranks: (m splits, n models), 1 = best. W = 12 S / (m^2 (n^3 - n))."""
    m, n = ranks.shape
    r = ranks.sum(axis=0)
    return float(12 * np.sum((r - r.mean()) ** 2) / (m**2 * (n**3 - n)))


def top_share_jaccard(results, model, share=0.3) -> float:
    vals = []
    for a, b in combinations(results, 2):
        common, ia, ib = np.intersect1d(a["test_ids"], b["test_ids"], return_indices=True)
        k = int(round(share * len(common)))
        top_a = set(common[np.argsort(-a["scores"][model][ia], kind="stable")[:k]])
        top_b = set(common[np.argsort(-b["scores"][model][ib], kind="stable")[:k]])
        vals.append(len(top_a & top_b) / len(top_a | top_b))
    return float(np.mean(vals))


def run(name, df, X, t, y, model_fns, rule=None) -> dict:
    results = Parallel(n_jobs=5)(delayed(one_split)(df, X, t, y, model_fns, rule, s) for s in range(B))
    q = pd.DataFrame([r["qini"] for r in results])
    ranks = q.rank(axis=1, ascending=False).to_numpy()
    summary = {}
    for j, model in enumerate(q.columns):
        summary[model] = {"qini_mean": q[model].mean(), "qini_sd": q[model].std(ddof=1),
                          "qini_range_95": np.quantile(q[model], [0.025, 0.975]).tolist(),
                          "share_ranked_first": float(np.mean(ranks[:, j] == 1)),
                          "mean_rank": float(ranks[:, j].mean()),
                          "share_qini_positive": float(np.mean(q[model] > 0))}
        if model in model_fns:
            summary[model]["top30_jaccard"] = top_share_jaccard(results, model)
    baseline = "simple_rule" if rule is not None else "response_model"
    for model in model_fns:
        if model != baseline:
            summary[model][f"share_beats_{baseline}"] = float(np.mean(q[model] > q[baseline]))
    out = {"dataset": name, "n": len(y), "events": int(y.sum()), "splits": B,
           "kendalls_w": kendalls_w(ranks), "models": summary, "qini_by_split": q.to_dict(orient="list")}
    print(name, "W =", round(out["kendalls_w"], 3), flush=True)
    print(pd.DataFrame(summary).T.round(3).to_string(), flush=True)
    return out


def main() -> dict:
    hill = data.load()
    out = []
    lfns = dict(learners.LEARNERS)
    for arm in ["womens", "mens"]:
        pair = data.arm_pair(hill, arm)
        out.append(run(f"hillstrom_{arm}_conversion", pair, data.features(pair),
                       pair["treatment"].to_numpy(), pair["conversion"].to_numpy(float),
                       lfns, rule=pair[arm].to_numpy(float)))
    cr = criteo.sample(0.02, 0)
    t = cr["treatment"].to_numpy()
    cfns = {"s_learner": learners.s_learner, "t_learner": learners.t_learner,
            "x_learner": partial(learners.x_learner, propensity=t.mean()), "response_model": response_model}
    out.append(run("criteo_2pct_visit", cr, cr[criteo.FEATURES].to_numpy(float), t,
                   cr["visit"].to_numpy(float), cfns))
    res = {"B": B, "random_top30_jaccard": RANDOM_JACCARD, "datasets": out}
    data.save_json(res, "stability.json")
    plot(out)
    return res


def plot(results) -> None:
    fig, axes = plt.subplots(1, len(results), figsize=(4.2 * len(results), 3.4))
    for ax, r in zip(axes, results):
        q = pd.DataFrame(r["qini_by_split"])
        ax.boxplot([q[c] for c in q.columns], vert=False, tick_labels=list(q.columns), showfliers=True)
        ax.axvline(0, color="grey", lw=0.8)
        ax.set_title(f"{r['dataset']}\nKendall's W = {r['kendalls_w']:.2f}", fontsize=9)
        ax.set_xlabel(f"test-set Qini over {r['splits']} random splits")
    fig.tight_layout()
    fig.savefig(data.FIG_DIR / "stability.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
