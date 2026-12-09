"""Part 1.4 - Can observational estimators recover the randomized answer?

Effect of the Mens email on visits (conversion is too rare: sampling noise would swamp
any bias). 100 confounded samples, gamma = 1.2 (the reference repository's setting).

Run from the repository root:  python -m experiments.observational
"""

import matplotlib.pyplot as plt
import numpy as np
from joblib import Parallel, delayed

from upliftlab import data, stats
from upliftlab import observational as obs

ARM, OUTCOME, GAMMA, N_REPS = "mens", "visit", 1.2, 100


def design(pair):
    """Adjustment covariates: reference-coded features plus log past spend."""
    X = data.features(pair)[:, data.LINEAR_COLS]
    return np.column_stack([X, np.log1p(pair["history"].to_numpy(float))])


def one_rep(X, t, y, score, gamma, seed):
    keep, _ = obs.confounded_sample(t, score, gamma, seed)
    Xk, tk, yk = X[keep], t[keep], y[keep]
    return {name: f(Xk, tk, yk) for name, f in obs.ESTIMATORS.items()}


def main() -> dict:
    pair = data.arm_pair(data.load(), ARM)
    X, t, y = design(pair), pair["treatment"].to_numpy(), pair[OUTCOME].to_numpy(float)
    score = obs.selection_score(pair["history"], pair["recency"])

    rct = stats.diff_in_means(y[t == 1], y[t == 0])
    # Overlap-weighted RCT estimand, E[w tau] / E[w] with w = p(1 - p): what DML-PLR targets.
    p = 1 / (1 + np.exp(-GAMMA * score))
    w = p * (1 - p)
    rct_overlap = (np.sum(w * t * y) / np.sum(w * t)
                   - np.sum(w * (1 - t) * y) / np.sum(w * (1 - t)))

    reps = Parallel(n_jobs=-1)(delayed(one_rep)(X, t, y, score, GAMMA, s) for s in range(N_REPS))
    summary = {name: obs.summarize([r[name][0] for r in reps], [r[name][1] for r in reps],
                                   rct["diff"])
               for name in obs.ESTIMATORS}

    # Diagnostics on one confounded sample
    keep, p_true = obs.confounded_sample(t, score, GAMMA, seed=0)
    Xk, tk = X[keep], t[keep]
    e = obs.propensity(Xk, tk)
    w_ipw = np.where(tk == 1, 1 / e, 1 / (1 - e))
    names = [data.FEATURES[i] for i in data.LINEAR_COLS] + ["log_history"]
    balance = {}
    for j, n in enumerate(names):
        x = Xk[:, j]
        before = stats.smd(x[tk == 1], x[tk == 0])
        m1 = np.average(x[tk == 1], weights=w_ipw[tk == 1])
        m0 = np.average(x[tk == 0], weights=w_ipw[tk == 0])
        after = (m1 - m0) / np.sqrt((x[tk == 1].var() + x[tk == 0].var()) / 2)
        balance[n] = {"smd_before": before, "smd_after_ipw": after}
    diagnostics = {
        "n_kept": int(keep.sum()), "share_treated": tk.mean(),
        "true_propensity_range": [p_true[keep].min(), p_true[keep].max()],
        "corr_estimated_true_propensity": np.corrcoef(e, p_true[keep])[0, 1],
        "share_clipped": np.mean((e <= obs.CLIP) | (e >= 1 - obs.CLIP)),
        "ess_treated": obs.kish_ess(w_ipw[tk == 1]), "n_treated": int(tk.sum()),
        "ess_control": obs.kish_ess(w_ipw[tk == 0]), "n_control": int((1 - tk).sum()),
        "max_abs_smd_before": max(abs(b["smd_before"]) for b in balance.values()),
        "max_abs_smd_after_ipw": max(abs(b["smd_after_ipw"]) for b in balance.values()),
        "balance": balance,
    }

    out = {"arm": ARM, "outcome": OUTCOME, "gamma": GAMMA, "n_reps": N_REPS,
           "rct_benchmark": {"ate": rct["diff"], "se": rct["se"], "ci": rct["ci"], "n": len(y)},
           "rct_overlap_weighted_ate": rct_overlap,
           "summary": summary, "diagnostics": diagnostics,
           "estimates": {name: [r[name][0] for r in reps] for name in obs.ESTIMATORS}}
    plot(out)
    data.save_json(out, "observational.json")
    return out


def plot(out) -> None:
    data.FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.5, 3.5))
    names = list(out["estimates"])
    ax.boxplot([np.array(out["estimates"][n]) * 100 for n in names], vert=False,
               tick_labels=names, showfliers=False)
    b = out["rct_benchmark"]
    ax.axvline(b["ate"] * 100, color="#c53030", label="RCT estimate")
    ax.axvspan(b["ci"][0] * 100, b["ci"][1] * 100, color="#c53030", alpha=0.12, label="RCT 95% CI")
    ax.set_xlabel("estimated effect of Mens email on visit rate (pp)")
    ax.set_title(f"{out['n_reps']} confounded samples, gamma = {out['gamma']}")
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(data.FIG_DIR / "observational_benchmark.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    res = main()
    b = res["rct_benchmark"]
    print(f"RCT benchmark ATE = {b['ate']:.5f} (SE {b['se']:.5f}); "
          f"overlap-weighted RCT = {res['rct_overlap_weighted_ate']:.5f}")
    for n, s in res["summary"].items():
        print(f"{n:11s} mean={s['mean']:.5f} bias={s['bias']:+.5f}±{s['mc_se_of_bias']:.5f} ({s['relative_bias']:+.1%}) "
              f"sd={s['sd']:.5f} rmse={s['rmse']:.5f} cover={s['coverage']:.2f} se={s['mean_se']:.5f}")
    d = res["diagnostics"]
    print({k: v for k, v in d.items() if k != "balance"})
