"""Off-policy evaluation of targeting rules using the randomized experiment.

A targeting policy pi(x) in [0, 1] is the probability of emailing a customer with features
x. Its incremental outcome versus emailing no one is

    V(pi) = E[ pi(X) * tau(X) ],

and with a known assignment probability e (here e = 1/2 within an email-vs-control pair)
tau(X) has the unbiased inverse-propensity pseudo-outcome

    psi = T * Y / e - (1 - T) * Y / (1 - e),      E[psi | X] = tau(X).

So V(pi) is estimated without any outcome model by the sample mean of pi(X) * psi. The
only requirement is that pi was fixed before looking at the evaluation data.
"""

import numpy as np


def pseudo_outcome(y, t, e=0.5):
    y, t = np.asarray(y, float), np.asarray(t, float)
    return t * y / e - (1 - t) * y / (1 - e)


def value(pi, y, t, e=0.5) -> float:
    """Incremental outcome per customer of policy pi relative to treating no one."""
    return float(np.mean(np.asarray(pi, float) * pseudo_outcome(y, t, e)))


def top_share(score, share: float) -> np.ndarray:
    """Deterministic policy: treat the top `share` of customers by score."""
    score = np.asarray(score, float)
    k = int(round(share * len(score)))
    pi = np.zeros(len(score))
    pi[np.argsort(-score, kind="stable")[:k]] = 1.0
    return pi


def evaluate(pi, conv, spend, t, margin: float, cost: float, e=0.5) -> dict:
    """Per-customer emails, incremental conversions / revenue, and profit of a policy.

    profit = margin * incremental revenue - cost per email * emails sent.
    """
    pi = np.asarray(pi, float)
    inc_conv, inc_rev = value(pi, conv, t, e), value(pi, spend, t, e)
    return {"emails": pi.mean(), "conversions": inc_conv, "revenue": inc_rev,
            "profit": margin * inc_rev - cost * pi.mean()}


def bootstrap(policies: dict, conv, spend, t, margin, cost, n_boot=1000, seed=0) -> dict:
    """Stratified bootstrap of the evaluation sample (policies held fixed); paired draws."""
    t = np.asarray(t, int)
    conv, spend = np.asarray(conv, float), np.asarray(spend, float)
    rng = np.random.default_rng(seed)
    idx_t, idx_c = np.flatnonzero(t == 1), np.flatnonzero(t == 0)
    keys = ["conversions", "revenue", "profit"]
    draws = {p: {k: np.empty(n_boot) for k in keys} for p in policies}
    for b in range(n_boot):
        idx = np.r_[rng.choice(idx_t, len(idx_t)), rng.choice(idx_c, len(idx_c))]
        for name, pi in policies.items():
            res = evaluate(np.asarray(pi, float)[idx], conv[idx], spend[idx], t[idx], margin, cost)
            for k in keys:
                draws[name][k][b] = res[k]
    return draws
