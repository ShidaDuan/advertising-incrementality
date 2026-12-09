"""Uplift evaluation on randomized data.

Individual treatment effects are never observed, so a ranking is judged by the groups it
creates: among the top-scored fraction phi of customers, compare treated and control
outcomes. Randomization makes that comparison an unbiased estimate of the group's effect.

Ties: a score with few distinct values (e.g. a 0/1 business rule) has no ordering within
tied customers. Curves are therefore evaluated only at tie-group boundaries and linearly
interpolated in between, so the result does not depend on an arbitrary row order.
"""

import numpy as np


def _cumulative(y, t, score):
    """Cumulative counts at each tie-group boundary, highest scores first (with origin)."""
    y, t, score = np.asarray(y, float), np.asarray(t, int), np.asarray(score, float)
    order = np.argsort(-score, kind="stable")
    y, t, s = y[order], t[order], score[order]
    last = np.r_[s[1:] != s[:-1], True]
    n = np.arange(1, len(y) + 1)[last]
    nt = np.cumsum(t)[last]
    yt = np.cumsum(y * t)[last]
    yc = np.cumsum(y * (1 - t))[last]
    z = np.zeros(1)
    return (np.r_[z, n], np.r_[z, nt], np.r_[z, n - nt], np.r_[z, yt], np.r_[z, yc])


def qini_curve(y, t, score):
    """Q(phi) = Y_t(phi) - Y_c(phi) * N_t(phi) / N_c(phi), divided by N.

    Y_t, Y_c are summed outcomes of treated / control customers in the top phi; the
    control sum is rescaled to the treated group size. Q is the incremental outcome
    generated in the top phi, per customer of the whole population.
    """
    n, nt, nc, yt, yc = _cumulative(y, t, score)
    with np.errstate(divide="ignore", invalid="ignore"):
        q = yt - np.where(nc > 0, yc * nt / nc, 0.0)  # no controls yet: control term is 0
    return n / n[-1], q / n[-1]


def uplift_curve(y, t, score):
    """U(phi) = phi * (mean_t(top phi) - mean_c(top phi)): incremental outcome per customer."""
    n, nt, nc, yt, yc = _cumulative(y, t, score)
    with np.errstate(divide="ignore", invalid="ignore"):
        u = np.where((nt > 0) & (nc > 0), (yt / nt - yc / nc) * n, 0.0)
    return n / n[-1], u / n[-1]


def _area(x, v):
    return float(np.sum((x[1:] - x[:-1]) * (v[1:] + v[:-1]) / 2))


def qini_coefficient(y, t, score) -> float:
    """Normalized Qini: (area_model - area_random) / (area_perfect - area_random).

    Random targeting is the straight line to Q(1). The perfect ranking (binary outcome)
    puts treated responders first and control responders last. 0 = no better than
    random, 1 = perfect. This matches the common definition (e.g. scikit-uplift).
    """
    y, t = np.asarray(y, float), np.asarray(t, int)
    x, q = qini_curve(y, t, score)
    random_area = q[-1] / 2
    perfect = y * t - y * (1 - t)
    xp, qp = qini_curve(y, t, perfect)
    return (_area(x, q) - random_area) / (_area(xp, qp) - random_area)


def auuc(y, t, score) -> float:
    """Area under the uplift curve minus random targeting's area (ATE / 2).

    Unnormalized, in outcome units per customer: the average extra incremental outcome
    over all targeting depths phi in (0, 1], relative to targeting at random.
    """
    x, u = uplift_curve(y, t, score)
    return _area(x, u) - u[-1] / 2


def uplift_at_k(y, t, score, k: float, seed: int = 0) -> float:
    """Treated minus control mean outcome among the top-k fraction (ties broken at random)."""
    y, t, score = np.asarray(y, float), np.asarray(t, int), np.asarray(score, float)
    tiebreak = np.random.default_rng(seed).random(len(y))
    top = np.lexsort((tiebreak, -score))[: int(np.ceil(k * len(y)))]
    yt, tt = y[top], t[top]
    return yt[tt == 1].mean() - yt[tt == 0].mean()


def evaluate(y, t, score, ks=(0.1, 0.2, 0.3)) -> dict:
    out = {"qini": qini_coefficient(y, t, score), "auuc": auuc(y, t, score)}
    out.update({f"uplift_at_{int(k * 100)}": uplift_at_k(y, t, score, k) for k in ks})
    return out


def bootstrap(y, t, scores: dict, metric=qini_coefficient, n_boot: int = 500,
              seed: int = 0) -> dict:
    """Bootstrap the evaluation sample; return each score's metric draws.

    All scores share the same resamples, so differences between models are paired.
    Resampling is stratified by arm to keep the treated share fixed.
    """
    y, t = np.asarray(y, float), np.asarray(t, int)
    rng = np.random.default_rng(seed)
    idx_t, idx_c = np.flatnonzero(t == 1), np.flatnonzero(t == 0)
    draws = {name: np.empty(n_boot) for name in scores}
    for b in range(n_boot):
        idx = np.r_[rng.choice(idx_t, len(idx_t)), rng.choice(idx_c, len(idx_c))]
        for name, s in scores.items():
            draws[name][b] = metric(y[idx], t[idx], np.asarray(s)[idx])
    return draws


def _sort(score):
    score = np.asarray(score, float)
    order = np.argsort(-score, kind="stable")
    s = score[order]
    return order, np.r_[s[1:] != s[:-1], True]


def _weighted_qini_area(y, t, w, order, last):
    """Qini area and endpoint with frequency weights w (same tie handling as above)."""
    y, t, w = y[order], t[order], w[order]
    z = np.zeros(1)
    n = np.r_[z, np.cumsum(w)[last]]
    nt = np.r_[z, np.cumsum(w * t)[last]]
    yt = np.r_[z, np.cumsum(w * y * t)[last]]
    yc = np.r_[z, np.cumsum(w * y * (1 - t))[last]]
    nc = n - nt
    with np.errstate(divide="ignore", invalid="ignore"):
        q = (yt - np.where(nc > 0, yc * nt / nc, 0.0)) / n[-1]
    return _area(n / n[-1], q), q[-1]


def bootstrap_poisson(y, t, scores: dict, n_boot: int = 100, seed: int = 0) -> dict:
    """Poisson bootstrap of the Qini coefficient for large samples.

    Each row gets a Poisson(1) frequency weight per replicate, which approximates
    multinomial resampling when n is large. Rows are sorted once per score rather than
    once per replicate, so a replicate costs a few cumulative sums. Draws are paired
    across scores (same weights), as in `bootstrap`.
    """
    y, t = np.asarray(y, float), np.asarray(t, float)
    rng = np.random.default_rng(seed)
    sorted_ = {name: _sort(s) for name, s in scores.items()}
    perfect = _sort(y * t - y * (1 - t))
    draws = {name: np.empty(n_boot) for name in scores}
    for b in range(n_boot):
        w = rng.poisson(1.0, len(y)).astype(float)
        area_p, end_p = _weighted_qini_area(y, t, w, *perfect)
        for name, (order, last) in sorted_.items():
            area, end = _weighted_qini_area(y, t, w, order, last)
            draws[name][b] = (area - end / 2) / (area_p - end_p / 2)
    return draws


def ci(draws) -> list[float]:
    return np.quantile(draws, [0.025, 0.975]).tolist()
