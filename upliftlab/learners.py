"""Meta-learners for the conditional average treatment effect tau(x) = E[Y(1) - Y(0) | X=x].

Every learner has the signature  learner(X, t, y, X_new, seed) -> tau_hat(X_new).
Base models are LightGBM with fixed, heavily regularized settings chosen before looking at
any results: with ~1% conversion, flexible trees mostly fit noise.
"""

import numpy as np
from econml.grf import CausalForest
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.model_selection import StratifiedKFold

LGBM = dict(n_estimators=200, learning_rate=0.03, num_leaves=15, min_child_samples=200,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0,
            verbose=-1, n_jobs=4)


def _clf(seed):
    return LGBMClassifier(**LGBM, random_state=seed)


def _reg(seed):
    return LGBMRegressor(**LGBM, random_state=seed)


def _p1(model, X):
    return model.predict_proba(X)[:, 1]


def s_learner(X, t, y, X_new, seed=0):
    """One model mu(x, t); tau(x) = mu(x, 1) - mu(x, 0). Treatment is just another feature,
    so regularization can shrink its effect toward zero (bias toward no heterogeneity)."""
    model = _clf(seed).fit(np.column_stack([X, t]), y)
    ones, zeros = np.ones(len(X_new)), np.zeros(len(X_new))
    return _p1(model, np.column_stack([X_new, ones])) - _p1(model, np.column_stack([X_new, zeros]))


def t_learner(X, t, y, X_new, seed=0):
    """Separate models per arm; tau(x) = mu1(x) - mu0(x). Unbiased in principle, but the
    difference of two noisy fits has high variance when the true effect is small."""
    m1 = _clf(seed).fit(X[t == 1], y[t == 1])
    m0 = _clf(seed).fit(X[t == 0], y[t == 0])
    return _p1(m1, X_new) - _p1(m0, X_new)


def x_learner(X, t, y, X_new, seed=0, propensity=0.5):
    """Kunzel et al. (2019). Stage 1: arm-wise outcome models mu0, mu1. Stage 2: regress
    imputed individual effects, D1 = Y - mu0(X) for treated and D0 = mu1(X) - Y for
    controls, on X. Combine tau = e * tau0 + (1 - e) * tau1 with e the propensity
    (known: 1/2 within an email-vs-control pair)."""
    m1 = _clf(seed).fit(X[t == 1], y[t == 1])
    m0 = _clf(seed).fit(X[t == 0], y[t == 0])
    d1 = y[t == 1] - _p1(m0, X[t == 1])
    d0 = _p1(m1, X[t == 0]) - y[t == 0]
    tau1 = _reg(seed).fit(X[t == 1], d1)
    tau0 = _reg(seed).fit(X[t == 0], d0)
    return propensity * tau0.predict(X_new) + (1 - propensity) * tau1.predict(X_new)


def causal_forest(X, t, y, X_new, seed=0):
    """Generalized random forest (Athey, Tibshirani & Wager 2019) via EconML. Splits maximize
    effect heterogeneity; honesty (separate halves for splitting and estimation) reduces
    overfitting of the leaf effect estimates."""
    cf = CausalForest(n_estimators=500, min_samples_leaf=100, max_samples=0.45, honest=True,
                      inference=False, random_state=seed, n_jobs=-1)
    cf.fit(X, t, y)
    return cf.predict(X_new).ravel()


LEARNERS = {"s_learner": s_learner, "t_learner": t_learner, "x_learner": x_learner,
            "causal_forest": causal_forest}


def cross_fit(learner, X, t, y, n_folds=5, seed=0):
    """Out-of-fold predictions: each customer is scored by a model that never saw them.
    Folds are stratified on (treatment, outcome) so each holds a share of the rare buyers."""
    oof = np.empty(len(y))
    folds = StratifiedKFold(n_folds, shuffle=True, random_state=seed)
    for train_idx, test_idx in folds.split(X, 2 * t + (y > 0)):
        oof[test_idx] = learner(X[train_idx], t[train_idx], y[train_idx], X[test_idx], seed)
    return oof
