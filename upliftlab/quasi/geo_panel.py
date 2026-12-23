"""Semi-synthetic geographic panel built on real Hillstrom customers.

What is real and what is simulated
  real       Hillstrom customer covariates (spend history, recency, product line, channel).
  calibrated A logistic model of two-week conversion fitted to the Hillstrom *control* arm
             (its outcomes are used only to set baseline rates, never as a covariate), and
             the average order value of control-arm converters.
  simulated  everything geographic and temporal: markets, their customer mixes and sizes,
             weeks, trends, seasonality, shocks, the campaign, and all outcomes.

Data-generating process (market g = 1..G, week t = 1..T)
  1. Composition. Market g draws `customers_per_geo` Hillstrom customers with probability
     proportional to exp(a_g * s_i), a_g ~ N(0, composition_sd), where s_i is the
     standardized engagement index (log spend history minus recency). Markets therefore
     differ in customer mix and hence in baseline conversion.
  2. Customer-level rates. With l0_i the calibrated conversion logit,
        mu0_i = 0.5 * sigmoid(l0_i)                            weekly rate, no campaign
        mu1_i = 0.5 * sigmoid(l0_i + effect_logit)             weekly rate, with campaign
     (0.5 converts the two-week Hillstrom window to one week).
     b_g = mean of mu0_i and tau_g = mean of (mu1_i - mu0_i) over the market's customers.
  3. Expected potential outcomes (conversion rates), additive on the rate scale:
        Y_gt(0) = b_g + alpha_g + lambda_t + e_gt
        Y_gt(1) = Y_gt(0) + tau_g
     alpha_g = b_g (exp(a_g) - 1), a_g ~ N(0, geo_effect_sd^2)
                                                     market-specific level effect
                                                     (multiplicative, so levels stay > 0)
     lambda_t = m * (trend * (t-1)/(T-1) + season_amplitude * sin(2 pi t / 52)) + m * w_t,
                w_t ~ N(0, week_shock_sd^2)         common to all markets
     e_gt     = AR(1) with coefficient noise_ar and stationary SD noise_sd * m
     where m = mean_g b_g sets the scale. Additivity on the rate scale is a deliberate
     choice: it makes parallel trends hold exactly for rates (see docs).
  4. Assignment. An eligibility score E_g = sigmoid(z(b_g) + N(0, 1)) is fixed before the
     campaign. `n_treated` markets are drawn without replacement with probability
     proportional to exp(selection_strength * logit(E_g)) (Gumbel top-k). Treated markets
     therefore have systematically different *levels*, not different trends.
     Treatment D_gt = treated_g * 1(t >= treatment_start).
  5. Realized outcomes. Population N_g ~ lognormal; the realized count is
     Binomial(N_g, Y_gt(D_gt)), i.e. market-level binomial sampling around the expected
     rate. Revenue = count * average order value.

Phase 2 scenario settings (all neutral by default; each changes one assumption)
  trend_by_baseline      kappa: Y(0) gets + m kappa z(b_g) (t-1)/(T-1). High-baseline markets,
                         which are more likely to be treated, trend up faster -> parallel
                         trends fails through selection.
  time_scale = "logit"   the common time components and market shocks act on the log-odds:
                         Y(0) = sigmoid(logit(b_g + alpha_g) + (lambda_t + e_gt) / (m (1 - m))).
                         Parallel trends then holds for log-odds, not for rates.
  effect_by_eligibility  c: market effect uses logit effect effect_logit + c z(logit E_g), so
                         markets chosen for the campaign respond more (ATT != ATE).
  effect_decay           r: effect k weeks after launch is tau_g r^k (r = 1: persistent).
  shock_size, shock_target
                         one market's Y(0) (and Y(1)) shifts by shock_size x its own level
                         (b_g + alpha_g) from launch on: "random" = a random market, random
                         sign (mean zero);
                         "treated" = a random treated market, positive (correlated with
                         treatment, e.g. a local event timed with the launch).
  spillover_share        s: after launch, control markets receive s times their own effect
                         (interference; Y(0) is defined as "no campaign anywhere").
Scenario randomness uses a separate generator, so every scenario shares the baseline draws.

The expected potential outcomes are conditional on the drawn markets and shocks; only the
binomial draw is "sampling noise". The sample ATT over treated market-weeks is therefore
known exactly.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

from upliftlab import simulation as sim

CONFIG_PATH = Path(__file__).resolve().parents[2] / "experiments" / "configs" / "geo_panel.json"

DEFAULTS = {
    "n_geos": 30, "n_weeks": 52, "treatment_start": 33, "n_treated": 10,
    "selection_strength": 1.0, "customers_per_geo": 2000, "composition_sd": 0.5,
    "population_median": 50_000, "population_log_sd": 0.6,
    "geo_effect_sd": 0.15, "trend": 0.10, "season_amplitude": 0.10, "week_shock_sd": 0.03,
    "noise_sd": 0.05, "noise_ar": 0.5, "effect_logit": 0.10, "seed": 2026,
    # Phase 2 scenario settings; these defaults reproduce the Phase 1 baseline exactly.
    "trend_by_baseline": 0.0, "time_scale": "rate", "effect_by_eligibility": 0.0,
    "effect_decay": 1.0, "shock_size": 0.0, "shock_target": "random", "spillover_share": 0.0,
}

# Columns an estimator may use, and ground truth kept in a separate frame.
PANEL_COLUMNS = ["geo_id", "week", "population", "treated", "post", "treatment",
                 "treatment_start", "conversion_count", "conversion_rate", "revenue",
                 "baseline_propensity", "eligibility_score"]
TRUTH_COLUMNS = ["geo_id", "week", "seasonality", "trend", "week_shock", "geo_effect",
                 "noise", "true_y0", "true_y1", "true_treatment_effect", "true_spillover"]


def load_config(path: Path | str | None = CONFIG_PATH, **overrides) -> dict:
    """Defaults, then the JSON file, then keyword overrides; unknown keys are an error."""
    cfg = dict(DEFAULTS)
    if path is not None:
        cfg.update(json.loads(Path(path).read_text()))
    cfg.update(overrides)
    unknown = set(cfg) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"unknown config keys: {sorted(unknown)}")
    if not 1 < cfg["treatment_start"] <= cfg["n_weeks"]:
        raise ValueError("treatment_start must leave at least one pre and one post week")
    if not 0 < cfg["n_treated"] < cfg["n_geos"]:
        raise ValueError("need at least one treated and one control market")
    if cfg["time_scale"] not in ("rate", "logit"):
        raise ValueError("time_scale must be 'rate' or 'logit'")
    if cfg["shock_target"] not in ("random", "treated"):
        raise ValueError("shock_target must be 'random' or 'treated'")
    if not 0 < cfg["effect_decay"] <= 1:
        raise ValueError("effect_decay must be in (0, 1]")
    if not 0 <= cfg["spillover_share"] <= 1:
        raise ValueError("spillover_share must be in [0, 1]")
    return cfg


def calibrate(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Customer table (conversion logit l0, engagement index s) and calibration facts.

    The logit model is fit on the control arm only, so the campaign in the Hillstrom RCT
    does not leak into baseline rates. Its covariates are pre-treatment.
    """
    pop = sim.population(df)
    names = ["const", "zh", "zr", "mens", "womens", "phone", "multi"]
    X = np.column_stack([np.ones(len(df))] + [pop[k] for k in names[1:]])
    ctrl = (df["arm"] == "control").to_numpy()
    fit = sm.Logit(df["conversion"].to_numpy(float)[ctrl], X[ctrl]).fit(disp=0)
    s = pop["zh"] - pop["zr"]
    customers = pd.DataFrame({"l0": X @ fit.params, "s": (s - s.mean()) / s.std()})
    converters = ctrl & (df["conversion"] == 1).to_numpy()
    facts = {"logit_coefficients": dict(zip(names, fit.params)),
             "control_conversion_rate": df.loc[ctrl, "conversion"].mean(),
             "control_converters": int(converters.sum()),
             "average_order_value": df.loc[converters, "spend"].mean()}
    return customers, facts


def _sigmoid(z):
    return 1 / (1 + np.exp(-z))


def simulate(customers: pd.DataFrame, aov: float, cfg: dict | None = None,
             seed: int | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Draw one panel. Returns (panel for estimators, ground truth)."""
    cfg = load_config(None) if cfg is None else cfg
    seed = cfg["seed"] if seed is None else seed
    rng = np.random.default_rng(seed)
    rng_scenario = np.random.default_rng([seed, 1])   # scenario draws; baseline stream untouched
    G, T, start = cfg["n_geos"], cfg["n_weeks"], cfg["treatment_start"]
    l0, s = customers["l0"].to_numpy(), customers["s"].to_numpy()

    # 1-2. Market composition -> baseline rate b_g and campaign effect tau_g.
    tilt = rng.normal(0, cfg["composition_sd"], G)
    base, tau, l0_geo = np.empty(G), np.empty(G), []
    for g in range(G):
        w = np.exp(tilt[g] * s)
        idx = rng.choice(len(l0), size=cfg["customers_per_geo"], p=w / w.sum())
        l0_geo.append(l0[idx])
        mu0 = 0.5 * _sigmoid(l0[idx])
        mu1 = 0.5 * _sigmoid(l0[idx] + cfg["effect_logit"])
        base[g], tau[g] = mu0.mean(), (mu1 - mu0).mean()
    m = base.mean()

    # 3. Expected potential outcomes.
    weeks = np.arange(1, T + 1)
    geo_effect = base * (np.exp(rng.normal(0, cfg["geo_effect_sd"], G)) - 1)
    trend = m * cfg["trend"] * (weeks - 1) / (T - 1)
    season = m * cfg["season_amplitude"] * np.sin(2 * np.pi * weeks / 52)
    shock = m * rng.normal(0, cfg["week_shock_sd"], T)
    ar, sd = cfg["noise_ar"], cfg["noise_sd"] * m
    noise = np.empty((G, T))
    noise[:, 0] = rng.normal(0, sd, G)
    for t in range(1, T):
        noise[:, t] = ar * noise[:, t - 1] + rng.normal(0, sd * np.sqrt(1 - ar ** 2), G)
    frac = (weeks - 1) / (T - 1)
    z = (base - base.mean()) / base.std()
    if cfg["time_scale"] == "rate":
        y0 = (base + geo_effect)[:, None] + (trend + season + shock)[None, :] + noise
    else:
        level = np.log((base + geo_effect) / (1 - base - geo_effect))
        y0 = _sigmoid(level[:, None] + ((trend + season + shock)[None, :] + noise) / (m * (1 - m)))
    if cfg["trend_by_baseline"]:
        y0 = y0 + m * cfg["trend_by_baseline"] * z[:, None] * frac[None, :]

    # 4. Pre-treatment eligibility score and assignment.
    elig_logit = z + rng.normal(0, 1, G)
    keys = cfg["selection_strength"] * elig_logit + rng.gumbel(size=G)
    treated = np.zeros(G, int)
    treated[np.argsort(-keys)[:cfg["n_treated"]]] = 1
    post = (weeks >= start).astype(int)
    D = treated[:, None] * post[None, :]

    # Scenario changes that need the assignment.
    if cfg["effect_by_eligibility"]:
        ze = (elig_logit - elig_logit.mean()) / elig_logit.std()
        for g in range(G):
            mu0 = 0.5 * _sigmoid(l0_geo[g])
            eff = cfg["effect_logit"] + cfg["effect_by_eligibility"] * ze[g]
            tau[g] = (0.5 * _sigmoid(l0_geo[g] + eff) - mu0).mean()
    if cfg["shock_size"]:
        if cfg["shock_target"] == "random":
            g, sign = rng_scenario.integers(G), rng_scenario.choice([-1.0, 1.0])
        else:
            g, sign = rng_scenario.choice(np.flatnonzero(treated)), 1.0
        # Shock in proportion to the market's own level, so it is equally large for big
        # and small markets and cannot push a low-rate market below zero.
        y0[g] = y0[g] + sign * cfg["shock_size"] * (base[g] + geo_effect[g]) * post
    profile = cfg["effect_decay"] ** np.maximum(weeks - start, 0)   # 1 before launch
    effect = tau[:, None] * profile[None, :]
    y1 = y0 + effect
    spill = cfg["spillover_share"] * effect * ((1 - treated)[:, None] * post[None, :])
    if y0.min() <= 0 or y1.max() >= 1:
        raise ValueError("expected rates left (0, 1); reduce the noise or effect settings")

    # 5. Realized outcomes.
    population = np.round(np.exp(rng.normal(np.log(cfg["population_median"]),
                                            cfg["population_log_sd"], G))).astype(int)
    rate = np.where(D == 1, y1, y0) + spill
    counts = rng.binomial(population[:, None], rate)

    gg, tt = np.repeat(np.arange(G), T), np.tile(weeks, G)
    panel = pd.DataFrame({
        "geo_id": gg, "week": tt, "population": population[gg], "treated": treated[gg],
        "post": post[tt - 1], "treatment": D.ravel(), "treatment_start": start,
        "conversion_count": counts.ravel(),
        "conversion_rate": counts.ravel() / population[gg],
        "revenue": counts.ravel() * aov,
        "baseline_propensity": base[gg], "eligibility_score": _sigmoid(elig_logit)[gg]})
    truth = pd.DataFrame({
        "geo_id": gg, "week": tt, "seasonality": season[tt - 1], "trend": trend[tt - 1],
        "week_shock": shock[tt - 1], "geo_effect": geo_effect[gg], "noise": noise.ravel(),
        "true_y0": y0.ravel(), "true_y1": y1.ravel(), "true_treatment_effect": effect.ravel(),
        "true_spillover": spill.ravel()})
    return panel[PANEL_COLUMNS], truth[TRUTH_COLUMNS]


def att(panel: pd.DataFrame, truth: pd.DataFrame) -> dict:
    """True ATT over treated market-weeks after launch, two weightings.

    equal:      each treated market counts once (what unweighted DiD targets).
    population: markets weighted by eligible population (what population-weighted DiD
                targets; equals total incremental conversions / total exposed people).
    """
    cell = panel["treatment"].to_numpy() == 1
    eff = truth["true_treatment_effect"].to_numpy()[cell]
    pop = panel["population"].to_numpy()[cell]
    post = panel["post"].to_numpy() == 1
    control_post = post & (panel["treated"].to_numpy() == 0)
    spill = truth["true_spillover"].to_numpy()[control_post].mean()
    y0, y1 = truth["true_y0"].to_numpy()[cell], truth["true_y1"].to_numpy()[cell]
    return {"equal": eff.mean(), "population": np.sum(pop * eff) / pop.sum(),
            "incremental_conversions": np.sum(pop * eff),
            # Effect if every market had the campaign (equal weights, post weeks).
            "ate_all_markets": truth["true_treatment_effect"].to_numpy()[post].mean(),
            # Mean spillover received by control markets after launch.
            "spillover_on_controls": spill,
            # What DiD with contaminated controls converges to: direct ATT minus spillover.
            "did_contrast_with_spillover": eff.mean() - spill,
            # ATT on the log-odds scale (target of DiD on logit-transformed rates).
            "att_log_odds": np.mean(np.log(y1 / (1 - y1)) - np.log(y0 / (1 - y0)))}
