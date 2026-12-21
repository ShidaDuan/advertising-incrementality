# Quasi-experimental methods for advertising incrementality

**Status:** Phase 1 (semi-synthetic geographic panel and baseline difference-in-differences).
Event studies and robustness scenarios, RDD, synthetic control, the Monte Carlo comparison
and the interview guide follow in later phases.

**All geographic and weekly data in this chapter are simulated.** Hillstrom is a
customer-level randomized e-mail experiment with no geography and no time dimension. Its
real customers and its control-arm conversion rate are used only to make the simulated
markets realistic. Nothing here is an observed TV or geographic advertising result.

Code: `upliftlab/quasi/geo_panel.py`, `upliftlab/quasi/did.py`, `experiments/geo_did.py`,
config `experiments/configs/geo_panel.json`. Results: `results/quasi_did.json`.
Run with `.venv/bin/python -m experiments.geo_did` (about 20 s).

Units: conversion rates are quoted as **conversions per 10,000 eligible customers per week**.

## 1. Why quasi-experiments

The rest of this repository has a luxury most advertisers lack: randomization at the
customer level (Hillstrom, Criteo). TV, radio, out-of-home and many regional campaigns can
only be switched on or off for whole markets, often chosen by the business, and a market
holdout may be too expensive to run. Propensity-score methods (Part 1, Extension B) need
every confounder to be observed. Quasi-experimental designs instead exploit a *structure*
in how the campaign was assigned:

| Design | Structure exploited | Key assumption |
|---|---|---|
| DiD | treated and control markets observed before and after launch | parallel trends |
| RDD | eligibility decided by a score crossing a threshold | continuity at the cutoff |
| Synthetic control | one treated market, many untreated donors, long pre-period | donor-based counterfactual |

## 2. Data provenance

| Component | Status | Source |
|---|---|---|
| Customer covariates (spend history, recency, product line, channel) | **real** | Hillstrom, 64,000 customers |
| Baseline conversion model | **calibrated** | logistic regression of conversion on the covariates, fitted on the 21,306 *control-arm* customers only (122 converters, rate 0.573%) |
| Average order value ($114.00) | **calibrated** | mean spend of the 122 control-arm converters |
| Markets, customer mix, population | simulated | |
| Weeks, trend, seasonality, shocks | simulated | |
| Campaign assignment and timing | simulated | |
| Campaign effect size | simulated, **chosen** (+0.10 on the logit scale) | not estimated from Hillstrom: an e-mail effect is not a TV effect |
| All outcomes and potential outcomes | simulated | |

Hillstrom's outcomes enter only through the control-arm calibration (baseline rates and
order value). No outcome is used as a market covariate, and the RCT's treatment arms are not
used at all.

## 3. Data-generating process

Markets g = 1..G (default 30), weeks t = 1..T (52), launch week t₀ = 33 (32 pre weeks, 20 post).

1. **Customer mix.** Market g draws 2,000 real Hillstrom customers with probability
   ∝ exp(a_g s_i), a_g ~ N(0, 0.5²), where s_i is a standardized engagement index (log past
   spend minus recency). Some markets get more engaged customers than others.
2. **Customer rates.** With l_i the calibrated conversion logit,
   μ⁰_i = ½ σ(l_i) and μ¹_i = ½ σ(l_i + 0.10); the ½ turns Hillstrom's two-week window
   into a week. Market baseline b_g = mean μ⁰_i, market effect τ_g = mean(μ¹_i − μ⁰_i).
3. **Expected potential outcomes** (rates):

       Y_gt(0) = b_g + α_g + λ_t + e_gt
       Y_gt(1) = Y_gt(0) + τ_g

   - α_g = b_g (exp(a'_g) − 1), a'_g ~ N(0, 0.15²): market level effect (multiplicative so
     levels stay positive)
   - λ_t = m [0.10 (t−1)/(T−1) + 0.10 sin(2πt/52) + w_t], w_t ~ N(0, 0.03²): common trend,
     seasonality and week shocks (m = average baseline)
   - e_gt: AR(1), coefficient 0.5, SD 0.05 m: serially correlated market shocks
4. **Assignment.** Eligibility E_g = σ(z(b_g) + N(0,1)) is fixed before launch. Ten markets
   are drawn without replacement with probability ∝ exp(logit E_g). Treated markets are
   therefore systematically **higher-converting** (average eligibility 0.79 vs 0.40 in the
   illustrative panel), but they do not trend differently.
   D_gt = treated_g × 1(t ≥ t₀).
5. **Realized outcomes.** Population N_g ~ lognormal (median 50,000). Conversions ~
   Binomial(N_g, Y_gt(D_gt)); revenue = conversions × $114.00.

Observed outcome: Y_gt = Y_gt(0) + D_gt [Y_gt(1) − Y_gt(0)], then binomial noise.

**Expected vs realized.** `true_y0` and `true_y1` are *expected* rates given the drawn
markets and shocks. The realized rate adds binomial sampling noise. The ground truth for a
given panel is therefore exact, not estimated.

**Why additive on the rate scale.** Parallel trends is a statement about a particular
scale. Because the time components λ_t are added to rates, parallel trends holds exactly
for rates. If they were added on the logit scale instead, markets with different baseline
rates would move by different amounts in rate terms, and DiD on rates would be biased
even though "nothing is wrong". That functional-form issue is a planned Phase 2 scenario.

**Bounds.** The generator raises an error rather than clipping if any expected rate leaves
(0, 1). With the default settings no draw failed in 2,000 seeds; the lowest expected rate
was 19% of the average rate.

### Data dictionary

The estimator-facing panel and the ground truth are **separate data frames**;
estimators never receive the truth (enforced by a test). Full list:
`results/quasi_geo_panel_dictionary.csv`.

| Column | Frame | Meaning |
|---|---|---|
| geo_id, week | both | simulated market and week |
| population | panel | eligible customers (constant over weeks) |
| treated, post, treatment, treatment_start | panel | group, period, treated × post, launch week |
| conversion_count, conversion_rate, revenue | panel | simulated outcomes |
| baseline_propensity | panel | pre-treatment mean calibrated rate of the market's customers |
| eligibility_score | panel | pre-treatment campaign score |
| seasonality, trend, week_shock, geo_effect, noise | truth | components of Y(0) |
| true_y0, true_y1, true_treatment_effect | truth | expected potential outcomes and τ_g |

## 4. Difference-in-differences

### Business problem

A campaign runs in 10 of 30 markets from week 33. How many extra conversions did it cause?

### Estimand

ATT over treated market-weeks after launch, in two weightings:

- **equal**: ATT = mean over treated markets of τ_g (each market counts once)
- **population**: ATT_pop = Σ N_g τ_g / Σ N_g, which equals total incremental conversions
  divided by total exposed customers

Unweighted estimators target the first; population-weighted estimators the second. In
this DGP τ_g varies little across markets (ATT 3.32 vs ATT_pop 3.33 per 10,000 in the
illustrative panel), so the two nearly coincide. They can differ a lot when large markets respond
differently from small ones.

### Why the naive comparisons fail

- **Before–after** in treated markets: (post − pre) = ATT + (change that would have
  happened anyway: trend, seasonality, shocks).
- **Treated vs control after launch**: = ATT + (pre-existing level gap). Here the gap is
  large because the business chose high-converting markets.

DiD subtracts the control group's before–after change, which removes both the common
time shocks and the time-invariant level gap:

    DiD = (Ȳ_T,post − Ȳ_T,pre) − (Ȳ_C,post − Ȳ_C,pre)

**Parallel trends.** E[Y(0)_post − Y(0)_pre | treated] = E[Y(0)_post − Y(0)_pre | control].
Levels may differ; changes may not. It cannot be tested after launch because treated
markets' post-launch Y(0) is never observed; pre-period trends are only indirect evidence
(Phase 2).

### Small numerical example

| | pre | post | change |
|---|---|---|---|
| treated | 10.0 | 15.0 | +5.0 |
| control | 8.0 | 10.0 | +2.0 |

DiD = 5.0 − 2.0 = 3.0. Before–after says 5.0 (credits the campaign for the +2.0 everyone
got); post-period comparison says 5.0 (credits it for the 2.0 level gap). This table is a
unit test (`tests/test_did.py::test_two_by_two_by_hand`).

### Regression forms and why they agree

    Interaction:  Y_gt = α + β Treated_g + γ Post_t + δ Treated_g·Post_t + ε_gt
    Two-way FE:   Y_gt = α_g + λ_t + τ D_gt + ε_gt

In the interaction model the four cell means are α, α+β, α+γ, α+β+γ+δ, so δ is exactly the
2×2 DiD. In TWFE the market dummies absorb Treated (constant within a market) and the week
dummies absorb Post (constant within a week). With one launch date and a balanced panel,
τ = δ = the 2×2 DiD, numerically. The same number is also the difference between the
group means of each market's change Δ_g = Ȳ_g,post − Ȳ_g,pre, which is the clearest way to
see what DiD does (right panel of the figure). With **staggered** launches and changing
effects, TWFE no longer equals a simple average of effects. That is out of scope until the
baseline is reviewed.

### Inference with 30 markets

Weekly rows within a market share persistent shocks (AR(1) here), so they are not
independent. Three choices are compared:

- **Market-level Welch t** on the 30 Δ_g values: one number per market, so serial
  correlation inside a market cannot mislead it; Welch–Satterthwaite degrees of freedom.
- **Geo-clustered SEs** (statsmodels CR1, t with G − 1 = 29 df).
- **Conventional iid SEs** on the TWFE regression, which treat 52 weekly rows per market as
  independent. Included only as a cautionary baseline.

With only 30 clusters (10 treated), cluster-robust SEs rely on asymptotics in the number of
clusters. As an additional check, a **wild cluster bootstrap** p-value (Rademacher weights,
null imposed, on the market-level statistic) is reported.

## 5. Results (simulated)

### One illustrative panel (seed 2026)

True ATT 3.32 per 10,000 per week (equal weights), 3.33 (population weights), i.e. 3,753
incremental conversions over 20 weeks.

| Estimator | Estimate | 95% CI |
|---|---|---|
| Before–after (treated) | 1.80 | – |
| Treated vs control, post | 11.06 | – |
| 2×2 DiD = interaction = TWFE = market-level | 3.37 | market Welch t: [2.75, 3.99] |
| TWFE, population-weighted | 3.26 | |

Interaction and TWFE estimates equal the 2×2 DiD to machine precision. Clustered SE of
TWFE 0.299; market-level Welch SE 0.299 (df 20.2); wild bootstrap p = 0.0001 (the smallest
attainable with 9,999 draws).

![DiD illustration](../results/figures/quasi_did_trends.png)

The dashed line, the treated markets' true Y(0), exists only because this is a simulation.
With real data it is exactly what DiD has to assume.

### Validation Monte Carlo: 500 panels, parallel trends valid

Bias is measured against each panel's own true ATT. MC SE in parentheses.

| Estimator | Bias | SD | RMSE |
|---|---|---|---|
| Before–after | −1.84 (0.02) | 0.43 | 1.88 |
| Treated vs control, post | +5.42 (0.13) | 2.92 | 6.10 |
| DiD (TWFE = market-level) | +0.02 (0.02) | 0.43 | 0.39 |
| DiD, population-weighted (vs ATT_pop) | +0.04 (0.02) | 0.43 | 0.38 |

The before–after bias is negative because the post period (weeks 33–52) falls in the
seasonal trough of the simulated cycle, which outweighs the upward trend. The post-period
comparison is biased upward by the selection of high-converting markets.

| 95% interval | Coverage, effect = +0.10 logit | Coverage, no effect | False-positive rate, no effect |
|---|---|---|---|
| Market-level Welch t | 0.966 (0.008) | 0.952 (0.010) | 0.048 (0.010) |
| TWFE, geo-clustered, t₂₉ | 0.960 (0.009) | 0.950 (0.010) | 0.050 (0.010) |
| TWFE, iid SEs | 0.898 (0.014) | 0.892 (0.014) | **0.108** (0.014) |
| TWFE pop-weighted, clustered (vs ATT_pop) | 0.952 (0.010) | 0.946 (0.010) | – |

- Ignoring within-market correlation under-states uncertainty: iid SEs are 15–21% too
  small (SD / mean SE = 1.27 and 1.18), so the false-positive rate doubles.
- Clustered and market-level inference are close to nominal with 30 markets in this DGP.
  That is a property of this design (independent markets, moderate AR(1)), not a general
  guarantee for 30 clusters.
- Power is 100% at this effect size; it is studied properly with smaller effects in Phase 5.
- The two scenarios reuse the same 500 seeds, so their results are not independent. A
  separate check with 3,000 fresh seeds under no effect gave mean estimates of
  −0.010 (MC SE 0.008) per 10,000 for population-weighted TWFE and −0.007 (0.008) for
  the market-level DiD, both consistent with zero. The +0.04 (0.02) in the table above is
  therefore treated as Monte Carlo noise.

## 6. Limitations so far

- Parallel trends holds **by construction** in this phase; the interesting question is
  how DiD fails when it does not (Phase 2).
- Market effects τ_g are nearly homogeneous; weighting choices matter little here.
- Revenue uses one fixed order value, so it is just conversions × $114 (no spend noise).
- Binomial sampling uses each market's average rate, i.e. it ignores customer-level
  heterogeneity within a week (a Poisson-binomial would be slightly less variable).
- The calibration model rests on only 122 control-arm conversions.
- Results depend on the DGP settings in `experiments/configs/geo_panel.json`; they show how
  the estimators behave in this design, not how large a real campaign's effect is.
