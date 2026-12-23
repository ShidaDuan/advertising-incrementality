# Quasi-experimental methods for advertising incrementality

**Status:** Phase 1 (simulated geographic panel, baseline DiD), its methodological audit,
and Phase 2 (event study, pre-trend tests, robustness scenarios). RDD, synthetic control,
the cross-method Monte Carlo and the interview guide follow in later phases. A
first-principles walkthrough of Phase 1 is in [phase1_walkthrough.md](phase1_walkthrough.md).

**All geographic and weekly data in this chapter are simulated.** Hillstrom is a
customer-level randomized e-mail experiment with no geography and no time dimension. Its
real customers and its control-arm conversion rate are used only to make the simulated
markets realistic. Nothing here is an observed TV or geographic advertising result.

Code: `upliftlab/quasi/geo_panel.py`, `upliftlab/quasi/did.py`; config
`experiments/configs/geo_panel.json`.

| Script | Output | Runtime |
|---|---|---|
| `experiments/geo_did.py` (Phase 1) | `results/quasi_did.json` | ~20 s |
| `experiments/geo_did_audit.py` (audit) | `results/quasi_did_audit.json` | ~1 min |
| `experiments/geo_did_scenarios.py` (Phase 2) | `results/quasi_did_scenarios.json` | ~35 s |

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
this DGP τ_g does vary (SD 0.59 around a mean of 3.4 among treated markets, mostly in
proportion to their baseline rates), but market population is drawn independently of τ_g,
so the two weightings nearly coincide (ATT 3.32 vs ATT_pop 3.33 per 10,000 in the
illustrative panel). They can differ a lot when large markets respond differently from
small ones.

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
- **Monte Carlo error vs bias.** A Monte Carlo average of (estimate − truth) equals the
  estimator's true bias plus Monte Carlo error, whose SE is the "MC SE". The
  population-weighted DiD shows +0.04 (MC SE 0.02) in both scenarios. Two facts settle it:
  (i) by construction this estimator is exactly unbiased here (weights fixed, parallel
  trends exact, mean-zero noise), and (ii) 3,000 fresh seeds under no effect gave −0.010
  (0.008), and −0.007 (0.008) for the market-level DiD. The +0.04 is Monte Carlo error.
  Re-using the same seeds in both scenarios (common random numbers) does **not** bias
  either scenario. It makes their Monte Carlo errors almost identical (correlation 0.87
  between the two scenarios' errors), so seeing +0.04 twice is one piece of evidence, not
  two. It also makes differences *between* scenarios very precise, which Phase 2 exploits.
  (A one-in-many 2.5-MC-SE deviation is also unremarkable when dozens of summaries are
  inspected.)

## 6. Phase 1 limitations

- Parallel trends holds **by construction** in this phase; the interesting question is
  how DiD fails when it does not (Phase 2).
- Market population is independent of τ_g, so weighting choices matter little here.
- Revenue uses one fixed order value, so it is just conversions × $114 (no spend noise).
- Binomial sampling uses each market's average rate, i.e. it ignores customer-level
  heterogeneity within a week (a Poisson-binomial would be slightly less variable).
- The calibration model rests on only 122 control-arm conversions.
- Results depend on the DGP settings in `experiments/configs/geo_panel.json`; they show how
  the estimators behave in this design, not how large a real campaign's effect is.

## 7. Phase 1 methodological audit

Script `experiments/geo_did_audit.py`, output `results/quasi_did_audit.json`. Outcome: **no
implementation or methodological error in the Phase 1 baseline**; the results above are
unchanged. Two statements in this document were corrected (the seed-reuse explanation and
the claim that τ_g is nearly homogeneous).

**A. Customers in markets.** Each market draws 2,000 Hillstrom customers *with
replacement*, with probability ∝ exp(a_g s_i). Within a market 97.0–99.1% of draws are
distinct; across the 30 markets, 38,898 of the 64,000 customers are used, and 38.8% of those
appear in two or more markets (at most 8). The draws are *composition templates* used only
to compute b_g and τ_g; the market's actual population N_g (median 50,000) is a separate
simulated number, so the same real customer profile can inform several markets. The tilt
keeps sampling broad: Kish effective share of the weights 0.53–1.00 (mean 0.89).

**B. Baseline model.** Unpenalized maximum-likelihood logistic regression (statsmodels
`Logit`, no regularization) of two-week conversion on 6 covariates (standardized log past
spend `zh`, standardized recency `zr`, `mens`, `womens`, `phone`, `multichannel`), fitted on
the 21,306 control-arm customers.

| | Estimate | SE |
|---|---|---|
| intercept | −5.49 | 0.33 |
| zh (spend) | +0.20 | 0.11 |
| zr (recency) | −0.39 | 0.10 |
| mens / womens | +0.28 / +0.21 | 0.29 / 0.29 |
| phone / multichannel | −0.07 / −0.22 | 0.20 / 0.29 |

122 events / 6 parameters = 20 events per parameter (above the usual rule of thumb of 10).
Discrimination is weak: AUC 0.64 in sample, **0.60 out of fold** (5-fold), McFadden R²
0.018. Mean prediction equals the observed rate (0.573%) by construction of the MLE with
an intercept. By predicted quintile, predicted vs observed rates are 0.26/0.31%,
0.37/0.31%, 0.52/0.40%, 0.70/0.75%, 1.01/1.10% (13–47 conversions per quintile, so each
observed rate is noisy). Consequences: the model sets a realistic overall level and a
plausible spread of baseline rates across markets (predicted two-week rates 0.18%–2.0%
across customers), but individual coefficients are imprecise; only recency is clearly
non-zero. That is adequate for a simulation template and would not be adequate for
targeting real customers.

**C. From +0.10 log-odds to a market effect.** For customer i, the weekly effect is
τ_i = ½[σ(l_i + 0.10) − σ(l_i)] ≈ 0.10 μ⁰_i (1 − 2μ⁰_i), so at these low rates it is close
to a **10.5% relative lift** (e^0.10 − 1 = 10.52%; realized 10.28–10.50% across
customers). Market effect τ_g = mean τ_i over the market's 2,000 profiles, so τ_g ≈ 0.105 b_g:
high-baseline markets have larger absolute effects. Because treated markets are selected
for high b_g, the ATT (3.39) exceeds the all-market ATE (3.03) even in the baseline.

**D. Valid probabilities.** Guaranteed mathematically: μ⁰_i, μ¹_i ∈ (0, ½) and
b_g + α_g = b_g e^{a_g} > 0. Not guaranteed: λ_t (seasonality, Gaussian week shocks) and
the AR(1) shocks e_gt are unbounded, so Y_gt(0) could in principle leave (0, 1). The
generator **raises an error instead of clipping or redrawing** (redrawing would silently
condition the DGP). Empirically, 0 of 2,000 baseline seeds failed; the lowest expected rate
was 19% of the average baseline and the highest 0.85%. Validity is therefore empirical for
these settings, enforced by a hard check.

**E. Assignment uses only pre-treatment information.** Treatment depends on the
eligibility score, which depends on b_g and its own noise, drawn before any outcome.
Changing every outcome-side setting at once (effect size, trend, seasonality, noise level and
persistence, week shocks) leaves assignment, eligibility and baseline identical
(also a unit test).

**F. Ground truth is never available to estimators.** `simulate` returns two frames; every
estimator takes only the panel, whose columns are fixed in `PANEL_COLUMNS` (tested). The
panel's `baseline_propensity` is a pre-treatment market characteristic computed from
customer covariates, not a potential outcome.

**G. Wild cluster bootstrap** (Rademacher, null imposed, 999 draws, 500 panels). Coverage
is obtained by test inversion: the 95% bootstrap interval contains the true ATT exactly when
the test of H₀: τ = true ATT does not reject.

| | Coverage | False-positive rate (no effect) |
|---|---|---|
| Wild bootstrap, effect = +0.10 | 0.960 (0.009) | – |
| Wild bootstrap, no effect | 0.948 (0.010) | 0.050 (0.010) |

With 30 markets the bootstrap agrees with the t-based inference. It matters with very few
markets: with 4 markets there are only 16 sign patterns, and the smallest attainable
p-value is 2/16 = 0.125 (walkthrough §14).

**H. Welch inference when effects vary.** Treated market changes are
Δ_g = (common change) + τ_g + noise, so the Welch variance of the treated mean includes
Var(τ_g)/n_T. For the ATT *of these particular markets* that term is not sampling error,
so the interval is conservative; for the average effect over the process that selects
markets, it is appropriate. Numbers (effect scenario): SD of (estimate − panel ATT) 0.394;
root-mean-square Welch SE 0.451; √(0.394² + 0.588²/10) = 0.436, where 0.588 is the mean
within-panel SD of τ_g among treated markets. Coverage is 0.966 for the panel ATT and 0.956
for the average ATT across panels. In Phase 2 with strongly heterogeneous effects the same
mechanism gives coverage of 1.000.

**I. Clustered vs market-level SE.** The TWFE clustered SE averages 0.999 of the
market-level Welch SE, so the statsmodels small-sample factor (which counts the 30 market
dummies in K) has no practical effect here.

## 8. Phase 2: event study, pre-trend tests and robustness scenarios

Each scenario changes **one** setting of the Phase 1 baseline, and all scenarios reuse the
same 500 seeds. Scenario randomness comes from a separate generator, so every scenario has
exactly the baseline's markets, assignment, shocks and binomial draws except for the change.

### Event study

    Y_gt = α_g + λ_t + Σ_{k≠−1} β_k · Treated_g · 1(t − t₀ = k) + ε_gt

β_k compares the treated–control gap in event week k with the gap in week −1:
β_k = (Ȳ_T,k − Ȳ_T,−1) − (Ȳ_C,k − Ȳ_C,−1) (unit-tested). Before launch β_k measures
differential movement in Y(0); after launch it measures effect plus any such movement.
Intervals are **pointwise**: each covers its own β_k 95% of the time, so with 31 leads
about 1–2 will exclude zero by chance (in the illustrative baseline panel, week −32 does).

### Joint pre-trend test (and a problem found)

A joint test of all 31 weekly leads is impossible with clustered SEs (the clustered
covariance has rank ≤ G − 1 = 29). Leads are therefore binned into 4-week blocks, with the
block just before launch as reference (7 contrasts).

- **First attempt:** cluster-robust Wald F(7, 29) on the TWFE block coefficients. Under the
  baseline (parallel trends true) it rejected **17.2%** of the time instead of 5%, and
  17–20% in every scenario. With 30 clusters a 7×7 cluster-robust covariance is too noisy to
  invert reliably, a known small-cluster failure.
- **Used instead:** a two-sample **Hotelling T²** on each market's vector of 7 block
  contrasts (one vector per market, exactly like the market-level DiD):
  F = (n − q − 1)/(q(n − 2)) T² ~ F(q, n − q − 1) = F(7, 22). Exact under normal,
  equal-covariance market vectors. Under the baseline it rejects **5.0%** (MC SE 1.0%).
  Both are reported.
- **Linear pre-trend test:** slope of Treated × week in pre-launch weeks (clustered, t₂₉):
  1 degree of freedom, more power against steady divergence, blind to other shapes.

**What pre-trend tests can and cannot do.** They test parallel trends *before* launch;
identification needs it *after* launch, which is untestable. Not rejecting is not
evidence of parallel trends when power is low, and conditioning on passing changes the
distribution of the estimate. Shocks that start exactly at launch (a concurrent local
event, spillover) leave no pre-launch trace at all.

### Placebo launch dates

A fake launch at week 17 using **only weeks 1–32** (16 "pre", 16 "post", all before the real
launch), so no treated week is mislabelled. Under parallel trends the placebo DiD is zero
in expectation.

### Predictions (written before running)

| Scenario | One change | Type | Predicted bias for the ATT |
|---|---|---|---|
| baseline | none | – | 0 |
| differential trend | Y(0) trend grows with the market's baseline (κ = 0.08) | identification | **positive**: treated markets were selected for high baselines; = κ m (z̄_T − z̄_C) × 26/51 |
| logit time scale | common time effects act on log-odds | identification (scale) | **negative, small**: a common log-odds move shifts rates ∝ p(1−p); treated p is higher and post is net lower than pre (seasonal trough) |
| heterogeneous effect | logit effect 0.10 + 0.10 z(eligibility) | estimand | 0 for the ATT; ATT > ATE |
| temporary effect | effect decays 20%/week | estimand | 0 for the post-period ATT, which is smaller and window-dependent |
| shock, random market | one random market ±30% of its level from launch | precision | 0; larger spread |
| shock, treated market | one treated market +30% of its level from launch | identification | **positive** = 0.3 × (mean treated level)/10 |
| spillover | controls get 30% of their own effect after launch | identification (SUTVA) | **negative** = −(mean spillover in controls) |

### Results (500 panels each; MC SE in parentheses; per 10,000 per week)

| Scenario | True ATT | Bias | Predicted | SD (est − ATT) | Mean SE | 95% coverage |
|---|---|---|---|---|---|---|
| baseline | 3.39 | +0.02 (0.02) | 0 | 0.39 | 0.44 | 0.966 |
| differential trend | 3.39 | **+1.08** (0.02) | +1.07 | 0.55 | 0.72 | 0.774 |
| logit time scale | 3.39 | **−0.37** (0.02) | negative | 0.48 | 0.46 | 0.876 |
| heterogeneous effect | 6.89 | −0.00 (0.02) | 0 | 0.43 | 1.37 | 1.000 |
| temporary effect | 0.84 | +0.01 (0.02) | 0 | 0.40 | 0.40 | 0.960 |
| shock, random market | 3.39 | −0.01 (0.04) | 0 | 0.84 | 0.79 | 0.984 |
| shock, treated market | 3.39 | **+1.01** (0.02) | +0.99 | 0.44 | 1.08 | 0.996 |
| spillover | 3.39 | **−0.83** (0.02) | −0.85 | 0.41 | 0.45 | 0.632 |

Because all scenarios share seeds, the baseline's Monte Carlo error (+0.02) recurs in every
row; differences from the baseline are therefore measured very precisely (e.g. spillover −
baseline = −0.845 against the predicted −0.853).

| Scenario | Joint pre-trend (Hotelling) | Joint, cluster Wald | Linear pre-trend | Placebo (wk 17) | Bias if Hotelling passes |
|---|---|---|---|---|---|
| baseline | 0.050 | 0.172 | 0.042 | 0.050 | +0.02 |
| differential trend | **0.124** | 0.320 | **0.250** | **0.198** | **+1.05** |
| logit time scale | 0.082 | 0.198 | 0.058 | 0.064 | −0.36 |
| heterogeneous effect | 0.060 | 0.182 | 0.044 | 0.048 | −0.00 |
| temporary effect | 0.060 | 0.186 | 0.052 | 0.058 | +0.01 |
| shock, random market | 0.048 | 0.182 | 0.046 | 0.054 | −0.00 |
| shock, treated market | 0.052 | 0.166 | 0.036 | 0.050 | +1.01 |
| spillover | 0.058 | 0.194 | 0.052 | 0.044 | −0.82 |

Rejection rates have MC SE ≈ 0.010 near 5%.

![Scenario summary](../results/figures/quasi_did_scenarios.png)

![Event studies](../results/figures/quasi_event_study.png)

### Interpretation, scenario by scenario

- **Violations of identification** (differential trend, logit time scale, treated-market
  shock, spillover) bias the estimate for the ATT, and the bias matches its formula. Only
  the differential trend leaves a pre-launch trace, and even there the tests are weak:
  Hotelling rejects 12%, the linear test 25%, the placebo 20%. Among panels that *pass*
  the joint test the bias is +1.05, almost the unconditional +1.08: passing a pre-trend test
  did not make the estimate trustworthy. The placebo estimate averages +0.69, which is the
  same trend over a 16-week instead of a 26-week gap, so placebo results can also *size* a
  suspected trend.
- **Changes of estimand, not bias** (heterogeneous and temporary effects). With one launch
  date, DiD compares the treated group's average change with the control group's; it never
  uses already-treated markets as controls, so effects varying across markets or over time
  are simply averaged (the problems of TWFE with heterogeneous effects arise with
  *staggered* adoption). The heterogeneous scenario's ATT (6.89) is almost twice the
  all-market ATE (3.65): DiD answers "what did the campaign do where it ran", not "what
  would it do everywhere". The temporary effect's ATT (0.84 averaged over 20 weeks) is a
  quarter of the launch-week effect and would change with the post window; power falls to
  52%. The event study shows the decay; the pooled DiD hides it.
- **Precision, not bias** (random-market shock): unbiased, but the SD doubles (0.84 vs
  0.39) and power falls to 89%.
- **Treatment-correlated vs independent shock.** The same ±30% local shock is harmless on
  average when it can hit any market with either sign, and biases DiD by +1.01 when it
  systematically coincides with treatment. Pre-trend tests and pre-period placebos cannot
  tell the two apart, since both start at launch; only knowledge of the market (or a
  leave-one-market-out check) can.
- **Coverage can hide bias.** Treated-market shock: coverage 0.996 despite a bias of
  +1.0, because the shocked market inflates the Welch SE (mean SE 1.08 vs SD 0.44); the
  intervals are wide *and* off-centre. Heterogeneous effects: coverage 1.000 because the SE
  includes cross-market effect variation (audit H).
- **Spillover.** DiD with contaminated controls estimates the contrast
  (direct effect − spillover on controls) = 2.54, and it is unbiased for that (+0.03, MC SE
  0.02); the direct ATT is 3.39. If the campaign also lifts nearby control markets, the
  total campaign effect is larger still, and DiD understates it twice over.

### Rate scale vs log-odds scale

DiD on log-odds uses logit((count + 0.5)/(population + 1)) and targets the log-odds ATT,
mean over treated post cells of logit Y(1) − logit Y(0).

| DGP (where parallel trends holds) | DiD on rates: bias vs rate ATT (coverage) | DiD on log-odds: bias vs log-odds ATT (coverage) |
|---|---|---|
| rate scale (baseline) | +0.02 / 3.39 (0.966) | +0.0122 / 0.0998 (0.882) |
| log-odds scale | −0.37 / 3.39 (0.876) | +0.0001 / 0.0995 (0.952) |

Each analysis is unbiased only on the scale where trends are parallel; the error is about
11–12% of the effect either way. Neither choice is free: parallel trends is a functional-form
assumption, and the data cannot say which scale is right except through pre-trends (the
Hotelling test rejects 8.2% under the log-odds DGP, barely above 5%). With rates that differ
less between groups, the two scales would nearly agree.

### Implementation decisions (Phase 2)

- One change per scenario; scenario randomness from a separate generator, so baseline
  draws are shared and the Phase 1 results are bit-identical.
- The market shock is proportional to the market's own level (±30%). An absolute shock of
  0.5 × average rate drove 12 of 500 panels below zero rates for low-rate markets.
- Joint pre-trend inference by Hotelling T² on market-level block contrasts; the cluster
  Wald version is reported only to document its over-rejection.
- Placebo dates use only pre-launch weeks.
- Spillover is modelled as a share of each control market's own effect; Y(0) is defined as
  "no campaign anywhere".

### Phase 2 limitations

- Each violation is one stylized mechanism with one size; pre-trend power depends on both.
- Hotelling assumes equal covariance of market vectors in the two groups; plausible here,
  not guaranteed in real data.
- No staggered adoption, no anticipation effects, no time-varying covariates.
- Spillover reaches all control markets equally; real spillover is usually local (nearby
  markets, shared media).
