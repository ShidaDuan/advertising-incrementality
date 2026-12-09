# Robust Uplift Modeling & Causal Inference for Marketing and Advertising Measurement

A compact research project that applies tools from quantitative finance (statistical
inference, out-of-sample model validation, Bayesian modeling, uncertainty quantification)
to marketing and advertising measurement: reading out an A/B test, finding *who* a
treatment persuades, valuing targeting policies with the experiment itself, testing when
observational methods recover a randomized answer, and carrying the same framework to 14
million users of an advertising incrementality dataset.

> **Status:** complete and verified: core Hillstrom analysis; Extension B (causal
> robustness); Extension A (Bayesian hierarchical lift); Criteo on the full 14M rows with a
> PySpark data pipeline; Extension C (lightweight ranking-stability study).

## Data

[Hillstrom MineThatData E-Mail Analytics (2008)](https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html):
64,000 customers randomized with probability 1/3 each to a Mens email, a Womens email, or
no email; visit, conversion and spend recorded over two weeks. The CSV is downloaded from
the original source and verified by SHA-256 (`upliftlab/data.py`). Only 578 customers
(0.9%) bought anything, which shapes every result below.

[Criteo Uplift Prediction v2.1](https://huggingface.co/datasets/criteo/criteo-uplift)
(Diemert et al., AdKDD 2018; CC BY-NC-SA 4.0): 13,979,592 users from pooled advertising
incrementality tests, 85% treated, 12 anonymized features, visit and conversion outcomes,
and ad exposure. Downloaded and checksum-verified; not redistributed. Analyzed on a 2%
uniform random sample (279,668 users) and on all 13,979,592 users.

## Research questions

1. What did each email cause, and how certain are we? (A/B readout)
2. Is there targetable heterogeneity in the effect, and do ML uplift models find it better
   than a one-line business rule? (uplift modeling, honest holdout evaluation)
3. Does targeting pay, under stated economic assumptions? (off-policy evaluation)
4. When randomization is removed, which estimators recover the randomized answer, and why
   do some miss it? (observational benchmark)
5. With a *known* truth, how do these estimators degrade as confounding grows, overlap
   shrinks, or a confounder is unobserved? (Extension B)
6. Can Bayesian partial pooling improve subgroup-level lift estimates when segments are
   small and conversions rare? (Extension A)
7. Does the same framework transfer to advertising incrementality data, and do findings
   from a 2% sample hold on all 14M users? (Criteo)
8. What does it cost to process and model 14M rows, and which parts need Spark? (scaling)
9. How stable are uplift model rankings across random splits? (Extension C)

## Validation protocol

- **Untouched holdout.** A stratified (arm x conversion) 70/30 split of all 64,000
  customers. The holdout is used once, for final uplift and policy numbers.
- **Cross-fitting.** On the training set, 5-fold out-of-fold scores are used for model
  comparison and model selection.
- **Fixed hyperparameters.** LightGBM settings are regularized for a ~1% outcome and fixed
  before evaluation; nothing is tuned on the holdout.
- **Uncertainty everywhere.** Bootstrap intervals for all effects, Qini coefficients and
  policy values; paired bootstrap for model-vs-rule comparisons; Monte Carlo standard
  errors for simulation bias.

## Results

All numbers come from `results/*.json`, produced by the scripts in `experiments/`.

### 1. A/B test

Sample-ratio test p = 0.90; largest covariate |SMD| = 0.014: randomization checks pass.

| Comparison | Metric | Effect [95% bootstrap CI] | Relative lift [95% CI] | Holm p |
|---|---|---|---|---|
| Mens vs none | visit | +7.66 pp [+7.00, +8.31] | +72% [+64%, +81%] | 2e-112 |
| Mens vs none | conversion | +0.68 pp [+0.50, +0.86] | +119% [+77%, +171%] | 6e-13 |
| Mens vs none | spend / customer | +$0.77 [+$0.49, +$1.07] | +118% [+63%, +192%] | 4e-07 |
| Womens vs none | visit | +4.52 pp [+3.89, +5.15] | +43% [+36%, +50%] | 1e-43 |
| Womens vs none | conversion | +0.31 pp [+0.15, +0.47] | +54% [+23%, +94%] | 3e-04 |
| Womens vs none | spend / customer | +$0.42 [+$0.17, +$0.67] | +65% [+22%, +124%] | 1e-03 |
| Mens vs Womens | visit | +3.14 pp [+2.43, +3.86] | +21% [+16%, +26%] | 1e-17 |
| Mens vs Womens | conversion | +0.37 pp [+0.17, +0.57] | +42% [+18%, +71%] | 4e-04 |
| Mens vs Womens | spend / customer | +$0.35 [+$0.04, +$0.66] | +32% [+3%, +70%] | 0.03 |

- **Variance reduction is negligible here.** CUPED on past-year spend reduces variance by
  at most 0.44% (corr ≤ 0.067). Lin regression adjustment on all covariates does better but
  still only 2.9% for visits and ≤ 0.3% for conversion and spend.
- **Power.** With ~21,300 customers per arm the conversion MDE (80% power, α = 0.05) is
  0.21 pp, i.e. a 36% relative lift. Detecting a 10% conversion lift would need ~286,000
  customers per arm.

### 2. Uplift models (conversion)

Qini coefficient (0 = random targeting, 1 = perfect) with 95% bootstrap CIs.

**Womens email** (training: 217 buyers; holdout: 94 buyers)

| Model | Cross-fitted, training | Untouched holdout | Holdout uplift in top 30% | Holdout Qini minus rule [paired CI] |
|---|---|---|---|---|
| S-learner (selected) | 0.064 [−0.023, 0.147] | 0.109 [−0.021, 0.225] | +0.57 pp | −0.029 [−0.175, +0.116] |
| T-learner | 0.036 [−0.047, 0.123] | 0.058 [−0.063, 0.175] | +0.45 pp | −0.080 [−0.225, +0.070] |
| X-learner | 0.007 [−0.078, 0.091] | 0.048 [−0.071, 0.158] | +0.29 pp | −0.090 [−0.236, +0.056] |
| Causal forest | 0.054 [−0.029, 0.137] | 0.067 [−0.057, 0.180] | +0.51 pp | −0.071 [−0.227, +0.089] |
| Rule: bought womens before | 0.051 [−0.015, 0.117] | **0.138 [0.035, 0.232]** | +0.83 pp | — |

**Mens email** (training: 272 buyers; holdout: 117 buyers)

| Model | Cross-fitted, training | Untouched holdout | Holdout uplift in top 30% | Holdout Qini minus rule [paired CI] |
|---|---|---|---|---|
| S-learner | −0.028 [−0.099, 0.051] | 0.018 [−0.094, 0.130] | +0.22 pp | −0.024 [−0.158, +0.118] |
| T-learner | −0.022 [−0.092, 0.056] | 0.051 [−0.057, 0.161] | +1.04 pp | +0.009 [−0.129, +0.150] |
| X-learner | −0.054 [−0.128, 0.025] | 0.036 [−0.078, 0.153] | +0.98 pp | −0.007 [−0.146, +0.137] |
| Causal forest (selected) | −0.002 [−0.071, 0.068] | 0.021 [−0.097, 0.117] | +0.83 pp | −0.022 [−0.154, +0.107] |
| Rule: bought mens before | 0.019 [−0.037, 0.079] | 0.043 [−0.043, 0.121] | +1.22 pp | — |

Findings:
- **No ML model is distinguishable from random targeting on conversion**, in either the
  cross-fitted training evaluation or the holdout. Only the Womens business rule has a
  holdout Qini interval excluding zero.
- **No model significantly beats the one-line rule.** Every paired CI for "model minus
  rule" contains zero. For the better-powered *visit* outcome (1,699 holdout visitors,
  Womens), the rule significantly beats the T-learner (−0.025 [−0.045, −0.004]) and the
  X-learner (−0.021 [−0.039, −0.002]).
- **Model selection on noise is fragile.** For Mens, the causal forest was selected by
  cross-fitted Qini (−0.002, i.e. the least negative) and then had the second-lowest holdout Qini.

![Qini curves](results/figures/qini_womens.png)

### 3. Targeting policies (holdout, per 10,000 customers)

Assumptions: 30% gross margin; $0.10 per email (send cost plus a fatigue allowance);
profit = margin × incremental revenue − cost × emails. One incremental conversion is valued
at margin × training-set average order value = $34.66 (used only by the threshold
policy). Values are inverse-propensity estimates with the known design probability 1/2.

| Policy | Womens: emails | Womens: incr. conversions | Womens: profit [95% CI] | Mens: emails | Mens: incr. conversions | Mens: profit [95% CI] |
|---|---|---|---|---|---|---|
| Email everyone | 10,000 | 31.2 | $614 [−$949, $2,200] | 10,000 | 67.3 | $762 [−$666, $2,294] |
| Email no one | 0 | 0 | $0 | 0 | 0 | $0 |
| Random 30% | 3,000 | 9.4 | $184 [−$285, $660] | 3,000 | 20.2 | $229 [−$200, $688] |
| Rule: bought this category | 5,519 | 37.5 | $763 [−$319, $1,839] | 5,567 | 45.4 | $803 [−$574, $2,307] |
| Model top 30% | 3,000 | 17.2 | $926 [$93, $1,874] | 3,000 | 25.0 | −$184 [−$1,167, $745] |
| Model: uplift × value > cost | 3,738 | 21.9 | $1,009 [$108, $1,972] | 8,835 | 57.9 | $876 [−$511, $2,401] |

- **Womens:** the model-targeted policies are the only ones whose profit interval excludes
  zero, but their advantage over emailing everyone (top 30% minus everyone:
  [−$1,023, +$1,593]) or over the rule ([−$718, +$1,198]) is not statistically established.
- **Mens:** the email helps broadly; targeting the top 30% by the selected model is worse
  than emailing everyone (difference [−$2,265, +$179]). Emailing everyone or the rule is
  the sensible default.
- **Profit rankings depend on the email cost assumption** (see `results/policy.json`,
  `profit_by_cost_per_email`). Comparing email-everyone, the rule and the model top 30% for
  Womens: at $0.02 per email, emailing everyone has the highest point estimate ($1,414 vs
  $1,205 and $1,166); at $0.25, only the top-30% policy stays profitable ($476 vs −$64 and −$886).

### 4. Observational benchmark (Mens email → visit)

Randomization is broken on purpose: treated customers are kept with probability
p(x) = sigmoid(1.2 · [z(log history) − z(recency)]), controls with 1 − p(x). This keeps the
covariate distribution (and ATE) of the RCT, so the full-RCT estimate, **7.66 pp
(SE 0.34)**, is the empirical benchmark. It is an estimate, not a known truth.
100 confounded samples of ~21,000 customers; max |SMD| 1.13 before and 0.031 after IPW weighting.

| Estimator | Mean (pp) | Bias vs RCT (pp) ± MC SE | RMSE (pp) | 95% CI coverage |
|---|---|---|---|---|
| Naive difference | 12.01 | +4.35 ± 0.03 (+57%) | 4.36 | 0% |
| Regression (Lin, with interactions) | 7.11 | −0.55 ± 0.05 (−7.2%) | 0.77 | 89% |
| PS matching (Abadie–Imbens SE) | 7.55 | −0.11 ± 0.10 (−1.4%) | 1.00 | 91% |
| IPW (Hajek) | 7.51 | −0.15 ± 0.08 (−2.0%) | 0.76 | 95% |
| AIPW (cross-fitted) | 7.52 | −0.14 ± 0.08 (−1.8%) | 0.76 | 95% |
| DML, partially linear | 7.26 | −0.40 ± 0.05 (−5.2%) | 0.64 | 94% |

- **The naive comparison is badly biased** (+57%, never covers the benchmark).
- **IPW, AIPW and matching land within ~2% of the RCT**, with IPW/AIPW at nominal coverage.
- **DML-PLR's bias is mostly an estimand mismatch, not an estimation error.** With
  heterogeneous effects, the partially linear model estimates an overlap-weighted average
  E[e(1−e)τ(X)] / E[e(1−e)], not the ATE. Its RCT analogue is 7.41 pp, and the DML mean
  (7.26) is within 0.15 pp of it: the same gap as IPW and AIPW have to the ATE.
- **Linear regression adjustment is the most biased adjusted method** (−0.55 pp, 10 MC SEs):
  with propensities spanning 0.02–0.99, a linear outcome model must extrapolate into
  regions with few comparable customers.

![Observational benchmark](results/figures/observational_benchmark.png)

### 5. Extension B: causal robustness with known truth

**Question.** The benchmark above compares against an RCT *estimate*. With a known truth,
how do the same six estimators degrade under (1) stronger confounding, (2) poor overlap,
and (3) an unobserved confounder?

**Design.** Real Hillstrom covariates, simulated treatment and visit-like outcomes with
explicit potential-outcome probabilities (`upliftlab/simulation.py`). The effect grows with
the same index that drives targeting. Two estimands are computed exactly: the **ATE**
(6.75 pp in every scenario) and the **overlap-weighted ATE (OATE)**,
E[e(1−e)τ(X)] / E[e(1−e)], which partially linear DML estimates. DML is scored against the
OATE and every other estimator against the ATE. 200 samples of n = 10,000 per setting,
13 settings; bias reported ± Monte Carlo SE.

| Setting (IPW ESS / n) | Estimator (target) | Bias (pp) | RMSE (pp) | 95% coverage |
|---|---|---|---|---|
| Moderate confounding, γ = 0.5 (0.85) | Regression (ATE) | −0.19 ± 0.05 | 0.78 | 96% |
| | Matching / IPW / AIPW (ATE) | −0.02 ± 0.07 / −0.02 ± 0.05 / −0.02 ± 0.05 | 0.94 / 0.76 / 0.76 | 94% / 96% / 96% |
| | DML-PLR (OATE) | −0.03 ± 0.05 | 0.74 | 97% |
| | DML-PLR scored vs ATE | −0.31 ± 0.05 | 0.80 | 96% |
| Strong confounding, γ = 1.0 (0.50) | Naive (ATE) | +9.24 ± 0.06 | 9.27 | 0% |
| | Regression (ATE) | −0.58 ± 0.06 | 1.07 | 92% |
| | Matching / IPW / AIPW (ATE) | −0.05 ± 0.08 / −0.03 ± 0.07 / −0.04 ± 0.07 | 1.19 / 1.03 / 1.02 | 94% / 94% / 94% |
| | DML-PLR (OATE) | −0.07 ± 0.06 | 0.87 | 94% |
| | DML-PLR scored vs ATE | −0.80 ± 0.06 | 1.18 | 86% |
| Poor overlap, η = 3 (0.13) | Regression (ATE) | +0.06 ± 0.11 | 1.58 | 93% |
| | Matching / IPW / AIPW (ATE) | +0.28 ± 0.19 / +0.25 ± 0.14 / +0.12 ± 0.15 | 2.73 / 1.98 / 2.06 | 90% / 96% / 96% |
| | DML-PLR (OATE) | +0.13 ± 0.11 | 1.56 | 94% |
| Unobserved confounder, ρ = 0.5 (0.86) | All adjusted estimators | +3.0 to +3.4 | 3.1 to 3.5 | 0–4% |

Findings:
- **With measured confounders, IPW, AIPW and matching stay unbiased** across all confounding
  strengths (|bias| ≤ 0.07 pp for IPW and AIPW, ≤ 0.14 pp for matching, at γ ≤ 1);
  stronger confounding costs precision, not validity
  (IPW effective sample size falls to 50% of n at γ = 1).
- **Linear regression adjustment becomes biased as confounding grows** (−0.58 pp, −9% of
  the ATE, at γ = 1): the linear outcome model is misspecified and extrapolates.
- **DML-PLR is unbiased for its own target, the OATE, in every identified setting**
  (|bias| ≤ 0.13 pp). Scored against the ATE it is biased by up to −0.80 pp (−12%) with 86%
  coverage. That is a difference of estimand, not an estimation failure. Its low RMSE
  under poor overlap comes from estimating that different, overlap-weighted quantity.
- **Poor overlap inflates variance, mostly for weighting and matching.** At η = 3 the IPW
  ESS is 13% of n; RMSE rises 2.6x for IPW and 3x for matching relative to η = 0, while
  coverage of IPW/AIPW stays at 96%.
- **No adjustment method survives an unobserved confounder.** At ρ = 0.5 every adjusted
  estimator is biased by about +3.1 to +3.4 pp (+46% to +50% of the ATE), with 0–4% coverage. More
  flexible models (AIPW, DML) do not help: identification fails, not estimation.

![Robustness](results/figures/robustness.png)
![Estimand and ESS](results/figures/robustness_estimand_ess.png)

**Verification of the matching standard errors.** `observational.matching` implements the
Abadie–Imbens (2006) ATE variance for one match with replacement. Two departures from that
theory: the matching variable is an *estimated* propensity score, and no bias correction
is applied. With fresh outcomes in every replication, the AI standard error averaged
**0.93 of the true Monte Carlo SD** (range 0.83–0.98) over the 10 identified settings, with
mean coverage of 92.7% (89.5–94.5%), versus 0.995 and 95.0% for IPW. So the AI SE is usable but
slightly anti-conservative here, which explains why Part 1's matching coverage (91%) falls
short of 95%. It is not the conservative behavior that large-sample theory for
estimated propensity scores predicts.

**Verification of policy-evaluation probabilities.** Each arm was assigned with probability
1/3, so within an {email, control} pair P(T = 1) = 1/2 exactly. The stratified holdout
keeps 30.0% of every (arm, conversion) stratum (37/122 = 30.3% is integer rounding), so
selection into the holdout does not depend on treatment or outcome. In a simulation with
known policy value 0.00996, the e = 1/2 estimator averaged 0.00989 (MC SE 0.00005).

### 6. Extension A: Bayesian hierarchical subgroup lift

**Question.** Can partial pooling improve subgroup lift estimates when segments are small
and conversions rare?

**Setup.** 19 segments (past-spend tier x purchase channel) with 114–3,840 customers per arm
and 0–36 conversions per cell. Three estimators of each segment's conversion lift:
complete pooling (one overall lift), no pooling (per-segment difference, Agresti–Caffo CI),
and a hierarchical logistic model with segment-specific baselines and effects (PyMC, NUTS,
non-centered; `upliftlab/bayes.py`). Lifts are reported on the probability scale.

**Real data, Womens email.**
- Raw segment lifts range from −0.73 to +2.11 pp; hierarchical posterior means range from
  +0.18 to +0.73 pp. The SD of segment estimates shrinks from 0.69 to 0.16 pp, and the
  median interval width from 2.4 to 1.1 pp. The smallest segments shrink the most.
- 3 of 19 raw intervals exclude zero; 14 of 19 segments have P(lift > 0) > 0.95 under the
  default prior. The posterior of the between-segment effect SD (log-odds) is 0.22
  [0.01, 0.55]: the data cannot distinguish "no heterogeneity" from moderate heterogeneity.
- **Diagnostics:** max R-hat 1.004, min bulk ESS 1,191, 0 divergences. **Posterior predictive
  checks:** all 38 observed cells lie within their 95% predictive intervals; the model
  reproduces the observed between-segment spread of lifts (predictive p = 0.54).
- **Prior sensitivity:** loose or fully widened priors change segment means by at most
  0.07 pp. A tight prior on effect heterogeneity (σ_β ~ HalfNormal(0.1)) moves them by up to
  0.21 pp and raises the count with P(lift > 0) > 0.95 from 11 (loose) or 14 (default) to 19.
  **Segment-level "significance" depends on the prior; point estimates largely do not.**
- Mens email: segment estimates shrink similarly (SD 0.67 → 0.22 pp); all 19 segments have
  P(lift > 0) > 0.95, consistent with a strong, broad effect.

![Shrinkage](results/figures/bayes_shrinkage_womens.png)

**Semi-synthetic evaluation** (real segment sizes, known effects, 100 replications per truth):

| Truth | Method | RMSE (pp) | Coverage | Mean width (pp) |
|---|---|---|---|---|
| Exchangeable effects (model's assumption) | No pooling | 0.96 | 97% | 3.17 |
| | Complete pooling | 0.61 | 31% | 0.33 |
| | Hierarchical | **0.44** | 91% | 1.38 |
| Three large-effect outlier segments | No pooling | 0.94 | 98% | 3.18 |
| | Complete pooling | 1.17 | 28% | 0.34 |
| | Hierarchical | **0.63** | 96% | 1.76 |

- **Partial pooling cut RMSE by 54% (exchangeable) and 33% (outliers) relative to no
  pooling**, with intervals 45–55% as wide.
- **The cost of shrinkage falls on unusual segments.** In the outlier regime, the outlier
  segments' hierarchical estimates are biased by −0.82 pp with 84% coverage, while no pooling
  is nearly unbiased there (−0.10 pp, 98% coverage).
- **Coverage is slightly below nominal for small segments** under the exchangeable truth
  (89% vs 93% for large segments).
- Sampler health across 200 fits: max R-hat 1.03; one fit had a single divergence.

### 7. Criteo: advertising incrementality, from a 2% sample to all 14M users

**Limitations, stated before any causal reading.** The release pools several
incrementality tests and was *"sub-sampled non-uniformly so that the original incrementality
level cannot be deduced"* (dataset documentation); the sampling rule is not published.
Incrementality differs by advertiser, and the advertiser is not given (v1 leaked it through
features; v2.1 is the corrected release). Features are anonymized random projections.
Therefore: absolute lifts below are **not** the campaigns' real incrementality, and no
estimate here is claimed to be the true causal effect of advertising.

**Randomization diagnostics.** Same code on the 2% sample (279,668 users) and on all
13,979,592 users (PySpark validation and balance, Section 8):

| | 2% sample | Full data |
|---|---|---|
| Treated share | 84.98% | 85.00% |
| Max \|SMD\| across 12 features | 0.055 (f3) | 0.049 (f3) |
| Cross-validated AUC predicting treatment from features | 0.509 (permutation 95th pct 0.502) | 0.5105 (null SE 0.0002, z = 49) |
| Exposed controls | 0 | 0 |

On the full data, the small dependence of treatment on features is unambiguous: P(T = 1 | X)
is not constant in the pooled file, which is what pooling tests with different treatment
ratios would produce.

**Intention-to-treat estimates** (95% CI):

| Outcome | Data | Raw difference | Lin-adjusted | AIPW-adjusted |
|---|---|---|---|---|
| Visit (base 4.7%) | 2% sample | +1.17 pp [0.97, 1.37] | +0.90 pp | +0.83 pp [0.65, 1.00] |
| | Full | +1.03 pp [1.01, 1.06] | +0.77 pp [0.75, 0.80] | +0.74 pp [0.72, 0.77] |
| Conversion (base 0.29%) | 2% sample | +0.133 pp [0.087, 0.179] | +0.117 pp | +0.115 pp [0.068, 0.162] |
| | Full | +0.115 pp [0.108, 0.122] | +0.100 pp [0.093, 0.107] | +0.100 pp [0.093, 0.106] |

- **The 2% pattern holds at full scale:** covariate-adjusted estimates are lower than the raw
  difference, by 0.29 pp for visits (raw 39% higher than AIPW) and 0.015 pp for conversions
  (15% higher). At full scale the raw and adjusted intervals no longer overlap.
- **This gap is not proof of confounding bias.** It is consistent with an advertiser mix that
  differs between arms, but also with (i) misspecified adjustment models, (ii) estimators
  that weight heterogeneous advertisers differently and so target different averages, and
  (iii) the unpublished non-uniform subsampling, which, if it depended on treatment or
  outcomes, would leave neither number equal to a population effect. The data cannot
  distinguish these explanations; both estimates are reported.
- **ITT vs effect of exposure.** Only 3.6% of treated users were shown an ad and no control
  was. Under the exclusion restriction the Wald/IV complier effect (CACE) of exposure is
  +28.7 pp on visits [27.9, 29.5] (+21.0 pp using AIPW numerator and denominator) and +3.2 pp
  on conversions (+2.8 pp), subject to the same caveats.

**Uplift models** (2%: 83,901-user holdout; full: 4,191,707-user holdout with 197,317 visits
and 12,249 conversions, models trained on 9,787,885 users). Qini [95% CI]:

| | S-learner | T-learner | X-learner | Response model |
|---|---|---|---|---|
| Visit, 2% sample | 0.089 [0.051, 0.126] | 0.066 [0.031, 0.102] | 0.069 [0.035, 0.101] | 0.088 [0.051, 0.126] |
| Visit, full | 0.086 [0.082, 0.092] | 0.086 [0.081, 0.091] | **0.090 [0.086, 0.095]** | 0.084 [0.079, 0.089] |
| Conversion, 2% sample | 0.265 [0.083, 0.467] | 0.007 [−0.143, 0.188] | 0.126 [−0.051, 0.312] | 0.273 [0.091, 0.474] |
| Conversion, full | 0.188 [0.158, 0.216] | 0.166 [0.138, 0.193] | 0.181 [0.151, 0.206] | **0.190 [0.160, 0.218]** |

- **Full data resolves what the sample could not.** Qini intervals are about 7x narrower
  (≈ √50, as expected for 50x more data). On
  visits, the X-learner and S-learner now beat the response model (paired differences
  [+0.003, +0.010] and [+0.002, +0.004]); with the 2% sample no difference was detectable.
  The advantage is concentrated at the top of the ranking: visit uplift among the top 10%
  is 6.31 pp for the X-learner vs 4.96 pp for the response model, while at the top 30% all
  models reach about 2.9 pp (point estimates).
- **On conversions the response model remains as good as or better than every uplift model**
  (S-learner minus response [−0.003, −0.001]; T-learner [−0.042, −0.004]): the users most
  likely to convert are also those whose conversion the ad changes most.
- The 2% conversion Qinis of the best models (0.27) were higher than on the full data
  (0.19), though within their wide intervals: small-sample point estimates can look
  optimistic.
- Caveat: Qini evaluation assumes randomization within the evaluation sample; the slight
  feature-dependence of treatment means the curves may carry a small bias.

![Criteo full Qini](results/figures/criteo_full_qini_visit.png)

### 8. Scaling: Spark data processing vs single-node model training

Spark (local mode, 12 cores, Apple M4 Pro, 24 GB) does **data processing only**: ingestion
with an explicit schema, validation, descriptive statistics, balance diagnostics, a
deterministic split and Parquet storage (`upliftlab/spark_prep.py`). **Model training is not
distributed**: LightGBM and statsmodels run on one machine, reading the Parquet output.

| Stage (all 13,979,592 rows) | Engine | Time | Peak RSS |
|---|---|---|---|
| CSV.gz → typed Parquet (310 MB) | Spark | 43 s | 4.4 GB |
| Validation pass (nulls, binaries, exposed controls) on Parquet | Spark | 1.2 s | 3.0 GB |
| Descriptive statistics + SMD balance on Parquet | Spark | 1.2 s | 3.2 GB |
| Treatment-prediction AUC, 5-fold LightGBM | single node | 87 s | 5.0 GB |
| Lin regression with HC2 errors (25 regressors) | single node | 58–69 s | 8.3 GB |
| AIPW, 5-fold cross-fitted (per outcome) | single node | 201–234 s | 6.4 GB |
| One uplift model, fit on 9.8M + score 4.2M | single node | 17–37 s | 7.9 GB |
| Poisson bootstrap of 4 Qinis, 100 replicates, 4.2M rows | single node | 65–67 s | 6.0 GB |

- **Ingestion is the bottleneck and it does not parallelize:** a gzip file is not splittable,
  so Spark reads it in one task. Converting to Parquet once makes later passes parallel:
  a full read-validate-describe-write pass takes 11 s on 12 cores vs 25 s on 1 core, and
  is nearly flat from 0.14M to 7M rows (3.8–6.3 s, fixed overhead dominates). There is no
  gain beyond 4 cores (10.6 s vs 11.2 s), consistent with an I/O-bound write (not profiled).
- **Single-node training scales about linearly above 1M rows** (T-learner 0.6 s at 98k rows,
  3.2 s at 979k, 22 s at 9.8M; AIPW 5 s, 21 s, 230 s at 14M) and fits in 8.3 GB, so this
  dataset does not need distributed training. Spark would matter for data larger than one
  machine's memory or for repeated ad-hoc aggregation; that is not demonstrated here.
- Peak RSS includes the Python process and Spark's JVM; it is sampled every 0.2 s and is
  approximate. The 9.8M-row T-learner point also includes scoring the 4.2M-row holdout.

![Scaling](results/figures/criteo_scaling.png)

### 9. Extension C (lightweight): how stable are model rankings?

20 random stratified 70/30 splits per dataset (the split seed is also the model seed). Each
model is refit per split and scored by test-set Qini. Kendall's W measures agreement of the
model rankings across splits (1 = identical, 0 = none). Top-30% overlap is the Jaccard
similarity of the targeted sets on customers shared by two test sets (random targeting: 0.18).

| Dataset (Kendall's W) | Model | Qini mean (SD) | Ranked first | Top-30% overlap |
|---|---|---|---|---|
| Hillstrom Womens conversion (W = 0.40) | Causal forest | 0.111 (0.056) | 45% | 0.56 |
| | S-learner | 0.097 (0.049) | 15% | 0.54 |
| | Rule | 0.079 (0.044) | 30% | — |
| | T- / X-learner | 0.074 / 0.057 (0.05) | 10% / 0% | 0.51 / 0.50 |
| Hillstrom Mens conversion (W = 0.07) | Four learners | 0.003–0.009 (0.04–0.06) | 5–20% each | 0.46–0.48 |
| | Rule | 0.033 (0.028) | 50% | — |
| Criteo 2% visit (W = 0.28) | Response model | 0.095 (0.006) | 30% | 0.95 |
| | S-learner | 0.094 (0.010) | 40% | 0.87 |
| | T- / X-learner | 0.077 / 0.080 (0.014 / 0.020) | 5% / 25% | 0.68 / 0.71 |

- **A single split cannot crown a model on Hillstrom.** The split-to-split SD of the Qini
  (~0.05) is about half its mean. On the original holdout (Section 2) the rule had the best
  Womens Qini (0.138) and the causal forest 0.067; across 20 splits the causal forest ranks
  first most often (45%) and beats the rule in 70% of splits, but its average advantage
  (0.111 vs 0.079) is smaller than the split-to-split SD of either model.
- **For the Mens email, rankings are essentially random (W = 0.07)**: every learner's Qini is
  positive in only 45–55% of splits. Only the rule is consistently positive (90%).
- **Criteo shows what real signal looks like**: every model's Qini is positive in every
  split, and the targeted top 30% is highly reproducible (overlap 0.87–0.95 for the
  response model and S-learner). W is still low (0.28) because the top models are nearly
  tied: *rank* instability among near-equal models is not the same as unreliable targeting.

![Stability](results/figures/stability.png)

## Comparison with the reference repository

This project re-implements, independently, the core Hillstrom analyses of
[PremSundarB/email-uplift-experimentation](https://github.com/PremSundarB/email-uplift-experimentation)
(that repository has no license, so no code was reused). Differences:

| Topic | Reference | This project | Why |
|---|---|---|---|
| A/B effects, SRM, balance, CUPED | — | Identical point estimates (e.g. +7.66 pp, +0.68 pp, +$0.77) | Same data and estimators; validates the pipeline |
| Uplift evaluation | 5-fold OOF on all data | Cross-fitting on 70% + untouched 30% holdout | Selection and evaluation on separate data |
| Best Womens conversion Qini | 0.102 [0.037, 0.171] (causal forest) | 0.054 [−0.029, 0.137] cross-fitted; 0.067 [−0.057, 0.180] holdout | Less training data per fit and a different evaluation sample. The reference's own per-fold Qinis range from −0.008 to 0.162. Both projects agree that ML does not beat the rule. |
| Policy values | Same data as model selection | Holdout only | Avoids optimistic bias from choosing the best of five models |
| Matching coverage | 51% | 91% (Part 1); 93% on average with known truth | Abadie–Imbens standard errors instead of naive ones; still slightly anti-conservative (Extension B) |
| DML bias | −6%, unexplained | −5.2%, explained as estimand mismatch | PLR targets an overlap-weighted effect; confirmed with known truth in Extension B |
| Regression adjustment | −4% bias, 95% coverage | −7.2% bias, 89% coverage | Lin interactions with a linear outcome model; extrapolation under poor overlap |
| Criteo visit uplift (full data) | T / X-learner Qini 0.083 [0.077, 0.088] / 0.085 [0.079, 0.090] | 0.086 [0.081, 0.091] / 0.090 [0.086, 0.095] | Consistent |
| Criteo conversion uplift (full data) | T / X-learner 0.110 / 0.163; "X beats T as theory predicts" | 0.166 [0.138, 0.193] / 0.181 [0.151, 0.206]; intervals overlap | Different hyperparameters and split; the X-over-T advantage is not robust here |
| Criteo ITT | Overall ATE as a raw difference | Raw and covariate-adjusted ITT, CACE of exposure, randomization diagnostics | Treatment is slightly predictable from features in the pooled file |
| Criteo baseline | None | Response model, which matches or beats uplift models on conversion | Uplift models must beat the simplest targeting score |
| Scope | PySpark, FastAPI, Docker | PySpark for data processing only; no serving | Deliberately simple |

## Limitations

- **Rare outcome.** 94–117 buyers per holdout comparison: uplift and policy intervals are
  wide, and no ML model's advantage is statistically established.
- **Single-split rankings are fragile.** Extension C shows a split-to-split Qini SD of about
  0.05 on Hillstrom, so the model ranking in Section 2 reflects one split. Extension C is
  deliberately lightweight: 20 splits, no learning curves over training size.
- **Economic assumptions** (margin, cost per email) are not in the data; profit rankings
  are sensitive to the email cost.
- **Observational benchmark** uses selection on observed covariates by construction, and
  its benchmark is itself an estimate. Extension B adds known truth, but its outcome model
  is a choice; conclusions about *which* estimator wins depend on that design.
- **Bayesian subgroups** use one segmentation (spend tier x channel). Segment-level
  "probability of positive lift" is prior-sensitive (11–19 of 19 segments for Womens).
- **Criteo** is a release subsampled non-uniformly by an unpublished rule that pools tests
  across advertisers: absolute lifts are not business numbers, the raw-vs-adjusted gap is
  described but not attributed to a cause, and covariate adjustment can only account for
  the advertiser mix the features reveal.
- **Scaling results** are from Spark in local mode on one laptop (12 cores, 24 GB), not a
  cluster, and model training is single-node; memory peaks are sampled and approximate.

## Repository layout

```
upliftlab/          library code (plain functions)
  data.py           download, validation, features, train/holdout split
  stats.py          A/B inference: Welch, bootstrap, Holm, SRM, SMD, power, CUPED, Lin
  metrics.py        Qini / uplift curves, Qini coefficient, AUUC, uplift@k, bootstrap
  learners.py       S-, T-, X-learner, causal forest (EconML), cross-fitting
  policy.py         IPW policy value with known propensities
  observational.py  confounded sampling, naive / regression / matching / IPW / AIPW / DML
  simulation.py     semi-synthetic potential outcomes and exact estimands (Extension B)
  bayes.py          hierarchical logistic model (PyMC), pooling baselines (Extension A)
  criteo.py         Criteo download, sampling, validation, CACE
  spark_prep.py     PySpark: schema, validation, statistics, balance, split, Parquet
  bench.py          wall time and peak memory (Python + JVM) of a code block
experiments/        one script per analysis -> results/*.json and results/figures/
docs/methodology.md mathematical details
tests/              unit tests (simulated data with known answers)
```

## Reproduce

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m experiments.ab_test         # ~15 s
.venv/bin/python -m experiments.uplift          # ~1.5 min
.venv/bin/python -m experiments.policy          # needs uplift results
.venv/bin/python -m experiments.observational   # ~1 min (parallel)
.venv/bin/python -m experiments.robustness      # ~6 min (parallel)
.venv/bin/python -m experiments.bayes_subgroups # ~4 min (MCMC, parallel)
.venv/bin/python -m experiments.criteo          # ~3.5 min; downloads 311 MB on first run

# Full Criteo (needs Java 17: set JAVA_HOME, or unpack a JDK 17 into ~/.local/jdk-17*)
.venv/bin/python -m experiments.criteo_spark    # ~3 min: Spark ingestion -> Parquet + benchmark
.venv/bin/python -m experiments.criteo_full     # ~21 min: ITT, AIPW, CACE, uplift on 14M rows
.venv/bin/python -m experiments.scaling_plot
.venv/bin/python -m experiments.stability       # ~2.5 min (needs the 2% Criteo sample)
.venv/bin/python -m pytest
```

All randomness is seeded. Re-running Part 1 and Extension B in a changed package
environment reproduced 3,341 reported numbers to within a relative 6e-6. See
`docs/methodology.md` for the mathematics.

## Resume bullets (based only on the verified results above)

- Re-analyzed a 64,000-customer randomized email experiment and built a semi-synthetic causal
  benchmark (13 settings x 200 Monte Carlo runs, exact estimands): showed IPW/AIPW remain
  unbiased under measured confounding while partially linear Double ML is unbiased only for
  the overlap-weighted effect (up to 12% off the ATE), and that no estimator survives an
  unobserved confounder; repeated-split analysis showed single-split uplift model rankings
  are unstable (Kendall's W 0.07–0.40).
- Built Bayesian hierarchical logistic models in PyMC for subgroup conversion lift across 19
  sparse segments; in semi-synthetic tests with known effects, partial pooling cut RMSE by
  33–54% versus per-segment estimates, with documented shrinkage bias on outlier segments,
  convergence diagnostics, posterior predictive checks and prior sensitivity analysis.
- Scaled an advertising incrementality analysis to 14M users (Criteo) with a PySpark
  ingestion, validation and Parquet pipeline (11 s per full pass on 12 cores) feeding
  single-node LightGBM models; detected feature-dependent treatment assignment in pooled
  tests (AUC 0.51, z = 49), reported raw vs AIPW-adjusted lift (1.03 vs 0.74 pp) without
  over-claiming causality, and found uplift models beat a response-model baseline on visits
  but not on conversions.
