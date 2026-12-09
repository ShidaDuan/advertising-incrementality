# Methodology

Notation: $X$ pre-treatment covariates, $T \in \{0,1\}$ treatment (email sent), $Y$ outcome,
$Y(1), Y(0)$ potential outcomes, $\tau(x) = E[Y(1) - Y(0) \mid X = x]$ the conditional
average treatment effect (CATE), $\tau = E[\tau(X)]$ the average treatment effect (ATE),
$e(x) = P(T = 1 \mid X = x)$ the propensity score.

## 1. Randomized A/B readout

**Estimand and estimator.** Randomization gives $T \perp (Y(1), Y(0))$, so
$\tau = E[Y \mid T=1] - E[Y \mid T=0]$, estimated by the difference in means
$\hat\tau = \bar Y_1 - \bar Y_0$ with Welch standard error
$\widehat{SE} = \sqrt{s_1^2/n_1 + s_0^2/n_0}$. Intervals are normal-approximation and
percentile-bootstrap (arms resampled independently); with $n \approx 21{,}000$ per arm the
two agree to the third significant digit.

**Relative lift.** $r = \bar Y_1 / \bar Y_0 - 1$. Its interval is built on the log
scale by the delta method, $\mathrm{Var}(\log \bar Y_1/\bar Y_0) \approx s_1^2/(n_1 \bar Y_1^2) + s_0^2/(n_0 \bar Y_0^2)$,
then exponentiated, which keeps the interval above $-100\%$ and is better behaved for rare outcomes.

**Randomization checks.** Sample ratio mismatch: $\chi^2$ goodness-of-fit of arm counts
against the design shares $(1/3, 1/3, 1/3)$. Covariate balance: standardized mean
differences $\mathrm{SMD} = (\bar x_1 - \bar x_0)/\sqrt{(s_1^2 + s_0^2)/2}$; $|\mathrm{SMD}| < 0.1$ is the usual threshold.

**Multiple testing.** Holm's step-down procedure controls the family-wise error rate
under arbitrary dependence. Two families: the six primary tests (2 emails x 3 metrics vs
control) and the three Mens-vs-Womens comparisons.

**Power.** For a two-sided level-$\alpha$ z-test with power $1-\beta$, the minimum detectable
effect is $\mathrm{MDE} = (z_{1-\alpha/2} + z_{1-\beta}) \sqrt{\sigma_1^2/n_1 + \sigma_0^2/n_0}$,
and the required sample size per arm is $n = (z_{1-\alpha/2} + z_{1-\beta})^2 (\sigma_1^2 + \sigma_0^2)/\delta^2$.

**CUPED and regression adjustment.** For a pre-treatment covariate $X$,
$Y^{cv} = Y - \theta (X - \bar X)$ with $\theta = \mathrm{Cov}(Y, X)/\mathrm{Var}(X)$. Because $X$
is independent of $T$, the adjusted difference in means is still unbiased, and its variance
is multiplied by $1 - \rho^2$, $\rho = \mathrm{corr}(Y, X)$. The multivariate generalization is
Lin's (2013) estimator: OLS of $Y$ on $T$, centered $X$ and $T \times$ centered $X$, with HC2
standard errors; the coefficient on $T$ is the ATE.

## 2. Uplift (CATE) models

| Learner | Estimate of $\tau(x)$ |
|---|---|
| S-learner | fit $\mu(x, t)$ on all data; $\hat\tau(x) = \hat\mu(x, 1) - \hat\mu(x, 0)$ |
| T-learner | fit $\mu_1, \mu_0$ separately per arm; $\hat\tau = \hat\mu_1 - \hat\mu_0$ |
| X-learner | impute $D_i^1 = Y_i - \hat\mu_0(X_i)$ (treated), $D_i^0 = \hat\mu_1(X_i) - Y_i$ (control); regress each on $X$ to get $\hat\tau_1, \hat\tau_0$; $\hat\tau = e\,\hat\tau_0 + (1-e)\,\hat\tau_1$ |
| Causal forest | generalized random forest (honest splitting) solving the local moment $E[(Y - \tau(x) T - \beta(x))(T, 1)' \mid X = x] = 0$ |
| Business rule | $\hat\tau(x) = 1\{\text{customer bought from the email's category}\}$ |

All learners use LightGBM base models with fixed, heavily regularized hyperparameters
(`upliftlab/learners.py`), chosen before seeing results. The design propensity within an
email-vs-control pair is $e = 1/2$.

**Validation protocol.** A stratified (arm x conversion) 70/30 split of all 64,000
customers creates an untouched holdout. On the training set, 5-fold cross-fitting gives
out-of-fold scores: each customer is scored by a model that never saw them. Model
selection uses only those scores. Models are then refit on the full training set and
the holdout is scored once.

**Qini curve and coefficient.** Rank customers by $\hat\tau$. For the top fraction $\phi$, with
$Y_t(\phi), Y_c(\phi)$ the summed outcomes and $N_t(\phi), N_c(\phi)$ the counts in each arm,

$$Q(\phi) = \frac{1}{N}\Big[\,Y_t(\phi) - Y_c(\phi)\,\frac{N_t(\phi)}{N_c(\phi)}\Big],$$

the incremental outcomes generated in the top $\phi$, per customer. Random targeting is the
line from $0$ to $Q(1)$. The Qini coefficient is
$(A_{model} - A_{random})/(A_{perfect} - A_{random})$, where $A$ is the area under the curve
and the perfect ranking places treated responders first and control responders last.
Tied scores are one group: curves are evaluated at tie-group boundaries and linearly
interpolated, so a 0/1 rule is evaluated without arbitrary ordering.

**AUUC** (as defined here): $\int_0^1 U(\phi)\,d\phi - \hat\tau/2$ with
$U(\phi) = \phi\,[\bar Y_t(\phi) - \bar Y_c(\phi)]$: the average extra incremental outcome per
customer over all targeting depths, relative to random targeting. Unnormalized.

**Uplift at k**: $\bar Y_t - \bar Y_c$ among the top $k$ fraction.

**Uncertainty.** Bootstrap the evaluation sample (stratified by arm, scores held fixed).
All models share the same resamples, so model-minus-rule differences have paired intervals.
These intervals capture evaluation-sample noise only, not the variability of model fitting
(see Extension C).

## 3. Policy evaluation

A policy $\pi(x) \in [0, 1]$ is the probability of treating a customer. Its incremental
value relative to treating no one is $V(\pi) = E[\pi(X)\,\tau(X)]$. With a known assignment
probability $e$, the inverse-propensity pseudo-outcome

$$\psi = \frac{T Y}{e} - \frac{(1-T) Y}{1-e}, \qquad E[\psi \mid X] = \tau(X),$$

gives the unbiased estimator $\hat V(\pi) = \frac1n \sum_i \pi(X_i)\,\psi_i$, with no outcome model.
The policy must be fixed before the evaluation data are seen, which is why it is computed on
the holdout only. A random 30% policy is $\pi \equiv 0.3$ (its expected value).
Profit $= m \cdot \hat V_{revenue}(\pi) - c \cdot E[\pi(X)]$ with margin $m$ and cost per email $c$.

## 4. Observational estimators

Identification requires unconfoundedness, $(Y(1), Y(0)) \perp T \mid X$, and overlap, $0 < e(x) < 1$.

| Estimator | Formula | SE |
|---|---|---|
| Naive | $\bar Y_1 - \bar Y_0$ | Welch |
| Regression (Lin) | coefficient on $T$ in OLS with $T \times$ centered $X$ | HC2 |
| PS matching | 1-NN with replacement on $\mathrm{logit}\,\hat e$, both directions (ATE) | Abadie-Imbens (2006) |
| IPW (Hajek) | $\frac{\sum T Y/\hat e}{\sum T/\hat e} - \frac{\sum (1-T)Y/(1-\hat e)}{\sum (1-T)/(1-\hat e)}$ | influence function |
| AIPW | $\frac1n\sum \hat\mu_1 - \hat\mu_0 + \frac{T(Y-\hat\mu_1)}{\hat e} - \frac{(1-T)(Y-\hat\mu_0)}{1-\hat e}$, cross-fitted | sd of score / $\sqrt n$ |
| DML (PLR) | $\hat\theta = \sum \tilde Y \tilde T / \sum \tilde T^2$, $\tilde Y = Y - \hat\ell(X)$, $\tilde T = T - \hat e(X)$, cross-fitted | sandwich |

Propensity scores come from a logistic regression (clipped to $[0.01, 0.99]$), outcome
models from LightGBM. AIPW is doubly robust: it is consistent if either $\hat\mu$ or $\hat e$ is
correct, and its error is a product of the two nuisance errors, so flexible ML nuisances
with cross-fitting still give $\sqrt n$ inference.

**What PLR estimates.** The partially linear model assumes $Y = \theta T + g(X) + \varepsilon$.
If effects vary with $X$, the PLR moment converges to
$\theta = E[e(X)(1-e(X))\,\tau(X)] / E[e(X)(1-e(X))]$, an overlap-weighted average effect,
not the ATE. The two coincide only if $\tau(x)$ is constant or uncorrelated with $e(1-e)$.

**Confounded samples.** From the randomized Mens-vs-control pair, keep each treated
customer with probability $p(x) = \sigma(\gamma\,s(x))$ and each control with $1 - p(x)$, where
$s(x) = z(\log(1 + \text{history})) - z(\text{recency})$. Then $P(T=1 \mid X, \text{kept}) = p(X)$, and each
profile is kept with probability $1/2$, so the covariate distribution and the ATE match
the full RCT. The full-RCT difference in means is used as the benchmark; it is an estimate
with its own sampling error (SE ~0.34 pp), not the true effect. Bias, RMSE and coverage are
computed over 100 confounded samples relative to that benchmark.

**Matching standard errors: applicability check.** The Abadie–Imbens (2006) variance
for the ATE with $M = 1$ match, with replacement, is
$\hat V = N^{-2}\sum_i \big[(\hat Y_i(1) - \hat Y_i(0) - \hat\tau)^2 + (K_i^2 + K_i)\,\hat\sigma^2(X_i, T_i)\big]$,
where $K_i$ counts how often unit $i$ is used as a match and $\hat\sigma^2$ is estimated by
matching within arm ($\hat\sigma^2_i = (Y_i - Y_{j(i)})^2/2$, with $j(i)$ the nearest *other*
unit of the same arm, so that tied scores never pair a unit with itself). This is what
`observational.matching` implements. Two caveats: (i) the formula assumes matching on
fixed covariates, while we match on an *estimated* propensity score. Abadie & Imbens
(2016) show that ignoring that estimation step is asymptotically conservative for the
ATE, but that is a large-sample result. (ii) No bias correction is applied (a single
continuous matching variable makes the matching bias small). Extension B checks the SE
empirically against fresh-outcome Monte Carlo draws.

## 5. Extension B: semi-synthetic robustness benchmark

Covariates are resampled from the 64,000 Hillstrom customers. Treatment and outcomes are
simulated from explicit probabilities (`upliftlab/simulation.py`):

$$\mathrm{logit}\,\mu_0(x,u) = -2.6 + 0.35 z_h - 0.25 z_r + 0.5\,\text{mens} + 0.5\,\text{womens} - 0.25\,\text{phone} - 0.2\,\text{multi} + 0.6u,$$
$$\mathrm{logit}\,\mu_1(x,u) = \mathrm{logit}\,\mu_0(x,u) + 0.45 + 0.25 z_h - 0.15 z_r,$$
$$\mathrm{logit}\,e(x,u) = \gamma\,(z_h - z_r) + \eta\,(2\,\text{newbie} - 1) + \rho\,u,$$

with $z_h$ = standardized log past spend, $z_r$ = standardized recency, $U \sim N(0,1)$ never
observed by the estimators. Coefficients are rounded from a logistic fit to the RCT;
the effect heterogeneity is set deliberately stronger so that $\tau(x)$ grows with the
targeting index. Because the potential-outcome probabilities are known, the estimands are
computed exactly over the covariate population (with $U$ integrated out by Monte Carlo):

- $\mathrm{ATE} = E[\mu_1 - \mu_0]$, the target of regression (Lin), matching, IPW and AIPW;
- $\mathrm{OATE} = E[e(1-e)(\mu_1 - \mu_0)] / E[e(1-e)]$, the target of partially linear DML.

Scenarios: (1) confounding $\gamma \in \{0, .25, .5, .75, 1\}$; (2) poor overlap through
selection on `newbie`, which does not affect outcomes, $\eta \in \{0,1,2,3\}$ at $\gamma = 0.5$;
(3) unobserved confounding $\rho \in \{0, .5, 1, 1.5\}$ at $\gamma = 0.5$. Each setting: 200
independent samples of $n = 10{,}000$ with fresh treatments and outcomes. Metrics: bias
(with Monte Carlo SE), RMSE, 95% CI coverage, the ratio of mean reported SE to the Monte
Carlo SD, and the Kish effective sample size of the IPW weights,
$\mathrm{ESS} = (\sum w)^2/\sum w^2$ per arm, reported as a share of $n$.

## 6. Extension A: Bayesian hierarchical subgroup lift

Subgroups $g$ = past-spend tier x purchase channel (19 segments). With control and treated
counts $(n_{0g}, y_{0g}), (n_{1g}, y_{1g})$:

$$y_{0g} \sim \mathrm{Bin}(n_{0g}, \sigma(\alpha_g)),\quad y_{1g} \sim \mathrm{Bin}(n_{1g}, \sigma(\alpha_g + \beta_g)),$$
$$\alpha_g = \mu_\alpha + \sigma_\alpha z_{\alpha g},\quad \beta_g = \mu_\beta + \sigma_\beta z_{\beta g},\quad z \sim N(0, 1),$$
$$\mu_\alpha \sim N(\mathrm{logit}\,0.01, 1),\ \sigma_\alpha \sim N^+(1),\ \mu_\beta \sim N(0, 1),\ \sigma_\beta \sim N^+(0.5).$$

The subgroup lift is reported on the probability scale,
$\tau_g = \sigma(\alpha_g + \beta_g) - \sigma(\alpha_g)$, with posterior mean, 95% equal-tailed
credible interval and $P(\tau_g > 0 \mid \text{data})$. The non-centered parameterization
avoids the funnel geometry when $\sigma_\beta$ is small. Partial pooling: the posterior of
$\beta_g$ is a precision-weighted compromise between the segment's own evidence and
$\mu_\beta$, with $\sigma_\beta$ (learned) setting how strongly segments are pulled together.

Baselines: **no pooling**, the per-segment difference in proportions with an Agresti–Caffo
interval (add one success and one failure per arm, valid with zero counts); **complete
pooling**, the overall difference in proportions assigned to every segment.

Checks: NUTS with 4 chains (R-hat, bulk/tail ESS, divergences); posterior predictive
checks (share of the 38 observed cells inside their 95% predictive intervals; predictive
p-value of the between-segment SD of observed lifts); prior sensitivity (tight, default,
loose $\sigma_\beta$ prior, and all hyperpriors widened).

Semi-synthetic evaluation: the real segment sizes, fixed baseline log-odds $\alpha_g$ from
the smoothed observed rates, and known effects $\beta_g$ redrawn in each of 100
replications under two truths: *exchangeable*, $\beta_g \sim N(0.45, 0.35^2)$ (the model's
assumption), and *outliers*, $\beta_g = 0.2$ except three random segments with
$\beta_g = 1.5$ (a violation that penalizes shrinkage). Metrics: RMSE of $\hat\tau_g$, mean
error, 95% interval coverage and width, by segment size and segment type.

## 7. Criteo: the same framework on advertising data

Randomized assignment $T$ (85% treated), post-randomization exposure $D$ (an ad was
actually shown; $D = 0$ whenever $T = 0$). Analyses: balance (SMD) and a 5-fold
cross-validated LightGBM AUC for predicting $T$ from features, compared against a
permutation null, as randomization checks; intention-to-treat effects $E[Y|T=1] - E[Y|T=0]$;
and the complier average causal effect of exposure under one-sided non-compliance,

$$\mathrm{CACE} = \frac{E[Y \mid T=1] - E[Y \mid T=0]}{P(D = 1 \mid T = 1)},$$

the Wald/IV estimator, valid by randomization plus the exclusion restriction (assignment
affects outcomes only through exposure). The SE uses the delta method on $Y - \widehat{\mathrm{CACE}}\cdot D$.
If the pooled tests had different treatment ratios and features partly reveal the
advertiser, $P(T = 1 \mid X)$ need not be constant in the pooled file. The ITT is therefore
also estimated with covariate adjustment: Lin regression and the cross-fitted AIPW
estimator of Section 4. These would account for differences in advertiser mix between arms
only to the extent that the features capture the advertiser; see the full-dataset
subsection below for why a raw-vs-adjusted gap is not proof of bias. The adjusted CACE point estimate is the ratio of
the AIPW effects on $Y$ and on $D$.
Uplift models use the Hillstrom protocol (70/30 split, 5-fold cross-fitting, holdout once).
With $e = 0.85$, the X-learner uses $e$ as its combining weight, and Qini curves rescale
control outcomes by $N_t/N_c$. The baseline is a response model, $P(Y = 1 \mid x)$.

### Full dataset (13,979,592 rows)

Data processing runs in PySpark (`upliftlab/spark_prep.py`): CSV ingestion with an explicit
schema (malformed rows fail the job), one-pass validation (nulls, non-binary values,
exposed controls), per-arm descriptive statistics and SMDs, a deterministic 70/30 split
(a hash of the row number), and Parquet storage. Models are then trained on one machine
from the Parquet table with the same code as the 2% analysis; Spark does no model training.

Changes forced by scale: no cross-fitted model selection (every model is reported and
compared on the 4.2M-row holdout); Qini intervals from a **Poisson bootstrap**, in which
each row receives an independent Poisson(1) frequency weight, approximating multinomial
resampling for large $n$ while sorting the data only once per score; and the null
distribution of the treatment-prediction AUC from its Mann–Whitney standard error,
$\sqrt{(n_1 + n_0 + 1)/(12\,n_1 n_0)}$.

**What the raw-vs-adjusted gap can and cannot show.** Within each pooled test, assignment
was randomized. In the pooled file, the raw difference in means compares arms whose
advertiser mix differs if treatment ratios differ across tests; covariate adjustment
removes that mix only to the extent that features identify the advertiser. But a gap
between raw and adjusted estimates is not proof of confounding bias: (i) the adjustment
models can be misspecified; (ii) with effects that differ across advertisers, the
estimators weight advertisers differently, so they may target different averages;
(iii) the release was subsampled non-uniformly by an unpublished rule, and if sampling
rates depended on treatment or outcomes, neither estimate equals a population effect.
The analysis therefore reports both, describes the gap, and makes no claim about which
equals the true incrementality.

## 8. Extension C (lightweight): ranking stability

Repeat $B = 20$ random stratified 70/30 splits (split seed = model seed). For each split,
fit each model on the training part and compute its test Qini. Summaries: the
distribution of Qini across splits; how often each model ranks first; mean rank;
**Kendall's W** for $m$ splits ranking $n$ models,
$W = 12 S / (m^2 (n^3 - n))$ with $S = \sum_j (R_j - \bar R)^2$ and $R_j$ the rank sum of
model $j$ (1 = all splits agree perfectly, 0 = no agreement); and **top-30% stability**: for
each pair of splits, the customers in both test sets are ranked by each split's scores,
and the Jaccard overlap $|A \cap B| / |A \cup B|$ of the two top-30% sets is averaged over
pairs. Two independent random 30% selections overlap by $0.3/(2 - 0.3) = 0.18$ in expectation.
