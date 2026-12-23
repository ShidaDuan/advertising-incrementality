# Phase 1 walkthrough: from Hillstrom customers to a difference-in-differences estimate

This is a first-principles guide to Phase 1 of the quasi-experimental extension: the
simulated geographic panel and the baseline DiD. Every number in the toy examples can be
computed by hand, and every code block runs as written (the blocks share one Python
session, in order). Results of the full simulation are in
[quasi_experimental.md](quasi_experimental.md).

Reminder: the markets, weeks and campaign are **simulated**. Only the customer profiles
and the baseline conversion level come from the real Hillstrom data.

Code map:

| Step | Function |
|---|---|
| load and validate Hillstrom | `upliftlab/data.py`: `load`, `validate` |
| customer covariates | `upliftlab/simulation.py`: `population` |
| baseline model, markets, outcomes | `upliftlab/quasi/geo_panel.py`: `calibrate`, `simulate`, `att` |
| DiD estimators and inference | `upliftlab/quasi/did.py` |
| experiment, Monte Carlo | `experiments/geo_did.py`, `experiments/geo_did_audit.py` |

## 0. The toy panel used throughout

Two treated markets (A, B) and two control markets (C, D), observed for four weeks; the
campaign starts in week 3. Values are conversions per 10,000 customers per week.

| market | group | week 1 | week 2 | week 3 | week 4 | pre mean | post mean | change Δ |
|---|---|---|---|---|---|---|---|---|
| A | treated | 30 | 32 | 40 | 42 | 31 | 41 | 10 |
| B | treated | 26 | 28 | 35 | 37 | 27 | 36 | 9 |
| C | control | 20 | 22 | 23 | 25 | 21 | 24 | 3 |
| D | control | 24 | 26 | 26 | 28 | 25 | 27 | 2 |

```python
import numpy as np
import pandas as pd
from upliftlab.quasi import did

values = {"A": [30, 32, 40, 42], "B": [26, 28, 35, 37],
          "C": [20, 22, 23, 25], "D": [24, 26, 26, 28]}
rows = []
for g, (name, v) in enumerate(values.items()):
    for w in range(4):
        treated, post = int(name in "AB"), int(w >= 2)
        rows.append({"geo_id": g, "week": w + 1, "treated": treated, "post": post,
                     "treatment": treated * post, "treatment_start": 3,
                     "conversion_rate": float(v[w])})
toy = pd.DataFrame(rows)
print(did.collapse(toy))          # pre, post, delta per market: deltas 10, 9, 3, 2
```

The same panel is a unit test: `tests/test_did.py::test_walkthrough_toy_panel_numbers`.

---

## 1. Loading Hillstrom and building customer covariates

**Intuition.** Markets in the simulation are made of real customer profiles, so the first
step is a clean customer table with features that exist *before* any campaign.

**Math.** For customer i: zh_i = standardized log(1 + past-year spend), zr_i =
standardized months since last purchase, z = (x − mean)/SD over all 64,000 customers;
plus 0/1 indicators for men's / women's merchandise and phone / multichannel buyers.

**Code.** `data.load()` downloads the CSV once, checks columns, arm labels and value
ranges (`data.validate`), and adds an `arm` column. `simulation.population(df)` builds the
covariates.

```python
history = np.array([0.0, 50.0, 500.0, 3000.0])
lh = np.log1p(history)                 # log compresses the long right tail of spend
zh = (lh - lh.mean()) / lh.std()
print(np.round(zh, 2))                 # [-1.52 -0.2   0.56  1.16]
```

**Advertising example.** Using only pre-campaign features (past spend, recency) mirrors
how an advertiser describes a market before launch: they are fixed when the campaign is
planned and cannot be affected by it.

**Interview questions.**
- *Why log-transform spend?* Spend is heavily right-skewed; on the log scale a few big
  spenders do not dominate a linear index.
- *Why standardize?* So coefficients and the composition tilt are on comparable scales
  (one SD), and so "engagement index" s = zh − zr weights both equally.
- *Why insist on pre-treatment covariates?* A covariate affected by the treatment can
  absorb part of the effect or create bias (a "bad control").

## 2. Calibrating the baseline with a logistic regression

**Intuition.** We want realistic conversion rates for each customer profile *without* any
campaign. Hillstrom's control arm (customers who received no e-mail) gives exactly that.

**Math.** logit P(conversion_i = 1) = β₀ + β₁ zh_i + β₂ zr_i + β₃ mens_i + β₄ womens_i +
β₅ phone_i + β₆ multi_i, fit by maximum likelihood, unpenalized, on the 21,306 control
customers (122 conversions). The fitted log-odds l_i = x_i'β̂ are computed for all 64,000
profiles. A useful property: with an intercept, the MLE score equation for β₀ is
Σ(y_i − p̂_i) = 0, so the mean prediction equals the observed rate (0.573%) exactly.

**Code.** `geo_panel.calibrate(df)`; diagnostics in `experiments/geo_did_audit.py`
(`logit_model`).

```python
import statsmodels.api as sm
rng = np.random.default_rng(0)
x = rng.normal(size=20_000)
y = (rng.random(20_000) < 1 / (1 + np.exp(-(-5.2 + 0.4 * x)))).astype(float)
fit = sm.Logit(y, sm.add_constant(x)).fit(disp=0)
print(round(fit.predict().mean(), 6) == round(y.mean(), 6))   # True: mean prediction = observed rate
```

**Facts from the audit.** 20 events per parameter; AUC 0.60 out of fold (weak ranking);
only recency is clearly non-zero. Enough to set a realistic level and spread of rates
across markets, not enough to target individual customers.

**Advertising example.** Calibrating a simulator to a real control group is how
measurement teams build synthetic test beds: realistic baselines, known truth.

**Interview questions.**
- *Why fit on the control arm only?* The treated arms contain the e-mail effect; using
  them would leak a campaign effect into the "no campaign" baseline.
- *Is 122 events enough?* For 6 covariates (about 20 events each) the fit is stable
  enough for a level and a spread; individual coefficients remain imprecise.
- *What does AUC 0.60 mean here?* The model ranks customers only slightly better than
  chance, so differences between markets come mostly from recency and spend.

## 3. Building geographic markets

**Intuition.** Real markets differ in customer mix. Each simulated market draws 2,000
customer profiles, tilted toward more or less engaged customers.

**Math.** Market g has tilt a_g ~ N(0, 0.5²); profile i is drawn with probability
w_i ∝ exp(a_g s_i), **with replacement**. Then
b_g = mean_i ½σ(l_i) (weekly baseline) and τ_g = mean_i ½[σ(l_i + 0.10) − σ(l_i)].

**Code.** `geo_panel.simulate`, steps 1–2; replayed in `geo_did_audit.composition`.

```python
s = np.array([-1.0, 0.0, 1.0])               # three customer profiles
for a in (-0.5, 0.0, 0.5):
    w = np.exp(a * s); w /= w.sum()
    print(a, np.round(w, 3))                 # positive tilt favours engaged profiles
```

**Facts from the audit.** 97–99% of draws in a market are distinct; 39% of the profiles
used appear in more than one market. The 2,000 draws are a composition template; the
market's population N_g (median 50,000) is a separate number.

**Advertising example.** DMAs (TV markets) differ in demographics; a campaign measured in
affluent markets may not transfer to others.

**Interview questions.**
- *Why with replacement?* It is the natural way to sample from a weighted distribution;
  duplicates are harmless because profiles only set b_g and τ_g, not individual outcomes.
- *Does overlap across markets create dependence?* Slightly correlated compositions, but
  each b_g is a fixed market characteristic for the analysis, so DiD is unaffected.

## 4. The complete data-generating process

**Intuition.** Expected conversion rate = market level + things that move every market
together + a persistent market-specific wobble (+ the campaign effect when it is running).

**Math.**

    Y_gt(0) = b_g + α_g + λ_t + e_gt,       Y_gt(1) = Y_gt(0) + τ_g
    α_g = b_g (e^{a'_g} − 1),  a'_g ~ N(0, 0.15²)
    λ_t = m [0.10 (t−1)/51 + 0.10 sin(2πt/52) + w_t],  w_t ~ N(0, 0.03²)
    e_gt = 0.5 e_g,t−1 + ν_gt       (AR(1), stationary SD 0.05 m)
    observed: Y_gt = Y_gt(0) + D_gt τ_g, then binomial noise

Y(0) and Y(1) are **expected** rates given the drawn markets and shocks; realized rates add
binomial noise. Time effects λ_t are added on the rate scale, so parallel trends holds
exactly for rates. α_g is multiplicative so market levels stay positive.

**Code.** `geo_panel.simulate`, step 3; ground truth columns `true_y0`, `true_y1`,
`true_treatment_effect`.

```python
b, alpha = np.array([30.0, 25.0]), np.array([1.0, -1.0])      # two markets, per 10,000
lam = np.array([0.0, 1.0, -0.5, 2.0])                          # common time effect
e = np.array([[0.2, 0.1, 0.0, -0.1], [0.0, -0.2, 0.1, 0.0]])   # market shocks
y0 = (b + alpha)[:, None] + lam[None, :] + e
print(y0)                     # each row: level + same time path + own wobble
```

**Advertising example.** λ_t is seasonality and national news; e_gt is a local heat wave or
store closure that lasts a few weeks.

**Interview questions.**
- *Expected vs realized outcome?* Expected = probability of converting given everything
  that happened; realized = what the finite population actually did (binomial draw).
- *Why make parallel trends hold exactly?* To validate the estimators against a known truth
  first; Phase 2 then breaks it on purpose.

## 5. AR(1) market shocks and serial correlation

**Intuition.** A market that is unusually strong this week is likely to be strong next
week too. Weekly observations of one market are therefore not independent.

**Math.** e_t = ρ e_{t−1} + ν_t, ν_t ~ N(0, σ²(1 − ρ²)) keeps Var(e_t) = σ² for all t;
Corr(e_t, e_{t−k}) = ρ^k. For the mean of n consecutive weeks,
Var(ē) = (σ²/n) [1 + 2 Σ_{k=1}^{n−1} (1 − k/n) ρ^k], larger than the iid value σ²/n.
With ρ = 0.5 and n = 20 the factor is ≈ 2.8.

**Code.** `geo_panel.simulate` (noise loop).

```python
rho, n = 0.5, 20
factor = 1 + 2 * sum((1 - k / n) * rho ** k for k in range(1, n))
print(round(factor, 2))       # 2.8: a 20-week mean is ~2.8x noisier (in variance) than iid
```

**Advertising example.** Weekly sales in a DMA are autocorrelated (weather, local
promotions, distribution changes); treating 52 weeks as 52 independent observations
overstates the information in the data.

**Interview questions.**
- *Why does serial correlation break iid standard errors?* iid SEs assume each week adds
  new information; correlated weeks add less, so iid SEs are too small (in Phase 1 they
  were 15–21% too small and the false-positive rate was 10.8% instead of 5%).
- *How do you fix it?* Cluster by market, or collapse to one number per market (§12–13).

## 6. Binomial outcome generation

**Intuition.** Given an expected rate p and N eligible customers, the number of converters
is random: each customer converts or not.

**Math.** count ~ Binomial(N, p); E[count/N] = p; SD(count/N) = √(p(1 − p)/N).
With p = 0.003, N = 50,000: SD = 0.000245 = 2.4 per 10,000, comparable to the effect
(≈ 3.4 per 10,000), so a single market-week is very noisy.

**Code.** `geo_panel.simulate`, step 5: `rng.binomial(population, rate)`.

```python
p, N = 0.003, 50_000
print(round(np.sqrt(p * (1 - p) / N) * 1e4, 2))     # 2.45 per 10,000
counts = np.random.default_rng(1).binomial(N, p, size=100_000)
print(round((counts / N).std() * 1e4, 2))           # ~2.45 by simulation
```

Simplification: the market's average rate is used, ignoring within-market heterogeneity
(the exact distribution would be Poisson-binomial, slightly less variable).

**Advertising example.** Conversions in small markets are noisy, which is why geo tests
pool many weeks and markets.

**Interview questions.**
- *Why not add normal noise?* Binomial noise is bounded, has the right mean–variance
  relationship, and gives integer counts.
- *How does market size affect precision?* SD falls with √N; small markets contribute
  noisier changes.

## 7. Treatment assignment and parallel trends

**Intuition.** The business picks markets it likes (high eligibility). That creates
*level* differences between treated and control markets, which DiD tolerates, but not
*trend* differences, which it does not.

**Math.** Eligibility E_g = σ(z(b_g) + N(0, 1)). Ten markets are drawn without
replacement with probability ∝ exp(logit E_g), implemented as "Gumbel top-k": add an
independent Gumbel draw to each score and take the 10 largest.
Parallel trends: E[Y(0)_post − Y(0)_pre | treated] = E[Y(0)_post − Y(0)_pre | control].

**Code.** `geo_panel.simulate`, step 4.

```python
score = np.log(np.array([1.0, 2.0, 7.0]))            # selection weights 1 : 2 : 7
g = np.random.default_rng(2)
first = [np.argmax(score + g.gumbel(size=3)) for _ in range(100_000)]
print(np.round(np.bincount(first) / len(first), 2))  # ~[0.1 0.2 0.7]
```

**Advertising example.** A brand launches TV in its strongest regions. Those regions sell
more anyway (level difference); the question is whether they would also have *grown*
differently without TV.

**Interview questions.**
- *Does selecting high-converting markets bias DiD?* Not by itself: level differences
  cancel. It does if the selection is related to future trends.
- *Can parallel trends be tested?* Not after launch (treated Y(0) is unobserved then).
  Pre-launch trends are indirect evidence (Phase 2).

## 8. The true ATT

**Intuition.** The effect of the campaign where and when it ran, computed from the known
potential outcomes.

**Math.** Equal weights: ATT = mean over treated post-launch cells of Y(1) − Y(0) = mean of
τ_g over treated markets. Population weights: ATT_pop = Σ N_g τ_g / Σ N_g (= incremental
conversions / exposed customers).

**Code.** `geo_panel.att(panel, truth)`.

```python
tau = np.array([2.0, 4.0])            # effects of two treated markets, per 10,000
N = np.array([10_000, 30_000])
print(tau.mean(), (N * tau).sum() / N.sum())   # 3.0 (equal) vs 3.5 (population)
```

**Advertising example.** "Average lift per market" (equal) vs "total incremental
conversions per exposed customer" (population). Budget decisions usually need the second.

**Interview questions.**
- *Which ATT does unweighted DiD estimate?* The equal-weight one; weight by population to
  get the second.
- *Why is the ATT not the ATE?* Treated markets were chosen; their effects can differ from
  the average market's (here 3.39 vs 3.03, because effects scale with baseline rates).

## 9. Before–after and treated-vs-control comparisons

**Intuition.** Each naive comparison removes one problem and keeps the other.

**Math.** Before–after: Ȳ_T,post − Ȳ_T,pre = ATT + (time change in Y(0)).
Post-period comparison: Ȳ_T,post − Ȳ_C,post = ATT + (level gap in Y(0)).

**Toy.** Cell means: treated 29 → 38.5, control 23 → 25.5. Before–after = 9.5;
post-period comparison = 38.5 − 25.5 = 13.

```python
print(did.cell_means(toy))
print(did.naive_and_did(toy))   # before_after 9.5, treated_vs_control_post 13.0, did_2x2 7.0
```

**Advertising example.** "Sales rose 20% after the TV flight" (before–after) ignores
seasonality; "TV markets sell 30% more" (cross-section) ignores that TV went to strong
markets.

**Interview questions.**
- *Why is before–after biased?* Anything else that changed over time (season, trend,
  competition) is attributed to the campaign.
- *Why is a cross-sectional comparison biased?* Treated and control markets differ for
  reasons unrelated to the campaign.

## 10. The classical 2×2 DiD

**Math.** DiD = (Ȳ_T,post − Ȳ_T,pre) − (Ȳ_C,post − Ȳ_C,pre). Substituting the two
decompositions above: the level gap cancels within each group's change, and the common
time change cancels between groups, leaving ATT + (difference in Y(0) trends), which is
zero under parallel trends.

**Toy.** (38.5 − 29) − (25.5 − 23) = 9.5 − 2.5 = **7**.

**Advertising example.** Control markets rose 2.5 per 10,000 without TV; treated markets
rose 9.5; the extra 7 is attributed to TV.

**Interview questions.**
- *What does DiD remove?* Time-invariant group differences and shocks common to both
  groups.
- *What doesn't it remove?* Anything that changes differently over time in the two groups
  (Phase 2: differential trends, concurrent local events, spillover).

## 11. Interaction regression and two-way fixed effects

**Math.**

    Y_gt = α + β Treated_g + γ Post_t + δ Treated_g·Post_t + ε_gt
    Y_gt = α_g + λ_t + τ D_gt + ε_gt

Cell means: control pre α, control post α + γ, treated pre α + β, treated post
α + β + γ + δ, so δ is the 2×2 DiD. In TWFE, market dummies absorb Treated and week dummies
absorb Post; with one launch date and a balanced panel, τ = δ exactly.

**Toy.** α = 23, β = 29 − 23 = 6, γ = 25.5 − 23 = 2.5, δ = 7.

```python
import statsmodels.formula.api as smf
fit = smf.ols("conversion_rate ~ treated + post + treated:post", data=toy).fit()
print(fit.params.round(6).to_dict())   # Intercept 23, treated 6, post 2.5, treated:post 7
print(round(did.twfe(toy)["estimate"], 6))   # 7.0
```

**Code.** `did.interaction_regression`, `did.twfe`.

**Advertising example.** The TWFE form generalizes to many markets and weeks and is what
most geo-experiment readouts report.

**Interview questions.**
- *Why are they identical here?* Common timing and a balanced panel make TWFE a 2×2
  comparison of group means.
- *When do they differ?* With staggered launches and changing effects, TWFE uses
  already-treated markets as controls and no longer averages effects in a simple way.

## 12. Market-level Welch inference

**Intuition.** Collapse each market to one number, its change Δ_g, then compare two groups
of numbers. Serial correlation within a market can no longer mislead the SE.

**Math.** τ̂ = mean(Δ_T) − mean(Δ_C); SE = √(s²_T/n_T + s²_C/n_C);
Welch–Satterthwaite df = (v_T + v_C)² / (v_T²/(n_T − 1) + v_C²/(n_C − 1)) with v = s²/n.

**Toy.** Δ_T = (10, 9): mean 9.5, s² = 0.5; Δ_C = (3, 2): mean 2.5, s² = 0.5.
SE = √(0.25 + 0.25) = 0.707; df = 0.25/(0.0625 + 0.0625) = 2; t = 7/0.707 = 9.9;
95% CI = 7 ± 4.303 × 0.707 = [3.96, 10.04].

```python
print(did.did_market_level(toy))   # estimate 7.0, se 0.7071, df 2.0, ci [3.96, 10.04]
```

**Code.** `did.collapse`, `did.did_market_level`.

**Heterogeneous effects.** Treated Δ_g contains τ_g, so the Welch variance includes how
much effects differ across treated markets. For the ATT of these specific markets that
part is not sampling error and the interval is conservative (Phase 1 coverage 0.966; 1.000
with strongly varying effects in Phase 2); for the average effect of the process that
selects markets it is appropriate.

**Advertising example.** "Treated markets grew 9.5, controls 2.5, and markets within each
group agree closely": a two-sample comparison anyone can check in a spreadsheet.

**Interview questions.**
- *Why collapse to markets?* The market is the unit of assignment; one number per market
  handles any within-market correlation.
- *Effective sample size?* The number of markets (30 here), not market-weeks (1,560).

## 13. Cluster-robust standard errors

**Math.** For OLS β̂ = (X'X)⁻¹X'y with residuals u, the clustered (CR1) covariance is

    V = (X'X)⁻¹ [Σ_g X_g' u_g u_g' X_g] (X'X)⁻¹ × G/(G − 1) × (N − 1)/(N − K)

It allows any correlation within a market and assumes independence between markets.
statsmodels uses t with G − 1 df when `use_t=True`.

**Toy.** The four SEs for the same estimate (7) differ:

| Method | SE |
|---|---|
| market-level Welch | 0.707 |
| interaction regression, CR1 | 0.645 |
| TWFE, CR1 | 0.791 |
| TWFE, iid | 0.354 |

With only 4 clusters none of these is reliable; they differ through the small-sample
factor (K counts all dummies in TWFE) and through what the residuals contain. With 30
markets they agree closely (TWFE clustered / Welch = 0.999 on average).

```python
X = np.column_stack([np.ones(16), toy.treated, toy.post, toy.treated * toy.post])
yv = toy.conversion_rate.to_numpy()
XtX_inv = np.linalg.inv(X.T @ X)
u = yv - X @ (XtX_inv @ X.T @ yv)
meat = sum(np.outer(X[toy.geo_id == g].T @ u[toy.geo_id == g],
                    X[toy.geo_id == g].T @ u[toy.geo_id == g]) for g in range(4))
G, N, K = 4, 16, 4
V = XtX_inv @ meat @ XtX_inv * G / (G - 1) * (N - 1) / (N - K)
print(round(np.sqrt(V[3, 3]), 3), round(did.interaction_regression(toy)["se"], 3))   # 0.645 0.645
```

**Advertising example.** A geo test with 10 regions measured daily has 10 independent
units, not 900 region-days; clustered SEs reflect that.

**Interview questions.**
- *What does clustering assume?* Independence across clusters, arbitrary dependence
  within; the asymptotics are in the number of clusters.
- *How many clusters are enough?* Rules of thumb say 30–50; with fewer, use t with G − 1
  df, collapse to cluster level, or a wild cluster bootstrap.

## 14. Wild cluster bootstrap

**Intuition.** Ask how large |t| would be if the true effect were zero, by randomly
flipping the sign of each market's residual (keeping each market intact) and recomputing.

**Math.** Restricted model under H₀: τ = τ₀: Δ_g = a + τ₀ Treated_g + u_g. Fit â, get
residuals û_g. Bootstrap: Δ*_g = â + τ₀ Treated_g + v_g û_g, v_g = ±1 with probability ½;
recompute t*; p = share of |t*| ≥ |t|. A 95% interval is the set of τ₀ not rejected, so
its coverage equals one minus the rejection rate of H₀: τ = true ATT.

**Toy: all 16 sign patterns.** With 4 markets there are only 2⁴ = 16 bootstrap samples.

```python
import itertools
c = did.collapse(toy)
d, tr = c["delta"].to_numpy(), c["treated"].to_numpy()
est, se, _ = did._welch(d, tr)
resid = d - d.mean()
t_star = [np.divide(*did._welch(d.mean() + np.array(v) * resid, tr)[:2])
          for v in itertools.product([-1, 1], repeat=4)]
print(round(est / se, 2), np.mean(np.abs(t_star) >= abs(est / se) - 1e-9))   # 9.9 0.125
```

Two of the 16 patterns (no flips, and all flips) reproduce |t| = 9.9, so p = 2/16 = 0.125
whatever the effect size: with 4 markets the bootstrap can never reject at 5%. That is
an honest statement about how little 4 markets can tell you, which a t-test with 2 df
(p = 0.010) hides.

**Code.** `did.wild_bootstrap_p(panel, n_boot, seed, null)`. With 30 markets
(audit): coverage 0.960, false-positive rate 0.050.

**Advertising example.** Regional tests with 6–10 regions are common; the wild bootstrap
keeps inference honest there.

**Interview questions.**
- *Why impose the null?* It gives better size control with few clusters than bootstrapping
  around the unrestricted fit.
- *Why Rademacher weights?* They preserve each market's residual magnitude and are the
  standard choice; with very few clusters, Webb's 6-point weights give more distinct
  patterns.

## 15. Monte Carlo: bias, RMSE, coverage, false positives

**Intuition.** Simulate many panels with known truth, apply the estimator to each, and
summarize its errors.

**Math.** For replications r = 1..R with estimate τ̂_r and truth τ_r:
bias = mean(τ̂_r − τ_r), with MC SE = SD(τ̂_r − τ_r)/√R;
RMSE = √mean((τ̂_r − τ_r)²) = √(bias² + variance);
coverage = share of intervals containing τ_r (MC SE √(c(1 − c)/R));
false-positive rate = share of p < 0.05 when the true effect is zero.
A mean error of +0.04 with MC SE 0.02 is *Monte Carlo error unless shown otherwise*: the
average error equals the true bias plus MC error. Re-using the same seeds across scenarios
(common random numbers) does not bias any scenario; it correlates their MC errors, which
makes between-scenario comparisons precise but means the same deviation in two scenarios is
one piece of evidence, not two.

**Code.** `experiments/geo_did.py` (`summarize`, `rejection_rate`).

```python
def mini_panel(seed, effect):
    """30 markets, 10 weeks, launch week 6, AR-free noise, known effect."""
    r = np.random.default_rng(seed)
    level = r.normal(30, 3, 30)
    rows = []
    for g in range(30):
        tr = int(g < 10)
        for w in range(1, 11):
            post = int(w >= 6)
            y = level[g] + 0.5 * w + effect * tr * post + r.normal(0, 2)
            rows.append({"geo_id": g, "week": w, "treated": tr, "post": post,
                         "treatment": tr * post, "conversion_rate": y})
    return pd.DataFrame(rows)

res = [did.did_market_level(mini_panel(s, 0.0)) for s in range(300)]
err = np.array([r["estimate"] for r in res])
print("bias", round(err.mean(), 3), "MC SE", round(err.std(ddof=1) / np.sqrt(300), 3),
      "false-positive rate", np.mean([r["p_value"] < 0.05 for r in res]))
```

**Advertising example.** Before trusting a geo-test methodology, measurement teams run it
on simulated or historical "A/A" periods with no campaign and check the false-positive
rate.

**Interview questions.**
- *How many replications?* Enough that MC SE is small relative to the effects of interest;
  for a coverage near 95%, 500 replications give MC SE ≈ 1 percentage point.
- *How do you tell bias from MC noise?* Compare to the MC SE, replicate with fresh seeds,
  and use theory (is the estimator unbiased by construction?).
- *Why report coverage as well as bias?* An unbiased estimator with wrong SEs still leads
  to wrong decisions (iid SEs: unbiased point estimate, 10.8% false positives).
