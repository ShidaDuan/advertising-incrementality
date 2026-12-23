# Robust Uplift Modeling & Causal Inference for Marketing and Advertising Measurement

Statistical inference, out-of-sample validation, Bayesian modeling and uncertainty
quantification, carried from quantitative finance to marketing measurement. The project
reads out a randomized email experiment, estimates who a treatment persuades, values
targeting policies with the experiment itself, tests when observational estimators recover
a randomized answer, and applies the same framework to 14 million users of an advertising
incrementality dataset.

Detailed tables: [docs/results.md](docs/results.md) · Mathematics: [docs/methodology.md](docs/methodology.md)

## Key findings

1. **Both emails worked; targeting them is hard to justify statistically.** On 64,000
   randomized customers, the Mens email raised conversion by +0.68 pp (+119%) and the Womens
   email by +0.31 pp (+54%) (Holm-adjusted p < 0.001). On an untouched holdout, no ML uplift
   model (S/T/X-learner, causal forest) was distinguishable from random targeting on
   conversion, and none beat the one-line rule "email past buyers of that category".
2. **Model rankings from one split are unreliable.** Across 20 random splits on Hillstrom,
   the split-to-split SD of the Qini is about 0.05: half the mean for the Womens email and
   larger than the mean for the Mens email. Model rankings barely agree (Kendall's W = 0.40
   Womens, 0.07 Mens).
3. **Observational estimators recover the randomized answer only when confounders are
   measured.** With selection built into RCT data, the naive comparison is +57% biased while
   IPW and AIPW land within 2% of the RCT estimate at nominal coverage. In a semi-synthetic
   benchmark with known truth, a moderate unobserved confounder (ρ = 0.5) biases every
   adjusted estimator by +46% to +50%.
4. **Partially linear Double ML estimates a different quantity.** It is unbiased for the
   overlap-weighted ATE in every identified setting but up to 12% off the ATE when effects
   are heterogeneous: an estimand difference, not an estimation failure.
5. **Bayesian partial pooling helps sparse segments, at a known cost.** For 19 customer
   segments with 0–36 conversions per cell, a hierarchical logistic model (PyMC) cut RMSE by
   33–54% versus per-segment estimates in simulations with known effects, but shrank genuine
   outlier segments (bias −0.82 pp, 84% coverage); segment-level "probability of lift" is
   prior-sensitive.
6. **On Criteo (14M users), treatment is slightly predictable from features** in the pooled
   file (AUC 0.5105, z = 49). The raw visit ITT (+1.03 pp) is 39% larger than the
   AIPW-adjusted estimate (+0.74 pp). Because the release pools tests and was subsampled
   non-uniformly by an unpublished rule, **neither number is claimed to be the true campaign
   effect** and the gap is not attributed to a specific cause.
7. **Uplift models beat a response-model baseline on visits but not on conversions** at full
   scale (X-learner minus response Qini [+0.003, +0.010]); the 2% sample could not detect the
   difference.

| | |
|---|---|
| ![DML estimand and ESS](results/figures/robustness_estimand_ess.png) | ![Bayesian shrinkage](results/figures/bayes_shrinkage_womens.png) |
| Known-truth benchmark: DML-PLR is unbiased for the overlap-weighted ATE, not the ATE; IPW effective sample size falls as confounding and overlap worsen. | Womens email: per-segment lift (grey) vs hierarchical posterior (blue); small segments shrink most. |
| ![Criteo full-data Qini](results/figures/criteo_full_qini_visit.png) | ![Ranking stability](results/figures/stability.png) |
| Criteo, 4.2M-user holdout: uplift models gain over the response model at the top of the ranking. | Test-set Qini over 20 random splits: wide on Hillstrom, tight on Criteo. |

## What is analyzed

| Analysis | Data | Methods | Details |
|---|---|---|---|
| A/B readout | Hillstrom | SRM, SMD balance, Welch and bootstrap CIs, Holm, power, CUPED, Lin adjustment | [§1](docs/results.md#1-ab-test) |
| Uplift modeling | Hillstrom | S/T/X-learner, causal forest, business rule; cross-fitting + untouched holdout; Qini, AUUC, uplift@k | [§2](docs/results.md#2-uplift-models-conversion) |
| Targeting policy | Hillstrom | Inverse-propensity policy value with known assignment probability; stated economic assumptions | [§3](docs/results.md#3-targeting-policies-holdout-per-10000-customers) |
| Observational benchmark | Hillstrom with induced selection | Naive, Lin regression, PS matching (Abadie–Imbens SE), IPW, AIPW, DML | [§4](docs/results.md#4-observational-benchmark-mens-email--visit) |
| Robustness (Ext. B) | Semi-synthetic, known estimands | Confounding strength, poor overlap, unobserved confounding; bias, RMSE, coverage, ESS | [§5](docs/results.md#5-extension-b-causal-robustness-with-known-truth) |
| Subgroup lift (Ext. A) | Hillstrom + semi-synthetic | Hierarchical logistic model (PyMC), pooling baselines, diagnostics, PPC, prior sensitivity | [§6](docs/results.md#6-extension-a-bayesian-hierarchical-subgroup-lift) |
| Advertising incrementality | Criteo, 2% sample and all 14M rows | Randomization diagnostics, raw / Lin / AIPW ITT, CACE of exposure, uplift vs response model | [§7](docs/results.md#7-criteo-advertising-incrementality-from-a-2-sample-to-all-14m-users) |
| Scaling | Criteo | PySpark data processing; single-node training benchmarks | [§8](docs/results.md#8-scaling-spark-data-processing-vs-single-node-model-training) |
| Stability (Ext. C) | Hillstrom, Criteo 2% | 20 random splits: Qini spread, Kendall's W, top-30% overlap | [§9](docs/results.md#9-extension-c-lightweight-how-stable-are-model-rankings) |
| Geo-experiment DiD (v1.1, Phases 1–2) | **Simulated** markets × weeks built on real Hillstrom customers | 2×2 DiD, interaction and two-way FE, geo-clustered SEs, wild cluster bootstrap; event study, Hotelling pre-trend test, placebo dates; 8 one-change robustness scenarios | [quasi_experimental.md](docs/quasi_experimental.md), [walkthrough](docs/phase1_walkthrough.md) |

## Data processing vs model training

**PySpark is used for data processing only**: schema-enforced ingestion of the 14M-row CSV,
validation, descriptive statistics, treatment-balance diagnostics, a deterministic split, and
Parquet storage (`upliftlab/spark_prep.py`). **All models are trained on a single machine**
(LightGBM, statsmodels, PyMC) from the Parquet output. No distributed training is performed.

On one laptop (Spark local mode, 12 cores, 24 GB): ingesting the gzip CSV into Parquet took
43 s (gzip is not splittable, so this step is single-task); afterwards a full
read-validate-describe-write pass took 11 s on 12 cores vs 25 s on 1 core. Single-node
training scaled about linearly (an uplift model on 9.8M rows: 17–37 s; a 5-fold
cross-fitted AIPW on 14M rows: about 230 s) with peak memory of 8.3 GB. See
[§8](docs/results.md#8-scaling-spark-data-processing-vs-single-node-model-training).

## Reproduce

Requirements: Python ≥ 3.12, and Java 17 for the Spark step only.

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest

.venv/bin/python -m experiments.ab_test          # ~15 s   (downloads Hillstrom, 4 MB)
.venv/bin/python -m experiments.uplift           # ~1.5 min
.venv/bin/python -m experiments.policy           # seconds (needs uplift output)
.venv/bin/python -m experiments.observational    # ~1 min
.venv/bin/python -m experiments.robustness       # ~6 min
.venv/bin/python -m experiments.bayes_subgroups  # ~4 min
.venv/bin/python -m experiments.criteo           # ~3.5 min (downloads Criteo, 311 MB)
.venv/bin/python -m experiments.stability        # ~2.5 min
.venv/bin/python -m experiments.criteo_spark     # ~3 min, needs Java 17
.venv/bin/python -m experiments.criteo_full      # 15-21 min, peak 8-10 GB RAM
.venv/bin/python -m experiments.scaling_plot
.venv/bin/python -m experiments.geo_did          # ~20 s (simulated geo panel, DiD)
.venv/bin/python -m experiments.geo_did_audit    # ~1 min
.venv/bin/python -m experiments.geo_did_scenarios  # ~35 s
```

Runtimes are for a 12-core Apple M4 Pro. All randomness is seeded; downloads are verified by
SHA-256.

**Clean-room check.** A fresh clone was installed with `pip install -r requirements.txt` into
a new native arm64 Python 3.12 environment (which resolved pandas 3.1.2) and every test and
experiment was rerun. All tests passed. The A/B, observational, Criteo (2% and full 14M) and
all LightGBM-based results reproduced to within a relative 1e-10; Extension B to within
0.07%. Results that depend on EconML's causal forest or on MCMC differ only in the last
reported digit across platforms (e.g. a holdout Qini of 0.067 vs 0.066; max R-hat 1.004 vs
1.007); no conclusion changes. Timings and memory peaks are machine-dependent.

**Platform notes**

- **macOS needs an OpenMP runtime for LightGBM** (`Library not loaded: @rpath/libomp.dylib`
  otherwise): `brew install libomp`, or point `DYLD_LIBRARY_PATH` at the `lib/` folder of a
  conda-forge `llvm-openmp` package. Anaconda-based environments already include it; Linux
  wheels bundle it.
- **Java for Spark:** set `JAVA_HOME` to a JDK 17, or unpack one into `~/.local/jdk-17*`,
  which `spark_prep.session()` finds automatically. On Apple Silicon a Temurin 17 aarch64
  build works; Spark is needed only for `criteo_spark`.
- **pyarrow ≥ 21** is required to read Parquet written by Spark 4.x (older pyarrow fails
  with "Repetition level histogram size mismatch").
- **Intel (x86_64) Python on Apple Silicon** (e.g. an Intel Anaconda under Rosetta): pip
  cannot build `llvmlite`, which `econml` needs through `numba`/`shap`. Workaround used during
  development: create the venv with `--system-site-packages` to reuse the base
  environment's compiled `numba`, and keep `numpy < 2.2` for that `numba` version. A native
  arm64 or Linux Python needs no workaround.
- On Apple Silicon, NumPy with Accelerate can emit spurious `RuntimeWarning`s ("overflow
  encountered in matmul") inside scikit-learn; results are unaffected.
- Results were produced with numpy 2.1.3, pandas 2.2.3, scipy 1.18.1, statsmodels 0.15.0,
  scikit-learn 1.9.1, lightgbm 4.7.0, econml 0.17.1, pymc 6.4.0, pyspark 4.3.0.

## Data and licenses

This repository mixes three kinds of material under different terms.

| Material | Terms |
|---|---|
| Original source code and documentation (`upliftlab/`, `experiments/`, `tests/`, `docs/`, this README) | [MIT License](LICENSE) |
| Third-party datasets (Hillstrom, Criteo) | Their owners' terms (below); **not redistributed** here, downloaded at run time |
| Derived research outputs (`results/`) | Aggregate statistics and figures computed from those datasets; they remain subject to the dataset terms below and are **not** covered by the MIT License |

- **Hillstrom MineThatData E-Mail Analytics (2008)**, by Kevin Hillstrom,
  [blog post](https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html).
  No license is stated. The file is not redistributed; Hillstrom-derived outputs
  (`results/ab_test.json`, `uplift.json`, `policy.json`, `observational.json`,
  `bayes_subgroups.json`, `robustness*`, `quasi_*` (simulated panels calibrated to the
  control arm), the Hillstrom panels of `stability.*`, and the
  corresponding figures) are shared as aggregate research results with attribution.
- **Criteo Uplift Prediction Dataset v2.1**, [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/),
  from [Criteo AI Lab](https://ailab.criteo.com/criteo-uplift-prediction-dataset/). Please
  cite: E. Diemert, A. Betlei, C. Renaudin, M.-R. Amini, *A Large Scale Benchmark for Uplift
  Modeling*, AdKDD & TargetAd Workshop, KDD 2018. The data are not redistributed. Results
  derived from it (`results/criteo*.json`, `results/figures/criteo*.png`, the Criteo panels
  of `stability.*`, and the Criteo numbers quoted in the docs) are aggregate statistics
  shared for non-commercial use under CC BY-NC-SA 4.0.
- **Third-party code:** none copied. The analysis plan follows
  [PremSundarB/email-uplift-experimentation](https://github.com/PremSundarB/email-uplift-experimentation)
  (no license, so no code was reused); all modules were written independently. Comparisons
  with its published numbers are in [docs/results.md](docs/results.md#comparison-with-the-reference-repository).
  Dependencies are installed from PyPI under their own licenses.

## Limitations

- **Rare outcomes on Hillstrom** (94–117 buyers per holdout comparison): uplift and policy
  intervals are wide; no ML model's advantage over a simple rule is established.
- **Economic assumptions** (30% margin, $0.10 per email) are not in the data; policy profit
  rankings depend on the email cost.
- **The Part 1 observational benchmark** compares against an RCT *estimate*; Extension B has
  known truth, but its outcome model is a design choice.
- **Criteo** pools tests across advertisers and was subsampled non-uniformly by an
  unpublished rule: absolute lifts are not business numbers, and covariate adjustment can
  only account for advertiser differences that the anonymized features reveal. Qini
  evaluation assumes randomization, which holds only approximately in the pooled file.
- **Scaling results** come from Spark local mode on one laptop, not a cluster; memory peaks
  are sampled every 0.2 s and approximate.
- **Extension C is lightweight**: 20 splits, no learning curves over training size.

## Repository layout

```
upliftlab/            library code (plain functions)
  data.py             Hillstrom download, validation, features, train/holdout split
  stats.py            A/B inference: Welch, bootstrap, Holm, SRM, SMD, power, CUPED, Lin
  metrics.py          Qini / uplift curves, Qini coefficient, AUUC, uplift@k, bootstraps
  learners.py         S-, T-, X-learner, causal forest (EconML), cross-fitting
  policy.py           inverse-propensity policy value with known propensities
  observational.py    confounded sampling; naive / regression / matching / IPW / AIPW / DML
  simulation.py       semi-synthetic potential outcomes and exact estimands
  bayes.py            hierarchical logistic model (PyMC) and pooling baselines
  criteo.py           Criteo download, sampling, validation, CACE
  spark_prep.py       PySpark: schema, validation, statistics, balance, split, Parquet
  bench.py            wall time and peak memory (Python + JVM)
  quasi/              geo panel simulator (geo_panel.py); DiD, event study, pre-trend tests (did.py)
experiments/          one script per analysis -> results/*.json, results/figures/*.png
docs/results.md       all result tables, comparisons and figures
docs/methodology.md   estimators, estimands, and evaluation definitions
docs/quasi_experimental.md  quasi-experimental chapter (simulated geographic panel)
docs/phase1_walkthrough.md  first-principles walkthrough of the panel and DiD
tests/                unit tests on simulated data with known answers
LICENSE               MIT, covering the original code and docs only (see Data and licenses)
```
