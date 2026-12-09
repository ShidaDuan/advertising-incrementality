"""Criteo Uplift Prediction dataset v2.1 (Diemert et al., AdKDD 2018), license CC BY-NC-SA 4.0.

13,979,592 users from several pooled incrementality tests (randomized: a random part of
the population is withheld from advertising), 85% treated. Columns: f0..f11 (anonymized,
randomly projected features), treatment, exposure, visit, conversion.

Caveats that limit causal claims (from the dataset documentation):
- "Sub-sampled non-uniformly so that the original incrementality level cannot be deduced."
  The sampling rule is not published, so dataset-level lifts are not the campaigns' real
  incrementality, and absolute effects should not be read as business numbers.
- Several tests (advertisers) are pooled and incrementality differs across advertisers;
  the advertiser is not given. v1 leaked advertiser identity through features; v2.1 is
  the corrected release.
- `exposure` is post-randomization (whether an ad was actually shown), so only
  `treatment` is randomized; comparisons by exposure are not experimental.

The data are not redistributed: the file is downloaded to data/raw/ (git-ignored).
"""

from pathlib import Path

import numpy as np
import pandas as pd

from upliftlab import data

URL = ("https://huggingface.co/datasets/criteo/criteo-uplift/resolve/main/"
       "criteo-research-uplift-v2.1.csv.gz")
RAW = data.ROOT / "data" / "raw" / "criteo-uplift-v2.1.csv.gz"
SHA256 = "2716e1bf0fd157a93b5bf86924d9088419dfbac2022c6cd90030220634f616dc"
FEATURES = [f"f{i}" for i in range(12)]
N_ROWS = 13_979_592


def sample(fraction: float, seed: int = 0, path: Path = RAW, chunksize=1_000_000) -> pd.DataFrame:
    """Uniform Bernoulli(fraction) row sample of the full file, read in chunks.

    A uniform sample of the (already subsampled) release is still a randomized
    experiment: selection does not depend on treatment, features or outcomes.
    """
    cache = path.parent / f"criteo_sample_{fraction:g}_seed{seed}.csv.gz"
    if cache.exists():
        return pd.read_csv(cache)
    download(path)
    rng = np.random.default_rng(seed)
    parts, n_total = [], 0
    for chunk in pd.read_csv(path, chunksize=chunksize):
        n_total += len(chunk)
        parts.append(chunk[rng.random(len(chunk)) < fraction])
    if n_total != N_ROWS:
        raise ValueError(f"expected {N_ROWS} rows, read {n_total}")
    df = pd.concat(parts, ignore_index=True)
    validate(df)
    df.to_csv(cache, index=False)
    return df


def download(path: Path = RAW) -> Path:
    """Download the 311 MB release once and verify its SHA-256."""
    import hashlib
    import urllib.request

    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        urllib.request.urlretrieve(URL, path)
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    if h.hexdigest() != SHA256:
        raise ValueError(f"checksum mismatch for {path}")
    return path


def validate(df: pd.DataFrame) -> None:
    checks = {
        "columns": set(FEATURES + ["treatment", "exposure", "visit", "conversion"]) <= set(df.columns),
        "no missing values": not df.isna().any().any(),
        "binary columns": all(df[c].isin([0, 1]).all() for c in ["treatment", "exposure", "visit", "conversion"]),
        # one-sided non-compliance: controls are never exposed
        "no exposed controls": (df.loc[df["treatment"] == 0, "exposure"] == 0).all(),
    }
    failed = [k for k, ok in checks.items() if not ok]
    if failed:
        raise ValueError(f"Criteo validation failed: {failed}")


def cace(y, t, d) -> dict:
    """Complier average causal effect (Wald / IV estimator) with one-sided non-compliance.

    Randomized assignment T, exposure D (D = 0 whenever T = 0). Then
        CACE = ITT_Y / ITT_D = (E[Y|T=1] - E[Y|T=0]) / P(D=1 | T=1),
    the effect of actually seeing the ad among users who would be exposed if targeted.
    Standard error by the delta method on the influence function of the ratio.
    """
    y, t, d = (np.asarray(a, float) for a in (y, t, d))
    itt_y = y[t == 1].mean() - y[t == 0].mean()
    itt_d = d[t == 1].mean() - d[t == 0].mean()
    est = itt_y / itt_d
    # influence-function residual of the IV ratio: (y - est * d), compared across arms
    r = y - est * d
    se = np.sqrt(r[t == 1].var(ddof=1) / (t == 1).sum() + r[t == 0].var(ddof=1) / (t == 0).sum()) / itt_d
    return {"itt": itt_y, "exposure_rate_treated": itt_d, "cace": est, "se": se,
            "ci": [est - 1.959964 * se, est + 1.959964 * se]}
