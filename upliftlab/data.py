"""Load, validate and split the Hillstrom (MineThatData, 2008) email experiment.

64,000 customers were randomized with probability 1/3 each to a Mens email, a Womens
email, or no email. Outcomes were recorded over the following two weeks.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "raw" / "hillstrom.csv"
RESULTS_DIR = ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"

URL = (
    "http://www.minethatdata.com/"
    "Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv"
)
SHA256 = "0e5893329d8b93cefecc571777672028290ab69865718020c78c7284f291aece"

ARM_LABELS = {"No E-Mail": "control", "Mens E-Mail": "mens", "Womens E-Mail": "womens"}
OUTCOMES = ["visit", "conversion", "spend"]
# history_segment is a binned copy of history, so it is not used as a feature.
# "Surburban" is the source's spelling.
CATEGORICAL = {"zip_code": ["Surburban", "Urban", "Rural"],
               "channel": ["Web", "Phone", "Multichannel"]}
NUMERIC = ["recency", "history", "mens", "womens", "newbie"]
FEATURES = NUMERIC + [f"{c}_{v}" for c, vs in CATEGORICAL.items() for v in vs]
# For linear models: drop one reference level per categorical (avoids collinearity).
LINEAR_COLS = [i for i, f in enumerate(FEATURES) if f not in ("zip_code_Surburban", "channel_Web")]

SEED = 42
HOLDOUT_SHARE = 0.30
# Within an (email arm, control) pair each customer was emailed with probability 1/2.
PAIR_PROPENSITY = 0.5


def download(path: Path = RAW_PATH) -> Path:
    import urllib.request

    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        urllib.request.urlretrieve(URL, path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != SHA256:
        raise ValueError(f"checksum mismatch for {path}: {digest}")
    return path


def validate(df: pd.DataFrame) -> None:
    """Fail loudly if the data violates the structure the analysis relies on."""
    checks = {
        "64,000 rows": len(df) == 64_000,
        "no missing values": not df.isna().any().any(),
        "three arms": set(df["segment"]) == set(ARM_LABELS),
        "binary flags": all(df[c].isin([0, 1]).all()
                            for c in ["mens", "womens", "newbie", "visit", "conversion"]),
        "recency in 1..12": df["recency"].between(1, 12).all(),
        "non-negative money": (df["history"] >= 0).all() and (df["spend"] >= 0).all(),
        "spend > 0 iff conversion": ((df["spend"] > 0) == (df["conversion"] == 1)).all(),
        "conversion implies visit": not ((df["conversion"] == 1) & (df["visit"] == 0)).any(),
    }
    for col, levels in CATEGORICAL.items():
        checks[f"{col} levels"] = set(df[col]) == set(levels)
    failed = [name for name, ok in checks.items() if not ok]
    if failed:
        raise ValueError(f"data validation failed: {failed}")


def load() -> pd.DataFrame:
    df = pd.read_csv(download())
    validate(df)
    df["arm"] = df["segment"].map(ARM_LABELS)
    df["id"] = np.arange(len(df))
    return df


def features(df: pd.DataFrame) -> np.ndarray:
    """Pre-treatment covariates: numerics plus one-hot categoricals (all levels kept)."""
    out = df[NUMERIC].astype(float)
    for col, levels in CATEGORICAL.items():
        for level in levels:
            out[f"{col}_{level}"] = (df[col] == level).astype(float)
    return out[FEATURES].to_numpy()


def arm_pair(df: pd.DataFrame, arm: str) -> pd.DataFrame:
    """One email arm plus control, with a 0/1 `treatment` column."""
    pair = df[df["arm"].isin([arm, "control"])].copy()
    pair["treatment"] = (pair["arm"] == arm).astype(int)
    return pair.reset_index(drop=True)


def holdout_split(df: pd.DataFrame, seed: int = SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified train / untouched-holdout split of the full experiment.

    Stratifying on arm x conversion keeps the rare outcome balanced across the two parts.
    The split is made once on all 64,000 customers so both email arms share one holdout.
    """
    strata = df["arm"] + "_" + df["conversion"].astype(str)
    train, holdout = train_test_split(df, test_size=HOLDOUT_SHARE, stratify=strata,
                                      random_state=seed)
    return train.reset_index(drop=True), holdout.reset_index(drop=True)


def save_json(obj: dict, name: str) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / name
    path.write_text(json.dumps(obj, indent=2, default=_to_builtin))
    return path


def _to_builtin(x):
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    raise TypeError(f"not JSON serializable: {type(x)}")
