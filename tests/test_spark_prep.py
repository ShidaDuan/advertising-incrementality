"""Spark preparation on a small synthetic CSV (skipped when no Java runtime is found)."""

import glob
import os
import shutil

import numpy as np
import pandas as pd
import pytest

pyspark = pytest.importorskip("pyspark")
HAS_JAVA = "JAVA_HOME" in os.environ or glob.glob(os.path.expanduser("~/.local/jdk-17*")) or shutil.which("java")
pytestmark = pytest.mark.skipif(not HAS_JAVA, reason="no Java runtime")

from upliftlab import spark_prep as sp  # noqa: E402
from upliftlab import stats  # noqa: E402


@pytest.fixture(scope="module")
def spark():
    s = sp.session(cores="2", driver_memory="1g")
    yield s
    s.stop()


def _csv(tmp_path, n=2000, bad=False):
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.normal(size=(n, 12)), columns=sp.FEATURES)
    df["treatment"] = (rng.random(n) < 0.85).astype(int)
    df["conversion"] = (rng.random(n) < 0.01).astype(int)
    df["visit"] = (rng.random(n) < 0.05).astype(int)
    df["exposure"] = df["treatment"] * (rng.random(n) < 0.05)
    if bad:
        df.loc[df["treatment"] == 0, "exposure"] = 1  # exposed controls: impossible by design
    path = tmp_path / ("bad.csv" if bad else "ok.csv")
    df.to_csv(path, index=False)
    return path, df


def test_validate_describe_and_split(spark, tmp_path):
    path, pdf = _csv(tmp_path)
    df = sp.read_csv(spark, path)
    assert sp.validate(df)["rows"] == len(pdf)
    d = sp.describe(df)
    t = pdf["treatment"].to_numpy()
    assert d["treated_share"] == pytest.approx(t.mean())
    assert d["smd"]["f3"] == pytest.approx(stats.smd(pdf.loc[t == 1, "f3"], pdf.loc[t == 0, "f3"]))
    a = sp.prepare(sp.read_csv(spark, path)).select("row_id", "holdout").toPandas()
    b = sp.prepare(sp.read_csv(spark, path)).select("row_id", "holdout").toPandas()
    assert a.equals(b)  # reproducible split
    assert 0.25 < a["holdout"].mean() < 0.35


def test_validate_rejects_exposed_controls(spark, tmp_path):
    path, _ = _csv(tmp_path, bad=True)
    with pytest.raises(ValueError, match="exposed_controls"):
        sp.validate(sp.read_csv(spark, path))
