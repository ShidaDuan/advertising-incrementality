"""PySpark data preparation for the Criteo uplift dataset: ingestion with an explicit
schema, validation, descriptive statistics, treatment-balance diagnostics, a deterministic
train / holdout split, and Parquet storage.

Spark does the data processing only. Models are trained afterwards on a single machine
with the existing LightGBM / statsmodels code, reading the Parquet output. No
distributed model training is done here.
"""

import glob
import os
from pathlib import Path

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql import types as T

FEATURES = [f"f{i}" for i in range(12)]
BINARY = ["treatment", "conversion", "visit", "exposure"]
SCHEMA = T.StructType(
    [T.StructField(f, T.DoubleType(), nullable=False) for f in FEATURES]
    + [T.StructField(c, T.IntegerType(), nullable=False) for c in BINARY])


def session(cores: str = "*", driver_memory: str = "8g") -> SparkSession:
    """Local Spark session. Uses JAVA_HOME, or a JDK 17 unpacked under ~/.local."""
    if "JAVA_HOME" not in os.environ:
        jdks = sorted(glob.glob(os.path.expanduser("~/.local/jdk-17*/Contents/Home")))
        if jdks:
            os.environ["JAVA_HOME"] = jdks[-1]
    spark = (SparkSession.builder.master(f"local[{cores}]").appName("criteo-prep")
             .config("spark.driver.memory", driver_memory)
             .config("spark.sql.shuffle.partitions", "32")
             .config("spark.ui.enabled", "false")
             .config("spark.ui.showConsoleProgress", "false")
             .getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def read_csv(spark: SparkSession, path: Path) -> DataFrame:
    """Read the raw CSV with an explicit schema; malformed rows fail the job.

    A .gz file is not splittable, so this read runs as a single task regardless of
    the number of cores: writing Parquet once makes every later pass parallel.
    """
    return spark.read.csv(str(path), header=True, schema=SCHEMA, mode="FAILFAST")


def validate(df: DataFrame) -> dict:
    """One pass: row count, nulls, non-binary values, exposed controls."""
    aggs = [F.count(F.lit(1)).alias("rows")]
    aggs += [F.sum(F.col(c).isNull().cast("int")).alias(f"null_{c}") for c in FEATURES + BINARY]
    aggs += [F.sum((~F.col(c).isin(0, 1)).cast("int")).alias(f"nonbinary_{c}") for c in BINARY]
    aggs += [F.sum(((F.col("treatment") == 0) & (F.col("exposure") == 1)).cast("int"))
             .alias("exposed_controls")]
    out = df.agg(*aggs).first().asDict()
    problems = {k: v for k, v in out.items() if k != "rows" and v}
    out["ok"] = not problems
    if problems:
        raise ValueError(f"validation failed: {problems}")
    return out


def describe(df: DataFrame) -> dict:
    """Per-arm counts, outcome / exposure rates, feature means and variances, and the
    standardized mean difference of each feature (treated vs control)."""
    aggs = [F.count(F.lit(1)).alias("n")]
    aggs += [F.mean(c).alias(f"mean_{c}") for c in ["visit", "conversion", "exposure"] + FEATURES]
    aggs += [F.var_samp(c).alias(f"var_{c}") for c in FEATURES]
    rows = {r["treatment"]: r.asDict() for r in df.groupBy("treatment").agg(*aggs).collect()}
    t, c = rows[1], rows[0]
    smd = {f: (t[f"mean_{f}"] - c[f"mean_{f}"]) / ((t[f"var_{f}"] + c[f"var_{f}"]) / 2) ** 0.5
           for f in FEATURES}
    n = t["n"] + c["n"]
    return {"n": n, "treated_share": t["n"] / n, "arms": {"treated": t, "control": c}, "smd": smd,
            "max_abs_smd": max(abs(v) for v in smd.values())}


def prepare(df: DataFrame, holdout_share: float = 0.3, seed: int = 42) -> DataFrame:
    """Model-ready table: the 16 typed columns plus a deterministic `holdout` flag.

    The flag is a hash of a row id. Apply this directly after `read_csv`: the .gz file
    is read as one partition, so the ids are the row numbers 0..N-1 and the split is
    reproducible (on a multi-partition input the ids would depend on the partitioning).
    Features are kept on their original scale:
    tree models do not need scaling, and the linear estimators standardize internally.
    """
    row_id = F.monotonically_increasing_id()
    u = (F.abs(F.xxhash64(row_id, F.lit(seed))) % 1_000_000) / 1_000_000
    return df.withColumn("row_id", row_id).withColumn("holdout", (u < holdout_share).cast("int"))


def write_parquet(df: DataFrame, path: Path, n_files: int = 16) -> None:
    df.repartition(n_files).write.mode("overwrite").parquet(str(path))
