"""Criteo v2.1, full 14M rows: PySpark ingestion -> validation -> descriptive statistics
-> balance diagnostics -> deterministic split -> Parquet, plus a scalability benchmark.

Spark is used for data processing only; models are trained in experiments.criteo_full.

Run from the repository root:  python -m experiments.criteo_spark
"""

import json
import shutil
import subprocess
import sys

from upliftlab import bench, criteo, data
from upliftlab import spark_prep as sp

PARQUET = data.ROOT / "data" / "parquet" / "criteo_v21"
SAMPLES = data.ROOT / "data" / "parquet" / "bench"
FRACTIONS = [0.01, 0.1, 0.25, 0.5, 1.0]
CORES = ["1", "4", "12"]


def full_pipeline() -> dict:
    criteo.download()
    spark = sp.session()
    out = {}
    with bench.track() as t:
        sp.write_parquet(sp.prepare(sp.read_csv(spark, criteo.RAW)), PARQUET)
    out["ingest_csv_gz_to_parquet"] = t
    df = spark.read.parquet(str(PARQUET))
    with bench.track() as t:
        out["validation"] = sp.validate(df)
    out["validate_parquet"] = t
    with bench.track() as t:
        out["describe"] = sp.describe(df)
    out["describe_parquet"] = t
    out["split_counts"] = {f"holdout={r['holdout']},treatment={r['treatment']}": r["count"]
                           for r in df.groupBy("holdout", "treatment").count().collect()}
    out["parquet_mb"] = sum(f.stat().st_size for f in PARQUET.glob("*.parquet")) / 1e6
    # Materialize Bernoulli samples for the size benchmark (not timed).
    for frac in FRACTIONS[:-1]:
        df.sample(fraction=frac, seed=7).write.mode("overwrite").parquet(str(SAMPLES / f"f{frac}"))
    spark.stop()
    return out


def one_run(cores: str, frac: float) -> dict:
    """Child process: read Parquet -> validate -> describe -> write Parquet; stage timings."""
    src = PARQUET if frac == 1.0 else SAMPLES / f"f{frac}"
    dst = SAMPLES / f"out_{cores}_{frac}"
    spark = sp.session(cores=cores)
    res = {}
    with bench.track() as t:
        df = spark.read.parquet(str(src))
        res["rows"] = sp.validate(df)["rows"]
        sp.describe(df)
        sp.write_parquet(df, dst)
    res["seconds_pipeline"] = t["seconds"]
    spark.stop()
    shutil.rmtree(dst, ignore_errors=True)
    return res


def benchmark() -> list:
    """Each configuration in a fresh process (own JVM); peak RSS = Python + JVM."""
    configs = [("12", f) for f in FRACTIONS] + [(c, 1.0) for c in CORES if c != "12"]
    rows = []
    for cores, frac in configs:
        with bench.track() as t:
            res = subprocess.run([sys.executable, "-m", "experiments.criteo_spark", "--one", cores, str(frac)],
                                 capture_output=True, text=True, check=True)
        child = json.loads(res.stdout.strip().splitlines()[-1])
        rows.append({"cores": int(cores), "fraction": frac, "rows": child["rows"],
                     "pipeline_seconds": child["seconds_pipeline"],
                     "process_seconds_incl_jvm_start": t["seconds"], "peak_rss_gb": t["peak_rss_gb"]})
        print(rows[-1], flush=True)
    return rows


def main() -> dict:
    out = {"pipeline": full_pipeline()}
    out["benchmark"] = benchmark()
    data.save_json(out, "criteo_spark.json")
    return out


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--one":
        print(json.dumps(one_run(sys.argv[2], float(sys.argv[3]))))
    else:
        out = main()
        p = out["pipeline"]
        print({k: p[k] for k in ("ingest_csv_gz_to_parquet", "validate_parquet", "describe_parquet",
                                 "split_counts", "parquet_mb")})
        print("validation:", p["validation"])
        d = p["describe"]
        print("n", d["n"], "treated share", d["treated_share"], "max|SMD|", d["max_abs_smd"])
        print({f: round(v, 4) for f, v in d["smd"].items()})
