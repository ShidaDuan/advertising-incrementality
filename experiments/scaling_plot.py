"""Scalability figure from results/criteo_spark.json and results/criteo_full.json.

Left: Spark data processing (Parquet read -> validate -> describe -> Parquet write) vs rows,
and vs cores on all 14M rows. Right: single-node model training vs rows.

Run from the repository root:  python -m experiments.scaling_plot
"""

import json

import matplotlib.pyplot as plt

from upliftlab import data


def main() -> None:
    spark = json.loads((data.RESULTS_DIR / "criteo_spark.json").read_text())
    full = json.loads((data.RESULTS_DIR / "criteo_full.json").read_text())
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.4))

    b = [r for r in spark["benchmark"] if r["cores"] == 12]
    axes[0].plot([r["rows"] / 1e6 for r in b], [r["pipeline_seconds"] for r in b], "o-", label="pipeline")
    axes[0].plot([r["rows"] / 1e6 for r in b], [r["process_seconds_incl_jvm_start"] for r in b], "s--",
                 label="incl. JVM start")
    axes[0].set_xlabel("rows (millions)")
    axes[0].set_ylabel("seconds")
    axes[0].set_title("Spark processing, 12 cores")
    axes[0].legend(fontsize=8)

    c = sorted((r for r in spark["benchmark"] if r["fraction"] == 1.0), key=lambda r: r["cores"])
    axes[1].plot([r["cores"] for r in c], [r["pipeline_seconds"] for r in c], "o-")
    axes[1].set_xlabel("local cores")
    axes[1].set_ylabel("seconds")
    axes[1].set_title(f"Spark processing, all {c[0]['rows'] / 1e6:.1f}M rows")
    axes[1].set_ylim(0)

    m = full["model_scaling"]
    t = full["timings"]
    rows = [r["rows"] for r in m] + [full["uplift"][0]["n_train"]]
    axes[2].loglog(rows, [r["t_learner_seconds"] for r in m] + [t["fit_predict_t_learner_visit"]["seconds"]],
                   "o-", label="T-learner (LightGBM x2)")
    axes[2].loglog([r["rows"] for r in m] + [full["n"]],
                   [r["aipw_seconds"] for r in m] + [t["aipw_visit"]["seconds"]],
                   "s-", label="AIPW, 5-fold cross-fitted")
    axes[2].set_xlabel("training rows")
    axes[2].set_ylabel("seconds")
    axes[2].set_title("Single-node model training (12 threads)")
    axes[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(data.FIG_DIR / "criteo_scaling.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
