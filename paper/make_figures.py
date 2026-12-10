"""Cross-dataset tables and figure for the paper, built from per-seed CSVs.

Reads only completed seed dirs (per_epoch_results.csv + summary_results.csv present), so it is
safe to run while the sweep is still going. Same reduction as DifWeights.py: one avg-last-10
value per seed and method, then mean +/- sample std (ddof=1) across seeds.

    .venv/bin/python paper/make_figures.py [results_dir] [out_dir]
"""
import glob
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

RESULTS_DIR = sys.argv[1] if len(sys.argv) > 1 else "results-no-cyclic"
OUT_DIR = sys.argv[2] if len(sys.argv) > 2 else "paper/figs_partial"

DATASETS = ("EMNIST", "FashionMNIST", "KMNIST", "MNIST")  # paper table order
METHODS = ("UTM", "WTM", "WTM-NN", "UTM-NN")
PAIRS = (("WTM-NN", "WTM"), ("UTM-NN", "UTM"))
# Same validated palette as DifWeights.py METHOD_COLORS.
COLORS = {"WTM-NN": "#2a78d6", "UTM-NN": "#eb6834", "UTM": "#1baf7a", "WTM": "#eda100"}


def load_seeds(dataset: str) -> dict[int, pd.DataFrame]:
    """seed index -> per-epoch frame, for completed seeds only."""
    seeds = {}
    for run_dir in glob.glob(os.path.join(RESULTS_DIR, f"{dataset}_C*_e*", "seed_*")):
        if all(os.path.isfile(os.path.join(run_dir, f)) for f in ("per_epoch_results.csv", "summary_results.csv")):
            seeds[int(run_dir.rsplit("_", 1)[1])] = pd.read_csv(os.path.join(run_dir, "per_epoch_results.csv"))
    return dict(sorted(seeds.items()))


def per_seed_last10(seeds: dict[int, pd.DataFrame], column: str) -> pd.DataFrame:
    """rows = seed index, cols = method: mean of the last 10 recorded epochs."""
    return pd.DataFrame({
        i: {m: df[df["method"] == m][column].tail(10).mean() for m in METHODS} for i, df in seeds.items()
    }).T


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    acc, inf = {}, {}
    for ds in DATASETS:
        seeds = load_seeds(ds)
        acc[ds], inf[ds] = per_seed_last10(seeds, "test_accuracy"), per_seed_last10(seeds, "test_time")

    # LaTeX rows (accuracy bolds the best mean, inference time the lowest, as in main.tex).
    for name, data, fmt, best in (("accuracy", acc, "{:.1f} $\\pm$ {:.2f}", max), ("inference_time", inf, "{:.3f} $\\pm$ {:.3f}", min)):
        lines = []
        for ds in DATASETS:
            means, stds = data[ds].mean(), data[ds].std(ddof=1)
            top = best(means[m] for m in METHODS)
            cells = [("\\best{%s}" if means[m] == top else "%s") % fmt.format(means[m], stds[m]) for m in METHODS]
            lines.append(f"    {ds:<12} & " + " & ".join(cells) + " \\\\")
        with open(os.path.join(OUT_DIR, f"table_{name}.tex"), "w") as f:
            f.write("\n".join(lines) + "\n")

    # Paired tests (seed-matched), one row per dataset and pair.
    rows = []
    for ds in DATASETS:
        for treat, base in PAIRS:
            d = acc[ds][treat] - acc[ds][base]
            rows.append({
                "dataset": ds, "pair": f"{treat} vs {base}", "n": len(d), "mean_diff": d.mean(), "std_diff": d.std(ddof=1),
                "ttest_p": stats.ttest_rel(acc[ds][treat], acc[ds][base]).pvalue,
                "wilcoxon_p": stats.wilcoxon(acc[ds][treat], acc[ds][base]).pvalue,
            })
    sig = pd.DataFrame(rows)
    sig.to_csv(os.path.join(OUT_DIR, "significance.csv"), index=False)
    print(sig.to_string(index=False, float_format=lambda x: f"{x:.3g}"))

    # Grouped bars: mean +/- 1 sample std across seeds.
    with plt.rc_context({"font.family": "serif"}):
        fig, ax = plt.subplots(figsize=(10, 5.5))
        width = 0.2
        for j, m in enumerate(METHODS):
            means = [acc[ds][m].mean() for ds in DATASETS]
            stds = [acc[ds][m].std(ddof=1) for ds in DATASETS]
            x = np.arange(len(DATASETS)) + (j - 1.5) * width
            bars = ax.bar(x, means, width, yerr=stds, capsize=3, color=COLORS[m], label=m,
                          error_kw={"ecolor": "#444444", "elinewidth": 1.0})
            for bar, v, e in zip(bars, means, stds):
                ax.text(bar.get_x() + bar.get_width() / 2, v + e, f"{v:.1f}", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(np.arange(len(DATASETS)))
        ax.set_xticklabels([f"{ds}\n(n={len(acc[ds])} seeds)" for ds in DATASETS])
        ax.set_ylabel("Avg Last-10 TM Accuracy (%)")
        ax.set_ylim(55, 100)  # truncated: all bars sit in 68-96
        ax.set_axisbelow(True)
        ax.grid(True, alpha=0.3, axis="y")
        ax.legend(loc="upper left", fontsize=9, ncol=4)
        fig.savefig(os.path.join(OUT_DIR, "cross_dataset_aggregate_plot_avg_last10_accuracy.png"), dpi=200, bbox_inches="tight")
        plt.close(fig)

    print({ds: len(acc[ds]) for ds in DATASETS}, "->", OUT_DIR)


if __name__ == "__main__":
    main()
