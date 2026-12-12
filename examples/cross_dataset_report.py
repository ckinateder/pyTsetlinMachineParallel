"""Cross-dataset report for the paper, built from the per-seed files DifWeights.py writes.

Called automatically at the end of the DifWeights.py sweep; also runnable on its own (e.g. to
regenerate after editing a plot, or mid-sweep: only completed seed dirs are read).

    .venv/bin/python examples/cross_dataset_report.py [results_dir]

Writes into <results_dir>/cross_dataset/:
    significance.csv                      seed-matched paired t-test / Wilcoxon, per dataset and pair
    table_accuracy.tex                    accuracy table rows (mean +/- sample std over seeds)
    table_inference_time.tex              inference-time table rows
    table_ablation.tex                    weight-resolution ablation table rows
    cross_dataset_aggregate_plot_avg_last10_accuracy.png   grouped bar chart used in the paper

Same reduction as DifWeights.py: one avg-last-10 value per seed and method, then mean +/- sample
std (ddof=1) across seeds.
"""
import glob
import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

CROSS_DATASET_DIRNAME = "cross_dataset"
ACCURACY_PLOT_FILENAME = "cross_dataset_aggregate_plot_avg_last10_accuracy.png"

DATASETS = ("EMNIST", "FashionMNIST", "KMNIST", "MNIST")  # paper table order
METHODS = ("UTM", "WTM", "WTM-NN", "UTM-NN")
PAIRS = (("WTM-NN", "WTM"), ("UTM-NN", "UTM"))
# Same validated palette as DifWeights.py METHOD_COLORS.
COLORS = {"WTM-NN": "#2a78d6", "UTM-NN": "#eb6834", "UTM": "#1baf7a", "WTM": "#eda100"}


def _load_seeds(results_dir: str, dataset: str) -> dict[int, pd.DataFrame]:
    """seed index -> per-epoch frame, for completed seeds only."""
    seeds = {}
    for run_dir in glob.glob(os.path.join(results_dir, f"{dataset}_C*_e*", "seed_*")):
        if all(os.path.isfile(os.path.join(run_dir, f)) for f in ("per_epoch_results.csv", "summary_results.csv")):
            seeds[int(run_dir.rsplit("_", 1)[1])] = pd.read_csv(os.path.join(run_dir, "per_epoch_results.csv"))
    return dict(sorted(seeds.items()))


def _per_seed_last10(seeds: dict[int, pd.DataFrame], column: str) -> pd.DataFrame:
    """rows = seed index, cols = method: mean of the last 10 recorded epochs."""
    return pd.DataFrame({
        i: {m: df[df["method"] == m][column].tail(10).mean() for m in METHODS} for i, df in seeds.items()
    }).T


def write_cross_dataset_report(results_dir: str) -> str:
    """Write the cross-dataset outputs under results_dir/cross_dataset/ and return that directory."""
    out_dir = os.path.join(results_dir, CROSS_DATASET_DIRNAME)
    os.makedirs(out_dir, exist_ok=True)
    acc, inf = {}, {}
    for ds in DATASETS:
        seeds = _load_seeds(results_dir, ds)
        acc[ds], inf[ds] = _per_seed_last10(seeds, "test_accuracy"), _per_seed_last10(seeds, "test_time")

    # LaTeX rows. Accuracy bolds the best mean; inference time is left unbolded (differences are noise).
    for name, data, fmt, bold in (
        ("accuracy", acc, "{:.1f} $\\pm$ {:.2f}", True),
        ("inference_time", inf, "{:.3f} $\\pm$ {:.3f}", False),
    ):
        lines = []
        for ds in DATASETS:
            means, stds = data[ds].mean(), data[ds].std(ddof=1)
            top = max(means[m] for m in METHODS)
            cells = [
                ("\\best{%s}" if bold and means[m] == top else "%s") % fmt.format(means[m], stds[m]) for m in METHODS
            ]
            lines.append(f"    {ds:<12} & " + " & ".join(cells) + " \\\\")
        with open(os.path.join(out_dir, f"table_{name}.tex"), "w") as f:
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
    sig.to_csv(os.path.join(out_dir, "significance.csv"), index=False)
    print(sig.to_string(index=False, float_format=lambda x: f"{x:.3g}"))

    # Weight-resolution ablation table, from the per-seed JSONs. "Gain kept" is the share of the
    # continuous-weight gain over the base TM that survives integer rounding.
    lines = []
    for ds in DATASETS:
        paths = sorted(glob.glob(os.path.join(results_dir, f"{ds}_C*_e*", "seed_*", "weight_resolution_ablation.json")))
        runs = [json.load(open(p)) for p in paths]
        for k, (treat, base) in enumerate(PAIRS):
            base_a, cont_a, int_a = (np.array([r[key] for r in runs]) for key in (
                f"{base}_baseline_test_accuracy", f"{treat}_direct_continuous_test_accuracy", f"{treat}_direct_int_rounded_test_accuracy"))
            kept = 100 * (int_a.mean() - base_a.mean()) / (cont_a.mean() - base_a.mean())
            cells = " & ".join(f"{a.mean():.1f} $\\pm$ {a.std(ddof=1):.2f}" for a in (base_a, cont_a, int_a))
            lines.append(f"    {ds if k == 0 else '':<12} & {treat} & {cells} & {kept:.0f}\\% \\\\")
        if ds != DATASETS[-1]:
            lines.append("    \\midrule")
    with open(os.path.join(out_dir, "table_ablation.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")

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
        fig.savefig(os.path.join(out_dir, ACCURACY_PLOT_FILENAME), dpi=200, bbox_inches="tight")
        plt.close(fig)

    print({ds: len(acc[ds]) for ds in DATASETS}, "->", out_dir)
    return out_dir


if __name__ == "__main__":
    write_cross_dataset_report(sys.argv[1] if len(sys.argv) > 1 else "results")
