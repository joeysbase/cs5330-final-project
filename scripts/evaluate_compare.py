# Zhongyi Shi, Lihan Zhou
# Final Project: after all four experiments have been trained, compares
# them -- overall metrics, head-vs-tail aggregate mAP, a full per-species
# table, and a head/mid/tail bar chart -- and writes everything to
# final-project/figures and final-project/data for the report.

# import statements
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from common import SPECIES_TIERS

ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = ROOT / "runs"
FIG_DIR = ROOT / "figures"
EXPERIMENTS = ["baseline", "oversampled", "augmented", "combined"]


# useful functions with a comment for each function

# loads one experiment's metrics.json, returns the parsed dict
def load_metrics(name):
    path = RUNS_DIR / name / "metrics.json"
    with open(path) as f:
        return json.load(f)


# averages a per-class array over the species belonging to one tier,
# ignoring species with no ground truth (None/NaN) in that split
def tier_mean(per_class, names, tier):
    vals = [per_class[i] for i, n in enumerate(names) if SPECIES_TIERS[n] == tier and per_class[i] is not None]
    return float(np.mean(vals)) if vals else float("nan")


# main function (yes, it needs a comment too)
def main():
    FIG_DIR.mkdir(exist_ok=True)
    all_metrics = {name: load_metrics(name) for name in EXPERIMENTS}
    names = None

    # overall comparison table
    overall_rows = []
    for name in EXPERIMENTS:
        m = all_metrics[name]
        if names is None:
            names = m["val"]["names"]
        overall_rows.append({
            "experiment": name,
            "val_mAP50": m["val"]["map50"], "val_mAP50-95": m["val"]["map50_95"],
            "test_mAP50": m["test"]["map50"], "test_mAP50-95": m["test"]["map50_95"],
        })

    with open(ROOT / "data" / "overall_comparison.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(overall_rows[0].keys()))
        writer.writeheader()
        writer.writerows(overall_rows)

    # head/mid/tail aggregate mAP50-95 (test split) per experiment
    tier_rows = []
    for name in EXPERIMENTS:
        m = all_metrics[name]
        row = {"experiment": name}
        for tier in ("head", "mid", "tail"):
            row[f"test_{tier}_mAP50-95"] = tier_mean(m["test"]["map50_95_per_class"], names, tier)
        tier_rows.append(row)

    with open(ROOT / "data" / "tier_comparison.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(tier_rows[0].keys()))
        writer.writeheader()
        writer.writerows(tier_rows)

    print("Overall:")
    for r in overall_rows:
        print(f"  {r['experiment']:12s} val mAP50-95={r['val_mAP50-95']:.4f}  test mAP50-95={r['test_mAP50-95']:.4f}")
    print("\nHead/mid/tail test mAP50-95:")
    for r in tier_rows:
        print(f"  {r['experiment']:12s} head={r['test_head_mAP50-95']:.4f} "
              f"mid={r['test_mid_mAP50-95']:.4f} tail={r['test_tail_mAP50-95']:.4f}")

    # bar chart: head/mid/tail mAP50-95 grouped by experiment
    tiers = ["head", "mid", "tail"]
    x = np.arange(len(EXPERIMENTS))
    width = 0.25
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = {"head": "#4C72B0", "mid": "#DD8452", "tail": "#C44E52"}
    for i, tier in enumerate(tiers):
        vals = [row[f"test_{tier}_mAP50-95"] for row in tier_rows]
        ax.bar(x + (i - 1) * width, vals, width, label=tier, color=colors[tier])
    ax.set_xticks(x)
    ax.set_xticklabels(EXPERIMENTS)
    ax.set_ylabel("test mAP50-95")
    ax.set_title("Head vs. mid vs. tail species performance by experiment")
    ax.legend(title="tier")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "head_mid_tail_comparison.png", dpi=150)
    plt.close(fig)

    # full per-species table across all experiments (test split, AP50-95)
    with open(ROOT / "data" / "per_species_all_experiments.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["species", "tier"] + [f"{name}_test_mAP50-95" for name in EXPERIMENTS])
        for i, sp in enumerate(names):
            row = [sp, SPECIES_TIERS[sp]]
            for name in EXPERIMENTS:
                v = all_metrics[name]["test"]["map50_95_per_class"][i]
                row.append("n/a" if v is None else f"{v:.4f}")
            writer.writerow(row)

    print(f"\nWrote overall_comparison.csv, tier_comparison.csv, per_species_all_experiments.csv to {ROOT / 'data'}")
    print(f"Wrote head_mid_tail_comparison.png to {FIG_DIR}")

    # confusion matrices (test split): baseline vs. best tail-mAP mitigation
    # model, column-normalized (each true-class column sums to 1.0) so the
    # diagonal and inter-species confusions are clearly visible instead of
    # being washed out by raw background-column false-positive counts.
    best_mitigation = max(
        [r for r in tier_rows if r["experiment"] != "baseline"],
        key=lambda r: r["test_tail_mAP50-95"],
    )["experiment"]
    labels = names + ["background"]
    fig, axes = plt.subplots(2, 1, figsize=(8, 13))
    for ax, name in zip(axes, ["baseline", best_mitigation]):
        cm = np.array(all_metrics[name]["test"]["confusion_matrix"], dtype=float)
        col_sums = cm.sum(axis=0, keepdims=True)
        cm_norm = np.divide(cm, col_sums, out=np.zeros_like(cm), where=col_sums > 0)
        im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
        for r in range(cm_norm.shape[0]):
            for c in range(cm_norm.shape[1]):
                val = cm_norm[r, c]
                if val >= 0.01:
                    ax.text(
                        c, r, f"{val:.2f}",
                        ha="center", va="center", fontsize=6,
                        color="white" if val > 0.55 else "black",
                    )
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=90, fontsize=7)
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels, fontsize=7)
        ax.set_xlabel("true")
        ax.set_ylabel("predicted")
        ax.set_title(f"{name.capitalize()} (test, normalized)")
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "confusion_matrices_baseline_vs_best.png", dpi=150)
    plt.close(fig)
    print(f"Wrote confusion_matrices_baseline_vs_best.png (baseline vs. {best_mitigation}) to {FIG_DIR}")
    return


if __name__ == "__main__":
    main()
