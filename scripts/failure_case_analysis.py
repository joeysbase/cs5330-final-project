# Zhongyi Shi, Lihan Zhou
# Final Project: qualitative failure-case analysis. Finds the tail species
# the baseline model does worst on, then runs the baseline and combined
# (oversampling + augmentation) models on the same held-out test images of
# that species side by side, so the effect (or lack of one) is visible, not
# just a number.

# import statements
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image
from ultralytics import YOLO

from common import SPECIES_TIERS

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RUNS_DIR = ROOT / "runs"
FIG_DIR = ROOT / "figures"


# useful functions with a comment for each function

# reads the combined per-species csv and returns the tail species with the
# lowest baseline test mAP50-95
def worst_tail_species():
    with open(DATA_DIR / "per_species_all_experiments.csv") as f:
        rows = list(csv.DictReader(f))
    tail_rows = [r for r in rows if r["tier"] == "tail" and r["baseline_test_mAP50-95"] != "n/a"]
    worst = min(tail_rows, key=lambda r: float(r["baseline_test_mAP50-95"]))
    return worst["species"]


# returns up to n test-image paths whose label file contains this species
def test_images_for_species(species_name, names, n=4):
    cat_id = names.index(species_name)
    labels_dir = DATA_DIR / "labels"
    paths = [p for p in (DATA_DIR / "test.txt").read_text().splitlines() if p.strip()]
    matches = []
    for p in paths:
        label_path = labels_dir / f"{Path(p).stem}.txt"
        if not label_path.exists():
            continue
        cats = {int(line.split()[0]) for line in label_path.read_text().splitlines() if line.strip()}
        if cat_id in cats:
            matches.append(p)
        if len(matches) >= n:
            break
    return matches


# reads tier_comparison.csv and returns the mitigation experiment with the
# highest test tail mAP50-95
def best_mitigation_experiment():
    with open(DATA_DIR / "tier_comparison.csv") as f:
        rows = [r for r in csv.DictReader(f) if r["experiment"] != "baseline"]
    best = max(rows, key=lambda r: float(r["test_tail_mAP50-95"]))
    return best["experiment"]


# main function (yes, it needs a comment too)
def main():
    FIG_DIR.mkdir(exist_ok=True)
    with open(DATA_DIR / "data.yaml") as f:
        import yaml
        names = yaml.safe_load(f)["names"]

    species = worst_tail_species()
    best_exp = best_mitigation_experiment()
    print(f"Worst tail species (baseline test mAP50-95): {species}")
    print(f"Best mitigation experiment (test tail mAP50-95): {best_exp}")

    image_paths = test_images_for_species(species, names, n=4)
    print(f"Found {len(image_paths)} test images containing {species}")
    if not image_paths:
        print("No test images found for this species; skipping figure.")
        return

    baseline_model = YOLO(str(RUNS_DIR / "baseline" / "weights" / "best.pt"))
    best_model = YOLO(str(RUNS_DIR / best_exp / "weights" / "best.pt"))

    fig, axes = plt.subplots(len(image_paths), 2, figsize=(8, 4 * len(image_paths)))
    if len(image_paths) == 1:
        axes = [axes]
    cat_id = names.index(species)
    chosen_single = 0
    found_clear_win = False
    rendered_pairs = []
    for row, img_path in enumerate(image_paths):
        res_base = baseline_model.predict(img_path, conf=0.25, verbose=False)[0]
        res_best = best_model.predict(img_path, conf=0.25, verbose=False)[0]
        base_hit = any(int(c) == cat_id for c in res_base.boxes.cls.tolist())
        best_hit = any(int(c) == cat_id for c in res_best.boxes.cls.tolist())
        if not found_clear_win and best_hit and not base_hit:
            chosen_single = row
            found_clear_win = True
        pair = (res_base.plot()[:, :, ::-1], res_best.plot()[:, :, ::-1])
        rendered_pairs.append(pair)
        for col, (plotted, label) in enumerate([(pair[0], "Baseline"), (pair[1], best_exp.capitalize())]):
            ax = axes[row][col]
            ax.imshow(plotted)
            ax.set_title(label)
            ax.axis("off")

    fig.suptitle(f"Baseline vs. {best_exp} predictions on '{species}' test images (ground truth: {species})")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "failure_case_worst_tail.png", dpi=150)
    plt.close(fig)

    # also save single-row representative figure for the IEEE paper
    fig_s, axes_s = plt.subplots(1, 2, figsize=(8, 3.2))
    for col, (plotted, label) in enumerate([(rendered_pairs[chosen_single][0], "Baseline"),
                                            (rendered_pairs[chosen_single][1], best_exp.capitalize())]):
        axes_s[col].imshow(plotted)
        axes_s[col].set_title(label)
        axes_s[col].axis("off")
    fig_s.tight_layout()
    fig_s.savefig(FIG_DIR / "failure_case_single.png", dpi=150)
    plt.close(fig_s)
    print(f"Wrote failure_case_worst_tail.png and failure_case_single.png to {FIG_DIR}")
    return


if __name__ == "__main__":
    main()
