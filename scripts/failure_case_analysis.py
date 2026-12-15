# Zhongyi Shi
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


# main function (yes, it needs a comment too)
def main():
    FIG_DIR.mkdir(exist_ok=True)
    with open(DATA_DIR / "data.yaml") as f:
        import yaml
        names = yaml.safe_load(f)["names"]

    species = worst_tail_species()
    print(f"Worst tail species (baseline test mAP50-95): {species}")

    image_paths = test_images_for_species(species, names, n=4)
    print(f"Found {len(image_paths)} test images containing {species}")
    if not image_paths:
        print("No test images found for this species; skipping figure.")
        return

    baseline_model = YOLO(str(RUNS_DIR / "baseline" / "weights" / "best.pt"))
    combined_model = YOLO(str(RUNS_DIR / "combined" / "weights" / "best.pt"))

    fig, axes = plt.subplots(len(image_paths), 2, figsize=(8, 4 * len(image_paths)))
    if len(image_paths) == 1:
        axes = [axes]
    for row, img_path in enumerate(image_paths):
        for col, (model, label) in enumerate([(baseline_model, "baseline"), (combined_model, "combined")]):
            result = model.predict(img_path, conf=0.25, verbose=False)[0]
            plotted = result.plot()[:, :, ::-1]  # BGR -> RGB
            ax = axes[row][col]
            ax.imshow(plotted)
            ax.set_title(label)
            ax.axis("off")

    fig.suptitle(f"Baseline vs. combined predictions on '{species}' test images (ground truth: {species})")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "failure_case_worst_tail.png", dpi=150)
    plt.close(fig)
    print(f"Wrote failure_case_worst_tail.png to {FIG_DIR}")
    return


if __name__ == "__main__":
    main()
