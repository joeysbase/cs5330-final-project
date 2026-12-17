# Zhongyi Shi, Lihan Zhou
# Final Project: converts the downloaded FathomNet COCO annotations into a
# YOLO-format dataset with a stratified train/val/test split, and writes
# per-category split counts for the report.
#
# Unlike Project 5's MarineSitu data, FathomNet images are individually
# selected framegrabs from many different ROV dives rather than continuous
# video, so there is no near-duplicate-frame risk that forces a session-level
# split -- a standard per-image stratified split is appropriate here.

# import statements
import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

from common import SPECIES_TIERS

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


# useful functions with a comment for each function

# loads the COCO json, returning images, an image_id -> annotation list map,
# and the ordered category list
def load_coco(json_path):
    with open(json_path) as f:
        data = json.load(f)
    categories = sorted(data["categories"], key=lambda c: c["id"])
    anns_by_image = defaultdict(list)
    for ann in data["annotations"]:
        anns_by_image[ann["image_id"]].append(ann)
    return data["images"], anns_by_image, categories


# picks one "primary" category per image -- the category, among those
# present in the image, with the fewest total annotations overall -- so the
# split prioritizes keeping rare categories correctly represented
def pick_primary_category(images, anns_by_image, cat_totals):
    primary = {}
    for im in images:
        cats_here = set(a["category_id"] for a in anns_by_image[im["id"]])
        primary[im["id"]] = min(cats_here, key=lambda c: cat_totals[c])
    return primary


# stratified split: for each category (by primary-category grouping),
# shuffles its images (seeded) and assigns them to train/val/test by ratio,
# guaranteeing at least one image in val and test when the category has 3+
def split_images(images, primary, seed, val_frac, test_frac):
    by_primary = defaultdict(list)
    for im in images:
        by_primary[primary[im["id"]]].append(im)

    rng = random.Random(seed)
    assignment = {}
    for cat, ims in by_primary.items():
        rng.shuffle(ims)
        n = len(ims)
        n_val = max(1, round(n * val_frac)) if n >= 3 else (1 if n == 2 else 0)
        n_test = max(1, round(n * test_frac)) if n >= 3 else 0
        n_val = min(n_val, n - 1) if n > 1 else 0
        n_test = min(n_test, n - n_val - 1) if n - n_val > 1 else 0

        for im in ims[:n_test]:
            assignment[im["id"]] = "test"
        for im in ims[n_test:n_test + n_val]:
            assignment[im["id"]] = "val"
        for im in ims[n_test + n_val:]:
            assignment[im["id"]] = "train"
    return assignment


# writes one YOLO label txt file for an image given its annotations
def write_label_file(labels_dir, file_name, im, anns):
    stem = Path(file_name).stem
    lines = []
    for a in anns:
        x, y, w, h = a["bbox"]
        cx = (x + w / 2) / im["width"]
        cy = (y + h / 2) / im["height"]
        nw = w / im["width"]
        nh = h / im["height"]
        lines.append(f"{a['category_id']} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
    (labels_dir / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))


# writes the per-category train/val/test counts csv used in the report
def write_counts_csv(path, categories, assignment, images, anns_by_image):
    id_to_name = {c["id"]: c["name"] for c in categories}
    counts = {name: {"train": 0, "val": 0, "test": 0} for name in id_to_name.values()}
    img_counts = {"train": 0, "val": 0, "test": 0}
    for im in images:
        split = assignment[im["id"]]
        img_counts[split] += 1
        for a in anns_by_image[im["id"]]:
            counts[id_to_name[a["category_id"]]][split] += 1

    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["category", "tier", "train", "val", "test"])
        for name in sorted(id_to_name.values(), key=lambda n: (SPECIES_TIERS[n], -counts[n]["train"])):
            c = counts[name]
            writer.writerow([name, SPECIES_TIERS[name], c["train"], c["val"], c["test"]])
        writer.writerow(["IMAGES", "", img_counts["train"], img_counts["val"], img_counts["test"]])
    return counts, img_counts


# main function (yes, it needs a comment too)
def main(argv):
    # handle any command line arguments in argv
    parser = argparse.ArgumentParser()
    parser.add_argument("--coco", default=str(DATA_DIR / "fathomnet_coco.json"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--val-frac", type=float, default=0.15)
    parser.add_argument("--test-frac", type=float, default=0.15)
    args = parser.parse_args(argv[1:])

    images, anns_by_image, categories = load_coco(args.coco)
    cat_totals = defaultdict(int)
    for anns in anns_by_image.values():
        for a in anns:
            cat_totals[a["category_id"]] += 1

    primary = pick_primary_category(images, anns_by_image, cat_totals)
    assignment = split_images(images, primary, args.seed, args.val_frac, args.test_frac)

    # main function code
    labels_dir = DATA_DIR / "labels"
    labels_dir.mkdir(exist_ok=True)
    images_dir = DATA_DIR / "images"

    split_lists = {"train": [], "val": [], "test": []}
    for im in images:
        write_label_file(labels_dir, im["file_name"], im, anns_by_image[im["id"]])
        split_lists[assignment[im["id"]]].append(str(images_dir / im["file_name"]))

    for split, paths in split_lists.items():
        (DATA_DIR / f"{split}.txt").write_text("\n".join(paths) + "\n")

    names = [c["name"] for c in categories]
    yaml_text = (
        f"# generated by build_dataset.py -- seed={args.seed}\n"
        f"path: {DATA_DIR}\n"
        f"train: train.txt\n"
        f"val: val.txt\n"
        f"test: test.txt\n"
        f"nc: {len(names)}\n"
        f"names: {names}\n"
    )
    (DATA_DIR / "data.yaml").write_text(yaml_text)

    counts, img_counts = write_counts_csv(DATA_DIR / "split_counts.csv", categories, assignment, images, anns_by_image)

    print(f"images: train={img_counts['train']} val={img_counts['val']} test={img_counts['test']}")
    for name in sorted(counts, key=lambda n: (SPECIES_TIERS[n], -counts[n]["train"])):
        c = counts[name]
        print(f"  {name:25s} [{SPECIES_TIERS[name]:4s}] train={c['train']:4d} val={c['val']:3d} test={c['test']:3d}")
    return


if __name__ == "__main__":
    main(__import__("sys").argv)
