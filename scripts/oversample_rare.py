# Zhongyi Shi, Lihan Zhou
# Final Project - Exp 1: rare-class oversampling. Builds a new training
# image list where images containing a "tail"-tier species are repeated,
# so the detector sees tail-species examples more often per epoch, without
# touching val/test or creating any new pixels (that's Exp 2's job).

# import statements
import argparse
import math
from collections import defaultdict
from pathlib import Path

from common import SPECIES_TIERS

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
TARGET_IMAGES_PER_TAIL_CLASS = 150  # roughly the mid-tier image count


# useful functions with a comment for each function

# reads a YOLO label file and returns the set of category ids it contains
def read_label_categories(label_path):
    if not label_path.exists():
        return set()
    cats = set()
    for line in label_path.read_text().splitlines():
        if line.strip():
            cats.add(int(line.split()[0]))
    return cats


# main function (yes, it needs a comment too)
def main(argv):
    # handle any command line arguments in argv
    parser = argparse.ArgumentParser()
    parser.add_argument("--in-list", default=str(DATA_DIR / "train.txt"))
    parser.add_argument("--out-list", default=str(DATA_DIR / "train_oversampled.txt"))
    parser.add_argument("--target", type=int, default=TARGET_IMAGES_PER_TAIL_CLASS)
    args = parser.parse_args(argv[1:])

    names = sorted(SPECIES_TIERS.keys())
    id_to_name = {i: n for i, n in enumerate(names)}
    labels_dir = DATA_DIR / "labels"

    image_paths = [l for l in Path(args.in_list).read_text().splitlines() if l.strip()]

    # main function code: count how many train images contain each tail cat
    tail_image_count = defaultdict(int)
    image_cats = {}
    for path in image_paths:
        stem = Path(path).stem
        cats = read_label_categories(labels_dir / f"{stem}.txt")
        image_cats[path] = cats
        for c in cats:
            if SPECIES_TIERS[id_to_name[c]] == "tail":
                tail_image_count[c] += 1

    repeat_needed = {
        c: max(1, math.ceil(args.target / n)) for c, n in tail_image_count.items()
    }
    print("Per-tail-category repeat factor (target >=", args.target, "entries):")
    for c, r in sorted(repeat_needed.items()):
        print(f"  {id_to_name[c]:25s} before={tail_image_count[c]:4d} repeat={r}x")

    out_lines = []
    after_count = defaultdict(int)
    for path in image_paths:
        cats = image_cats[path]
        tail_cats_here = [c for c in cats if SPECIES_TIERS[id_to_name[c]] == "tail"]
        repeat = max((repeat_needed[c] for c in tail_cats_here), default=1)
        out_lines.extend([path] * repeat)
        for c in tail_cats_here:
            after_count[c] += repeat

    print("\nPer-tail-category entry counts after oversampling:")
    for c in sorted(after_count):
        print(f"  {id_to_name[c]:25s} after={after_count[c]:4d}")

    Path(args.out_list).write_text("\n".join(out_lines) + "\n")
    print(f"\nWrote {len(out_lines)} training entries ({len(image_paths)} unique images) to {args.out_list}")
    return


if __name__ == "__main__":
    main(__import__("sys").argv)
