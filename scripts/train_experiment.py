# Zhongyi Shi, Lihan Zhou
# Final Project: trains one experiment variant (baseline / oversampled /
# augmented / combined) on the FathomNet long-tail fish dataset and reports
# overall + per-species val/test metrics. Shares the device-selection and
# per-category evaluation pattern used in Project 5's train_yolo.py.

# import statements
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from ultralytics import YOLO

from common import SPECIES_TIERS

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


# useful functions with a comment for each function

# picks the best available device: an explicit request, else MPS/CUDA, else CPU
def get_device(requested):
    if requested is not None:
        return requested
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


# writes a data.yaml that shares val/test with the base dataset but points
# train at the given experiment-specific image list
def write_variant_yaml(train_list_name, out_path, names):
    text = (
        f"path: {DATA_DIR}\n"
        f"train: {train_list_name}\n"
        f"val: val.txt\n"
        f"test: test.txt\n"
        f"nc: {len(names)}\n"
        f"names: {names}\n"
    )
    out_path.write_text(text)


# Ultralytics' box.ap50 / box.r / box.ap are only as long as the number of
# classes that actually had ground-truth instances in this split, indexed by
# ap_class_index (a list of real class ids) -- NOT by raw class id, and NOT
# necessarily length nc. Indexing them positionally by [i] would silently
# misalign species names with the wrong class's score whenever a split is
# missing a class (exactly the kind of bug Project 5's mAP writeup had to
# watch for). This rebuilds proper nc-length, class-id-aligned arrays and
# keeps an explicit "present" mask instead of trusting position.
def aligned_per_class(box_metric, nc):
    ap50 = np.full(nc, np.nan)
    ap5095 = np.full(nc, np.nan)
    recall = np.full(nc, np.nan)
    present = np.zeros(nc, dtype=bool)
    for k, cls_id in enumerate(box_metric.ap_class_index):
        ap50[cls_id] = box_metric.ap50[k]
        ap5095[cls_id] = box_metric.ap[k]
        recall[cls_id] = box_metric.r[k]
        present[cls_id] = True
    return ap50, ap5095, recall, present


# runs validation on one split, returns names, per-category AP50-95, AP50,
# recall (correctly aligned to class id, see aligned_per_class), and the raw
# confusion matrix
def evaluate_split(model, data_yaml, split, device, save_dir):
    metrics = model.val(
        data=str(data_yaml), split=split, device=device, verbose=False,
        project=str(save_dir), name=f"eval_{split}", exist_ok=True,
    )
    names = [metrics.names[i] for i in sorted(metrics.names.keys())]
    ap50, ap5095, recall, present = aligned_per_class(metrics.box, len(names))
    return {
        "names": names,
        "map50_per_class": ap50,
        "map50_95_per_class": ap5095,
        "recall_per_class": recall,
        "present": present,
        "map50_95": metrics.box.map,
        "map50": metrics.box.map50,
        "precision": metrics.box.mp,
        "recall": metrics.box.mr,
        "confusion_matrix": metrics.confusion_matrix.matrix.tolist(),
    }


# main function (yes, it needs a comment too)
def main(argv):
    # handle any command line arguments in argv
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--train-list", required=True, help="e.g. train.txt / train_oversampled.txt")
    parser.add_argument("--model", default="yolo11n.pt")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default=None)
    args = parser.parse_args(argv[1:])

    with open(DATA_DIR / "data.yaml") as f:
        base = yaml.safe_load(f)
    names = base["names"]

    variant_yaml = DATA_DIR / f"data_{args.name}.yaml"
    write_variant_yaml(args.train_list, variant_yaml, names)

    device = get_device(args.device)
    print(f"[{args.name}] using device: {device}, train list: {args.train_list}")

    model = YOLO(args.model)

    # main function code
    model.train(
        data=str(variant_yaml),
        imgsz=args.imgsz,
        epochs=args.epochs,
        batch=args.batch,
        project=str(Path(__file__).resolve().parent.parent / "runs"),
        name=args.name,
        exist_ok=True,
        seed=0,
        device=device,
    )

    save_dir = Path(model.trainer.save_dir)
    results = {}
    for split in ("val", "test"):
        results[split] = evaluate_split(model, variant_yaml, split, device, save_dir)
        print(f"[{args.name}] {split} mAP50={results[split]['map50']:.4f} "
              f"mAP50-95={results[split]['map50_95']:.4f}")

    def jsonable(v):
        if isinstance(v, np.ndarray):
            return [None if np.isnan(x) else float(x) for x in v]
        if isinstance(v, dict):
            return {k: jsonable(x) for k, x in v.items()}
        return v

    with open(save_dir / "metrics.json", "w") as f:
        json.dump({split: jsonable(r) for split, r in results.items()}, f)

    # "n/a" marks a species with zero ground-truth instances in that split --
    # not a measured score, see aligned_per_class's docstring
    def fmt(v):
        return "n/a" if np.isnan(v) else f"{v:.4f}"

    with open(save_dir / "per_species.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["species", "tier", "val_AP50", "val_AP50-95", "val_recall",
                          "test_AP50", "test_AP50-95", "test_recall"])
        for i, name in enumerate(names):
            writer.writerow([
                name, SPECIES_TIERS[name],
                fmt(results['val']['map50_per_class'][i]),
                fmt(results['val']['map50_95_per_class'][i]),
                fmt(results['val']['recall_per_class'][i]),
                fmt(results['test']['map50_per_class'][i]),
                fmt(results['test']['map50_95_per_class'][i]),
                fmt(results['test']['recall_per_class'][i]),
            ])

    print(f"[{args.name}] wrote metrics.json and per_species.csv to {save_dir}")
    return


if __name__ == "__main__":
    main(__import__("sys").argv)
