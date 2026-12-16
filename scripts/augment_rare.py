# Zhongyi Shi, Lihan Zhou
# Final Project - Exp 2: class-aware data augmentation. Generates several
# genuinely transformed (not just repeated) synthetic variants of every
# training image that contains a "tail"-tier species -- horizontal flip,
# small rotation, and brightness/contrast jitter -- and adds them as new
# training images. Head/mid-tier-only images are left untouched, so only the
# rare classes get this extra diversity.

# import statements
import argparse
import math
import random
from pathlib import Path

from PIL import Image, ImageEnhance

from common import SPECIES_TIERS

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
IMAGES_DIR = DATA_DIR / "images"
LABELS_DIR = DATA_DIR / "labels"
N_AUG_PER_IMAGE = 4


# useful functions with a comment for each function

# reads a YOLO label file, returns a list of (category_id, cx, cy, w, h)
# all still normalized 0-1
def read_labels(label_path):
    boxes = []
    if not label_path.exists():
        return boxes
    for line in label_path.read_text().splitlines():
        if not line.strip():
            continue
        c, cx, cy, w, h = line.split()
        boxes.append((int(c), float(cx), float(cy), float(w), float(h)))
    return boxes


# rotates one normalized box's 4 corners in pixel space about the image center
# by angle_deg counter-clockwise (matching PIL.Image.rotate in y-down image
# coordinates), and returns the new enclosing axis-aligned normalized box
def rotate_box(cx, cy, w, h, angle_deg, img_w, img_h):
    theta = math.radians(angle_deg)
    cos_t, sin_t = math.cos(theta), math.sin(theta)
    half_w, half_h = img_w / 2.0, img_h / 2.0
    corners = [
        ((cx - w / 2) * img_w, (cy - h / 2) * img_h),
        ((cx + w / 2) * img_w, (cy - h / 2) * img_h),
        ((cx + w / 2) * img_w, (cy + h / 2) * img_h),
        ((cx - w / 2) * img_w, (cy + h / 2) * img_h),
    ]
    rotated = []
    for px, py in corners:
        dx = px - half_w
        dy = py - half_h
        # CCW rotation by +theta in y-down image coordinates
        rx = (dx * cos_t + dy * sin_t + half_w) / img_w
        ry = (-dx * sin_t + dy * cos_t + half_h) / img_h
        rotated.append((rx, ry))
    xs = [p[0] for p in rotated]
    ys = [p[1] for p in rotated]
    x0, x1 = max(0.0, min(xs)), min(1.0, max(xs))
    y0, y1 = max(0.0, min(ys)), min(1.0, max(ys))
    return (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0


# applies one random augmentation (hflip + small rotation + brightness/
# contrast jitter) to an image and its boxes, returns (new_image, new_boxes)
def augment_once(image, boxes, rng):
    angle = rng.uniform(-12, 12)
    do_flip = rng.random() < 0.5
    brightness = rng.uniform(0.75, 1.3)
    contrast = rng.uniform(0.75, 1.3)
    img_w, img_h = image.size

    img = image.rotate(angle, resample=Image.BILINEAR, expand=False, fillcolor=(0, 0, 0))
    img = ImageEnhance.Brightness(img).enhance(brightness)
    img = ImageEnhance.Contrast(img).enhance(contrast)

    new_boxes = []
    for c, cx, cy, w, h in boxes:
        ncx, ncy, nw, nh = rotate_box(cx, cy, w, h, angle, img_w, img_h)
        if do_flip:
            ncx = 1.0 - ncx
        if nw > 0.01 and nh > 0.01:
            new_boxes.append((c, ncx, ncy, nw, nh))

    if do_flip:
        img = img.transpose(Image.FLIP_LEFT_RIGHT)

    return img, new_boxes


# main function (yes, it needs a comment too)
def main(argv):
    # handle any command line arguments in argv
    parser = argparse.ArgumentParser()
    parser.add_argument("--in-list", default=str(DATA_DIR / "train.txt"))
    parser.add_argument("--out-list", default=str(DATA_DIR / "train_augmented.txt"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv[1:])

    names = sorted(SPECIES_TIERS.keys())
    id_to_name = {i: n for i, n in enumerate(names)}
    rng = random.Random(args.seed)

    image_paths = [l for l in Path(args.in_list).read_text().splitlines() if l.strip()]
    out_lines = list(image_paths)  # keep every original image, append new ones

    # main function code
    n_generated = 0
    for path in image_paths:
        stem = Path(path).stem
        boxes = read_labels(LABELS_DIR / f"{stem}.txt")
        is_tail = any(SPECIES_TIERS[id_to_name[c]] == "tail" for c, *_ in boxes)
        if not is_tail:
            continue

        image = Image.open(path).convert("RGB")
        for i in range(N_AUG_PER_IMAGE):
            aug_img, aug_boxes = augment_once(image, boxes, rng)
            if not aug_boxes:
                continue
            aug_name = f"{stem}_aug{i}.png"
            aug_path = IMAGES_DIR / aug_name
            aug_img.save(aug_path)
            lines = [f"{c} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}" for c, cx, cy, w, h in aug_boxes]
            (LABELS_DIR / f"{stem}_aug{i}.txt").write_text("\n".join(lines) + "\n")
            out_lines.append(str(aug_path))
            n_generated += 1

    Path(args.out_list).write_text("\n".join(out_lines) + "\n")
    print(f"Generated {n_generated} augmented images from tail-containing originals.")
    print(f"Wrote {len(out_lines)} training entries to {args.out_list}")
    return


if __name__ == "__main__":
    main(__import__("sys").argv)
