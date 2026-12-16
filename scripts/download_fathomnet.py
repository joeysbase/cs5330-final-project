# Zhongyi Shi, Lihan Zhou
# Final Project: downloads a deliberately long-tailed set of deep-sea fish
# species from FathomNet (MBARI's public annotated underwater image database)
# and writes a single COCO-format annotation file plus the downloaded images.
#
# Data source: https://fathomnet.org (CC-BY-NC licensed images/annotations).
# This script only uses FathomNet's public read API (fathomnet-py) -- no
# login or course-restricted access is involved.

# import statements
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import random
from pathlib import Path
from urllib.parse import urlparse

import requests
from fathomnet.api import images
from PIL import Image

# the species set, with a per-species download cap. Species whose true
# image count is below the cap keep their natural (smaller) count, which is
# what actually produces the long tail: head species get capped down toward
# the mid species, but mid/tail species are left at their real, much smaller
# counts, so the final dataset spans roughly 300 : 9 images/class.
SPECIES_CAPS = {
    "Sebastolobus": 300,
    "Anoplopoma fimbria": 300,
    "Coryphaenoides": 300,
    "Merluccius productus": 150,
    "Microstomus pacificus": 150,
    "Sebastes": 150,
    "Antimora microlepis": 150,
    "Chimaera": 999,
    "Zoarcidae": 999,
    "Lycodes": 999,
    "Rajiformes": 999,
    "Careproctus": 999,
}

OUT_DIR = Path(__file__).resolve().parent.parent / "data"
IMAGES_DIR = OUT_DIR / "images"


# useful functions with a comment for each function

# queries FathomNet for every image containing at least one bounding box of
# `concept`, shuffles (seeded) and truncates to at most `cap` images
def find_capped(concept, cap, seed):
    results = images.find_by_concept(concept)
    rng = random.Random(seed)
    rng.shuffle(results)
    return results[:cap]


# downloads one image's bytes to images_dir if not already present, returns
# the local file name (named by the image's unique uuid to avoid collisions
# when FathomNet records have missing/empty sha256 hashes)
def download_image(image_dto, images_dir):
    ext = Path(urlparse(image_dto.url).path).suffix or ".png"
    name = f"{image_dto.uuid}{ext}"
    dest = images_dir / name
    if not dest.exists() or dest.stat().st_size == 0:
        resp = requests.get(image_dto.url, timeout=30)
        resp.raise_for_status()
        dest.write_bytes(resp.content)
    # verify the downloaded file is a readable image
    with Image.open(dest) as img:
        img.verify()
    return name


# converts one FathomNet bounding box (pixel x,y,width,height, top-left
# origin) into a COCO annotation dict for the given image/category ids
def to_coco_ann(ann_id, image_id, category_id, box):
    return {
        "id": ann_id,
        "image_id": image_id,
        "category_id": category_id,
        "bbox": [box.x, box.y, box.width, box.height],
        "area": box.width * box.height,
        "iscrowd": 0,
    }


# main function (yes, it needs a comment too)
def main(argv):
    # handle any command line arguments in argv
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=str(OUT_DIR / "fathomnet_coco.json"))
    args = parser.parse_args(argv[1:])

    IMAGES_DIR.mkdir(parents=True, exist_ok=True)

    species_list = sorted(SPECIES_CAPS.keys())
    cat_id = {name: i for i, name in enumerate(species_list)}
    categories = [{"id": cat_id[n], "name": n} for n in species_list]
    # FathomNet stores at least one species ("Chimaera") with a lowercase box
    # concept string even though find_by_concept matches it case-insensitively;
    # match boxes to categories case-insensitively too, or that species'
    # annotations silently disappear (confirmed: 0/121 boxes kept pre-fix).
    cat_id_ci = {name.lower(): i for name, i in cat_id.items()}

    # main function code
    image_by_uuid = {}  # uuid -> fathomnet ImageDTO
    for concept in species_list:
        found = find_capped(concept, SPECIES_CAPS[concept], args.seed)
        print(f"{concept:25s} found {found and len(found)} -> keeping up to {SPECIES_CAPS[concept]}")
        for im in found:
            image_by_uuid[im.uuid] = im

    print(f"\nTotal distinct images to download: {len(image_by_uuid)}")

    # download in parallel for speed, then assemble COCO entries in
    # deterministic uuid-insertion order
    downloaded = {}
    skipped = 0
    with ThreadPoolExecutor(max_workers=16) as pool:
        future_to_uuid = {
            pool.submit(download_image, im, IMAGES_DIR): uuid
            for uuid, im in image_by_uuid.items()
        }
        done_count = 0
        for fut in as_completed(future_to_uuid):
            uuid = future_to_uuid[fut]
            done_count += 1
            try:
                downloaded[uuid] = fut.result()
            except Exception as e:
                print(f"  skip {uuid}: {e}")
                skipped += 1
            if done_count % 200 == 0 or done_count == len(image_by_uuid):
                print(f"  downloaded {done_count}/{len(image_by_uuid)}")

    coco_images = []
    coco_anns = []
    ann_id = 0
    img_id = 0
    for uuid, im in image_by_uuid.items():
        if uuid not in downloaded:
            continue
        fname = downloaded[uuid]

        boxes_kept = [b for b in (im.boundingBoxes or []) if b.concept.lower() in cat_id_ci]
        if not boxes_kept:
            continue

        coco_images.append(
            {
                "id": img_id,
                "file_name": fname,
                "width": im.width,
                "height": im.height,
                "uuid": uuid,
            }
        )
        for b in boxes_kept:
            coco_anns.append(to_coco_ann(ann_id, img_id, cat_id_ci[b.concept.lower()], b))
            ann_id += 1
        img_id += 1

    coco = {"images": coco_images, "annotations": coco_anns, "categories": categories}
    with open(args.out, "w") as f:
        json.dump(coco, f)

    print(f"\nWrote {len(coco_images)} images, {len(coco_anns)} annotations, "
          f"{len(categories)} categories to {args.out} ({skipped} downloads skipped)")
    return


if __name__ == "__main__":
    main(__import__("sys").argv)
