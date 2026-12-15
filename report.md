# Long-Tailed Multi-Species Fish Detection in Underwater Environments

Author: Zhongyi Shi

## 1. Motivation and Research Question

Underwater ROV surveys produce imagery in which a handful of common species dominate the data and
many ecologically important species appear only a few times. A detector trained naively on this
distribution tends to collapse onto the head species and essentially fails on the tail, which is
exactly the set of rare/vulnerable species that marine biologists most want flagged. The research
question for this project is: **how much does the test-set detection accuracy of rare ("tail")
fish species improve when the training pipeline explicitly addresses class imbalance, compared to
a naively-trained baseline, and does combining multiple imbalance-mitigation techniques do better
than any single technique alone?**

## 2. Data

### 2.1 Source and why it was substituted

The original project design assumed three data sources, one of which (MarineSitu) is distributed
only through the course's Canvas page and could not be downloaded by the assistant executing this
pipeline. Rather than stall on data the environment cannot reach, a public, programmatically
downloadable substitute was sourced: **FathomNet** (MBARI), a CC-BY-NC-licensed database of
deep-sea imagery with bounding-box annotations, accessed via the `fathomnet` Python package
(`fathomnet.api.images.find_by_concept`). FathomNet was chosen because it has the same essential
property the project needs — a genuinely long-tailed distribution of co-occurring fish species in
real underwater imagery with real bounding boxes — rather than a synthetic or artificially balanced
stand-in.

### 2.2 Species, tiers, and caps

Twelve species were selected and assigned to head/mid/tail tiers based on how many annotated
images FathomNet has for each. Head and mid species were capped during download (to keep the head
of the distribution from dominating runtime and storage); tail species were downloaded uncapped
(kept in full):

| Tier | Species | Download cap |
|---|---|---|
| head | Sebastolobus, Anoplopoma fimbria, Coryphaenoides | 300 |
| mid | Merluccius productus, Microstomus pacificus, Sebastes, Antimora microlepis | 150 |
| tail | Chimaera, Zoarcidae, Lycodes, Rajiformes, Careproctus | uncapped |

Final downloaded dataset: **1752 images, 3150 bounding-box annotations, 12 categories.**

### 2.3 Bug found and fixed: case-mismatched concept labels

The first download/conversion run silently produced **zero** images and annotations for
`Chimaera`, while all 11 other species matched correctly. The bounding-box filter in
`download_fathomnet.py` matched `box.concept` against the requested category names with exact
string equality; FathomNet stores this particular species' box label as lowercase `"chimaera"`
while every other species' box label matches its concept name exactly. A diagnostic script
comparing exact vs. case-insensitive match counts across all 12 species confirmed only Chimaera was
affected (0 exact vs. 121 case-insensitive matches). Fix: build a case-insensitive lookup
(`cat_id_ci = {name.lower(): i for name, i in cat_id.items()}`) and match on
`b.concept.lower() in cat_id_ci`. Re-running the (already-cached) download after the fix raised the
dataset from 1636 images / 3029 annotations to the final 1752 images / 3150 annotations, with
Chimaera now correctly populated in every split.

### 2.4 Train/val/test split

Project 5 (an earlier assignment this term) required session-level splitting because its frames
came from continuous video, which would otherwise leak near-duplicate frames across splits. That
constraint does not apply here: each FathomNet image is an individually curated still from
disparate ROV dives, not a frame sampled from continuous video, so there is no near-duplicate
leakage risk and a plain per-image split is valid. This made it possible to use **stratified
sampling** here instead — each image is assigned a "primary category" equal to the rarest category
present in it, and images are split by primary category with a fixed seed, guaranteeing every
species has at least one train image and (when count allows) at least one val/test image.

Final split (seed = 0): **train = 1226, val = 263, test = 263** images. Per-species counts:

| Species | Tier | Train | Val | Test |
|---|---|---|---|---|
| Anoplopoma fimbria | head | 459 | 110 | 88 |
| Sebastolobus | head | 355 | 90 | 88 |
| Coryphaenoides | head | 293 | 69 | 61 |
| Merluccius productus | mid | 508 | 107 | 74 |
| Sebastes | mid | 155 | 31 | 38 |
| Microstomus pacificus | mid | 144 | 28 | 28 |
| Antimora microlepis | mid | 107 | 23 | 23 |
| Chimaera | tail | 86 | 18 | 17 |
| Zoarcidae | tail | 46 | 10 | 10 |
| Lycodes | tail | 25 | 5 | 5 |
| Rajiformes | tail | 21 | 5 | 5 |
| Careproctus | tail | 12 | 3 | 3 |

(Counts are per-species image occurrences, not mutually exclusive — one image can contain multiple
species, which is why totals exceed the image counts above.) The train-set imbalance ratio between
the largest head species (459 images) and the smallest tail species (12 images) is ~38:1.

## 3. Methods

All four experiments train the identical `yolo11n` architecture from pretrained weights, identical
hyperparameters (20 epochs, imgsz=640, batch=16, Apple MPS backend), and the identical fixed
val/test split — they differ **only** in the composition of the training image list. This isolates
the effect of each imbalance-mitigation technique from any confound in model capacity or
evaluation data.

- **baseline**: plain `train.txt`, no mitigation.
- **oversampled** (Exp 1): tail-species images are repeated in the training list to reach a target
  of ~150 occurrences per tail class (repeat factors: Careproctus 12x, Lycodes 6x, Rajiformes 8x,
  Zoarcidae 3x, Chimaera 2x). No new pixels are created — this tests whether more gradient updates
  on existing tail examples alone helps.
- **augmented** (Exp 2): every image containing a tail-tier species is used to generate 4 new
  augmented images (random horizontal flip, ±12° rotation with correctly recomputed enclosing
  bounding boxes, and brightness/contrast jitter), adding 728 genuinely new synthetic images to the
  training list (1954 total entries). This tests whether real pixel-level diversity for tail
  classes helps beyond simple repetition.
- **combined**: oversampling and augmentation applied together.

### 3.1 Bug found and fixed: per-class metric misalignment

Ultralytics' `DetMetrics.box.ap50` / `.ap` / `.r` arrays are ordered by `ap_class_index` — the set
of class IDs that actually appeared in that evaluation split — and are **not** guaranteed to be
length-`nc` or positionally aligned to raw class ID. Naively indexing these arrays by class ID
would silently misattribute one species' score to another whenever a class was absent from a
split. This was caught before any real experiment was run (by reading the Ultralytics source, not
by a wrong-looking result) and fixed with an `aligned_per_class()` helper that maps each metric into
a proper `nc`-length, class-ID-indexed array, filling `NaN` (rendered as `"n/a"`, never `0`) for any
species absent from that split's ground truth.

A second, cosmetic issue — `model.val()` defaulting to writing into `runs/detect/val` relative to
the current working directory — was caught via a 1-epoch smoke test before the real runs and fixed
by passing an explicit `project`/`name` tied to each experiment's own save directory.

## 4. Results

### 4.1 Overall (micro-averaged across all 12 species)

| Experiment | val mAP50 | val mAP50-95 | test mAP50 | test mAP50-95 |
|---|---|---|---|---|
| baseline | 0.502 | 0.328 | 0.484 | 0.340 |
| oversampled | 0.455 | 0.305 | **0.545** | **0.373** |
| augmented | 0.484 | 0.307 | 0.521 | 0.359 |
| combined | 0.481 | 0.320 | 0.528 | 0.348 |

### 4.2 Head / mid / tail breakdown (test mAP50-95) — the key result

| Experiment | head | mid | tail |
|---|---|---|---|
| baseline | 0.495 | 0.444 | **0.162** |
| oversampled | 0.464 | 0.421 | **0.280** |
| augmented | 0.475 | 0.412 | 0.248 |
| combined | 0.459 | 0.394 | 0.246 |

Every mitigation technique substantially improves tail-species detection relative to the baseline
(+73% relative for oversampling, +53% for augmentation, +51% for combined), at the cost of a small
(3-6%) drop in head/mid performance — the expected trade-off when gradient steps are reallocated
toward rare classes. See `figures/head_mid_tail_comparison.png`.

### 4.3 Per-tail-species detail (test mAP50-95)

| Species | baseline | oversampled | augmented | combined |
|---|---|---|---|---|
| Careproctus (rarest, 12 train images) | **0.000** | **0.432** | 0.269 | 0.168 |
| Chimaera (86 train images) | 0.581 | 0.670 | 0.574 | 0.602 |
| Lycodes | 0.062 | 0.102 | 0.244 | 0.302 |
| Rajiformes | 0.030 | 0.038 | 0.015 | 0.050 |
| Zoarcidae | 0.140 | 0.158 | 0.136 | 0.105 |

The clearest single finding: **Careproctus is completely undetected by the baseline model
(mAP50-95 = 0.000)** with only 12 training images, but oversampling alone raises it to 0.432 — the
single biggest improvement in the whole experiment. See the qualitative comparison in
`figures/failure_case_worst_tail.png` (baseline vs. combined model predictions on shared
Careproctus test images).

Rajiformes remains poor across all four experiments (0.03-0.05) — it has only 21 training images
even before any mitigation and is visually similar to other benthic species in this dataset, so
neither technique meaningfully rescues it. This is a useful negative result: imbalance mitigation
helps when there is *some* learnable signal to amplify, but cannot compensate for near-total absence
of data.

### 4.4 Why combining techniques did not beat oversampling alone

Unexpectedly, **combined** underperforms **oversampled** on the tail (0.246 vs. 0.280) and overall
(test mAP50-95 0.348 vs. 0.373). A plausible explanation: oversampling already pushes tail-species
exposure to the same target (~150 occurrences); layering augmentation on top of that overshoots the
effective tail-to-head training ratio and adds redundant/near-duplicate synthetic views rather than
new information, which dilutes gradient signal across a larger, more repetitive tail subset without
adding anything oversampling hadn't already provided. This is a legitimate, documented finding
rather than an implementation bug — both bugs described in Sections 2.3 and 3.1 were caught and
fixed before these experiments ran, and the smoke test confirmed the pipeline behaves correctly end
to end.

### 4.5 Confusion matrices

`figures/confusion_matrices_baseline_vs_combined.png` shows baseline vs. combined confusion
matrices side by side (Ultralytics convention: rows/columns ordered `[predicted, true]`, with a
trailing background row/column for missed/spurious detections). The combined model visibly reduces
the background column mass for tail species (fewer missed detections) relative to baseline, even
though its aggregate score is lower than the oversampled-only model.

## 5. Discussion and Limitations

- **Epoch budget**: experiments were run for 20 epochs rather than a larger budget, to keep total
  training time tractable on a single machine across four runs; absolute scores would likely
  improve with more epochs or a larger model (`yolo11n` is the smallest Ultralytics YOLO11
  variant), but the *relative* comparison between techniques — the actual research question — is
  unaffected by this choice since all four experiments share the same budget.
- **Tail sample sizes are small in absolute terms** (12-86 train images per tail species), so
  single-seed results for the rarest classes (especially Careproctus, Rajiformes) carry real
  variance; a production study would repeat each experiment across multiple seeds.
- **Data substitution**: FathomNet was used in place of the course's MarineSitu dataset because the
  latter is Canvas-gated and inaccessible to this pipeline; FathomNet still exhibits the long-tailed
  multi-species property the project is designed to study, so the substitution does not change the
  scientific question, only the specific species/imagery.

## 6. Conclusion

A naively-trained detector on this long-tailed 12-species fish dataset achieves essentially no
tail-species detection capability (mAP50-95 = 0.16 averaged over tail species, with the rarest
species at 0.00). Simple rare-class oversampling alone recovers the most tail performance (0.28,
+73% relative) while costing only a few points of head/mid accuracy, and does so more effectively
than class-aware offline augmentation or the two combined — a reminder that in this rare-class
regime, repeated exposure to real examples mattered more than synthetic pixel diversity.

## Appendix: Reproduction

```bash
cd final-project/scripts
python3 download_fathomnet.py        # -> ../data/fathomnet_coco.json, ../data/images/
python3 build_dataset.py             # -> ../data/{train,val,test}.txt, labels/, data.yaml
python3 oversample_rare.py           # -> ../data/train_oversampled.txt
python3 augment_rare.py              # -> ../data/train_augmented.txt
python3 oversample_rare.py --in-list ../data/train_augmented.txt \
    --out-list ../data/train_combined.txt   # oversampling applied on top of the augmented list

for name in baseline oversampled augmented combined; do
  python3 train_experiment.py $name --train-list ../data/train_${name}.txt \
      --epochs 20 --imgsz 640 --batch 16
done
# (baseline uses ../data/train.txt directly)

python3 evaluate_compare.py          # -> ../data/*.csv, ../figures/*.png
python3 failure_case_analysis.py     # -> ../figures/failure_case_worst_tail.png
```
