# Long-Tailed Multi-Species Fish Detection in Underwater Environments

Authors: Zhongyi Shi, Lihan Zhou

## 1. Motivation and Research Question

Underwater ROV surveys produce imagery in which a handful of common species dominate the data and
many ecologically important species appear only a few times. A detector trained naively on this
distribution tends to collapse onto the head species and fail silently on the tail, which is
exactly the set of rare/vulnerable species that marine biologists most want flagged. The research
question for this project is: **how much does the test-set detection accuracy of rare ("tail")
fish species improve when the training pipeline explicitly addresses class imbalance, compared to
a naively-trained baseline, and does combining multiple imbalance-mitigation techniques do better
than any single technique alone?**

## 2. Data

### 2.1 Source and why it was substituted

The original project design called for a MarineSitu dataset distributed through the course.
Inspection of the two available MarineSitu exports — a Seattle-Aquarium pier camera dataset and a
stereo ROV dataset — showed that both label only coarse categories (e.g., a single generic "Fish"
class alongside Seal, Crab, and Diver), not individual fish species, so neither could support a
species-level long-tail study. We instead sourced **FathomNet** (MBARI), a public, CC-BY-NC-licensed
database of deep-sea imagery with real per-species bounding-box annotations, accessed via the
`fathomnet` Python package (`fathomnet.api.images.find_by_concept`). FathomNet was chosen because it
has the same essential property the project needs — a genuinely long-tailed distribution of
co-occurring fish species in real underwater imagery with real bounding boxes — rather than a
synthetic or artificially balanced stand-in.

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

Final downloaded dataset: **1,752 unique images, 3,150 bounding-box annotations, 12 categories**
(0 downloads skipped, 0 duplicate filenames, 0 cross-split overlap).

### 2.3 Train/val/test split

Project 5 (an earlier assignment this term) required session-level splitting because its frames
came from continuous video, which would otherwise leak near-duplicate frames across splits. That
constraint does not apply here: each FathomNet image is an individually curated still from
disparate ROV dives, not a frame sampled from continuous video, so there is no near-duplicate
leakage risk and a per-image stratified split is appropriate. Each image is assigned a "primary
category" equal to the rarest category present in it, and images are split by primary category with
a fixed seed (`seed = 0`), guaranteeing every species has at least one train image and (when count
allows) at least one val/test image.

Final split (`seed = 0`): **train = 1,226, val = 263, test = 263** images. Per-species annotation
(bounding-box) counts:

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

(Counts are per-species bounding-box annotations, not unique images — one image can contain multiple
individuals of the same or different species, e.g., schooling *Merluccius productus*, which is why
totals exceed the image counts above.) The train-set annotation imbalance ratio between the largest
head species (459 boxes) and the smallest tail species (12 boxes) is ~38:1.

## 3. Methods

All four experiments fine-tune the identical `yolo11n` architecture from pretrained weights with
identical hyperparameters (20 epochs, `imgsz=640`, `batch=16`, `seed=0`, NVIDIA L40S GPU on
Northeastern Explorer HPC) and the identical fixed val/test split — they differ **only** in the
composition of the training image list.

- **baseline**: plain `train.txt` (1,226 entries), no mitigation.
- **oversampled** (Exp 1): tail-species images are repeated in the training list using
  `ceil(150 / n_c)` so every tail species reaches at least 150 training entries (repeat factors:
  Careproctus 13× [156], Rajiformes 8× [168], Lycodes 6× [150], Zoarcidae 4× [184], Chimaera 2×
  [164]; 1,862 total entries). No new pixels are created — this isolates additional gradient updates
  on existing tail examples.
- **augmented** (Exp 2): every image containing a tail-tier species generates 4 new augmented images
  (random horizontal flip, ±12° counter-clockwise rotation in pixel space with aspect-ratio-aware
  enclosing bounding boxes, and brightness/contrast jitter), adding 743 genuinely new synthetic
  images (1,969 total entries). This isolates pixel-level diversity under a uniform 5× tail
  expansion.
- **combined** (Exp 3): target-balanced oversampling (`>= 150` entries per tail class) applied on
  top of `train_augmented.txt` (2,319 total entries), bringing the rarest augmented tail classes up
  to target (Careproctus 3× → 180, Rajiformes 2× → 210, Lycodes 2× → 250) while leaving Zoarcidae
  (229) and Chimaera (410) at 1×.

### 3.1 Engineering pitfalls discovered and fixed

Four silent correctness hazards were identified and resolved during pipeline auditing:

1. **Case-sensitive concept matching**: FathomNet stores `Chimaera` box labels in lowercase
   (`"chimaera"`), causing exact matching to silently drop all 121 boxes. Matching case-insensitively
   recovered the species (1,636 → 1,752 images).
2. **Empty-hash filename collisions**: 19 distinct FathomNet images returned the empty-string
   SHA-256 hash (`e3b0c442...`); naming downloaded files by `sha256` caused those 19 images to
   overwrite one file and leaked a file across train/val/test. Switching filenames to each image's
   unique `uuid` eliminated all collisions and cross-split leakage (verified 0 duplicates, 0 overlap).
3. **Rotated bounding-box geometry**: an initial implementation of `rotate_box()` rotated boxes in
   normalized `[0, 1]` coordinates with an inverted sign for y-down image axes, misaligning boxes on
   non-square (predominantly 16:9) frames and inflating training box loss to ~1.31. Fixing rotation
   to counter-clockwise pixel-space coordinates reduced box error against PIL ground truth to
   `< 0.85 px` on 1920×1080 frames and brought epoch-20 training box loss down to `0.99–1.06`.
4. **Per-class metric misalignment**: Ultralytics' `DetMetrics.box.ap50` / `.ap` / `.r` arrays are
   ordered by `ap_class_index` rather than raw class ID. We explicitly re-index into `nc`-length
   class-ID-aligned arrays via `aligned_per_class()`, filling absent classes with `NaN` (`"n/a"`).

## 4. Results

### 4.1 Overall (macro-averaged across all 12 species)

| Experiment | val mAP50 | val mAP50-95 | test mAP50 | test mAP50-95 |
|---|---|---|---|---|
| baseline | 0.453 | 0.301 | 0.506 | 0.351 |
| oversampled | 0.479 | 0.310 | 0.539 | 0.354 |
| augmented | **0.506** | 0.317 | 0.518 | 0.339 |
| combined | 0.505 | **0.326** | **0.574** | **0.383** |

Validation mAP50-95 improves monotonically (`0.301 → 0.310 → 0.317 → 0.326`), and **combined**
achieves the best overall performance on both validation (`0.326`) and test (`0.383`, +9.0%
relative over baseline; `test mAP50 = 0.574`, +13.5% relative).

### 4.2 Head / mid / tail breakdown (test mAP50-95) — the key result

| Experiment | head | mid | tail |
|---|---|---|---|
| baseline | 0.473 | **0.433** | 0.213 |
| oversampled | 0.435 | 0.356 | **0.304** |
| augmented | 0.458 | 0.404 | 0.216 |
| combined | **0.495** | 0.418 | 0.288 |

- **Oversampling alone** yields the highest raw tail mAP50-95 (`0.304`, +42.4% over baseline), but
  causes an 8.1% drop on head (`0.435`) and a 17.8% drop on mid (`0.356`), leaving overall test
  mAP50-95 nearly unchanged.
- **Augmentation alone** preserves head/mid accuracy much better (`0.458` / `0.404`), but uniform
  5× expansion leaves the rarest tail classes under-exposed (`Careproctus` 60 entries vs. `Chimaera`
  410), resulting in minimal average tail gain (`0.216`).
- **Combined** delivers the best trade-off: it recovers nearly all of the tail improvement (`0.288`,
  +35.0% over baseline) while *improving* head performance above baseline (`0.495`, +4.6%) and
  keeping mid accuracy within 3.3% (`0.418`). See `figures/head_mid_tail_comparison.png`.

### 4.3 Per-tail-species detail (test mAP50-95)

| Species | baseline | oversampled | augmented | combined |
|---|---|---|---|---|
| Careproctus (rarest, 12 train boxes) | 0.000 | 0.388 | 0.282 | **0.464** |
| Chimaera (86 train boxes) | **0.664** | 0.578 | 0.494 | 0.612 |
| Lycodes (25 train boxes) | **0.259** | 0.223 | 0.189 | 0.245 |
| Rajiformes (21 train boxes) | 0.012 | **0.217** | 0.024 | 0.079 |
| Zoarcidae (46 train boxes) | **0.133** | 0.112 | 0.090 | 0.040 |

The clearest single finding: **Careproctus is completely undetected by the baseline model
(`mAP50-95 = 0.000`)** with only 12 training examples, yet every mitigation rescues it, peaking at
**`0.464`** under **combined** (and `0.388` under oversampling). See
`figures/failure_case_worst_tail.png` and `figures/failure_case_single.png` (baseline vs.
oversampled on held-out Careproctus test frames).

### 4.4 Confusion matrices

`figures/confusion_matrices_baseline_vs_best.png` shows column-normalized test confusion matrices
for baseline vs. oversampled (Ultralytics convention: `[predicted, true]`, where the trailing
background row shows missed detections / false negatives and the trailing background column shows
spurious detections / false positives). Oversampling raises `Careproctus` diagonal recall from
`0.00` to `0.67`, `Chimaera` from `0.94` to `1.00`, and `Lycodes` from `0.40` to `0.60`, while
making the mid-tier cost of pure repetition visible (`Antimora microlepis` `0.87 → 0.70`,
`Merluccius productus` `0.76 → 0.69`, `Sebastes` `0.45 → 0.37`).

## 5. Discussion and Limitations

- **Epoch budget and model size**: experiments ran for 20 epochs with `yolo11n`; absolute scores
  would likely improve with longer schedules or larger backbones, while the controlled comparison
  remains valid under identical budgets and random seed.
- **Small tail test counts**: tail species have 3–17 test instances each, so single-seed per-species
  metrics carry sampling variance; multi-seed repeats would further tighten error bars.
- **Data substitution**: FathomNet was used in place of the course's MarineSitu dataset because the
  available MarineSitu exports label only coarse categories rather than individual fish species;
  FathomNet preserves the species-level long-tailed underwater detection premise.

## 6. Conclusion

On this long-tailed 12-species deep-sea fish dataset, naive training fails on the rarest tail
species (mean tail `mAP50-95 = 0.213`, with `Careproctus` at `0.000`). Pure oversampling delivers
the largest raw tail gain (`0.304`, +42.4%) at a heavy cost to head/mid accuracy (-8% / -18%),
whereas uniform augmentation preserves head/mid accuracy without sufficiently boosting the rarest
species (`0.216`). Combining class-aware augmentation with target-balanced oversampling resolves
this trade-off, achieving the best overall validation (`0.326`) and test (`0.383`, +9.0% over
baseline) mAP50-95 while lifting tail accuracy by 35% (`0.288`, `Careproctus = 0.464`) and
improving head accuracy (`0.495`).

## Appendix: Reproduction

```bash
cd scripts
python3 download_fathomnet.py        # -> ../data/fathomnet_coco.json, ../data/images/
python3 build_dataset.py             # -> ../data/{train,val,test}.txt, labels/, data.yaml
python3 oversample_rare.py --in-list ../data/train.txt --out-list ../data/train_oversampled.txt --target 150
python3 augment_rare.py --in-list ../data/train.txt --out-list ../data/train_augmented.txt --seed 0
python3 oversample_rare.py --in-list ../data/train_augmented.txt --out-list ../data/train_combined.txt --target 150

python3 train_experiment.py baseline --train-list train.txt --epochs 20 --imgsz 640 --batch 16
python3 train_experiment.py oversampled --train-list train_oversampled.txt --epochs 20 --imgsz 640 --batch 16
python3 train_experiment.py augmented --train-list train_augmented.txt --epochs 20 --imgsz 640 --batch 16
python3 train_experiment.py combined --train-list train_combined.txt --epochs 20 --imgsz 640 --batch 16

python3 evaluate_compare.py          # -> ../data/*.csv, ../figures/*.png
python3 failure_case_analysis.py     # -> ../figures/failure_case_*.png
```
