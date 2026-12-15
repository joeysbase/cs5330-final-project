# Final Project Proposal: Long-Tailed Multi-Species Fish Detection in Underwater Environments

**Team member:** Zhongyi Shi, Lihan Zhou

## Motivation

Underwater ecological monitoring footage, like the MarineSitu data used in Project 5, is naturally long-tailed: a handful of common species dominate the annotations while many species that matter most for conservation (rare or endangered fish) appear only a few times. A detector trained naively on this distribution tends to perform well on head classes and fail silently on tail classes — exactly the species monitoring efforts most need to track. The available MarineSitu exports (the Seattle Aquarium pier dataset and a stereo-camera dataset) only label coarse categories (e.g. a single generic "Fish" class alongside Seal/Crab/Diver/etc.), not individual fish species, so they cannot directly support a *species-level* long-tail study. FathomNet (MBARI), a public deep-sea imagery database with real per-species fish bounding-box annotations and a genuinely long-tailed distribution, is used instead as the closest available dataset that actually satisfies this project's species-level premise, while keeping the same YOLO training and dataset-splitting pipeline developed for Project 5.

## Research Question

How does class imbalance affect underwater multi-species fish detection performance, and can targeted data augmentation and oversampling strategies improve rare-species detection without degrading performance on common species?

## Approach

Using the Project 5 pipeline (`coco2yolo.py`-style conversion, Ultralytics YOLO training) extended to the FathomNet multi-species fish dataset, I will run a controlled comparison of four training configurations:

| Experiment | Method |
|---|---|
| Baseline | Original data distribution, standard YOLO training |
| Exp 1 | Rare-class oversampling (upweight images containing tail species during training) |
| Exp 2 | Class-aware data augmentation (stronger/targeted augmentation applied specifically to rare-species instances) |
| Exp 3 | Oversampling + class-aware augmentation combined |

All four will share the same stratified train/val/test split (by rarest species present per image), backbone (`yolo11n`), image size, and epoch budget, so differences in results are attributable to the imbalance-handling strategy rather than confounding factors.

## Evaluation

- Overall mAP50 and mAP50-95 per configuration
- Per-species AP and recall
- Head-species vs. tail-species performance gap, before and after each intervention
- Confusion matrices, to see which species get confused with which
- Qualitative failure-case analysis on the worst-performing tail species

## Expected Outcome

A quantified picture of how much (if any) of the head/tail performance gap each intervention closes, which strategy (oversampling, augmentation, or both) generalizes best to truly rare species, and a characterization of the failure modes that remain even after mitigation — informing whether simple data-level fixes are sufficient or whether loss-level approaches (e.g. focal loss, class-balanced loss) would be a necessary next step.
