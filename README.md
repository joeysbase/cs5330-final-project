# Long-Tailed Multi-Species Fish Detection in Underwater Imagery

CS5330 (Computer Vision) final project — Zhongyi Shi, Lihan Zhou.

## The problem, in plain terms

Underwater cameras on ROV surveys capture a handful of common fish species
constantly, and a bunch of rare, ecologically important species only a few
times each. If you train an object detector on that data without thinking
about it, the model basically memorizes the common species and quietly
ignores the rare ones — which is backwards, because the rare species are
usually the ones marine biologists actually care about flagging.

**Our question:** if you explicitly try to fix that imbalance during training,
how much does it actually help the rare ("tail") species — and is combining
multiple fixes better than using just one?

## The data

The course pointed us at a MarineSitu dataset, but when we actually inspected
it, both available exports only label coarse categories (one generic "Fish"
box, plus Seal/Crab/Diver) — not individual species. That doesn't work for a
species-level study, so we switched to **FathomNet** (a public deep-sea imagery
database from MBARI) and built our own dataset from it:

- 12 fish species, split into **head** (common), **mid**, and **tail** (rare) tiers
- 1,752 images, 3,150 bounding boxes
- The most common species has 459 training boxes; the rarest (*Careproctus*)
  has only 12 — a **~38:1 imbalance**
- Split into 1,226 train / 263 val / 263 test images, stratified so every
  species appears in every split

## The experiment

We trained the same detector (YOLO11n, 20 epochs, identical settings) four
times, changing only what the model sees during training:

1. **Baseline** — train as-is, no fix
2. **Oversampled** — repeat images of rare species so each one hits a minimum
   training count (the rarest species gets repeated 13x)
3. **Augmented** — generate new synthetic images of rare species (flipped,
   rotated, brightness-jittered) instead of just repeating the same ones
4. **Combined** — both of the above together

## What we found

- The baseline genuinely fails on rare species: average tail accuracy is low,
  and the rarest species (*Careproctus*) is **never detected at all**.
- Oversampling alone gives the single biggest tail-accuracy boost, but it
  comes at a real cost — it hurts accuracy on common and mid-tier species,
  because the model starts over-focusing on repeated examples.
- Augmentation alone protects the common species well, but doesn't move the
  needle much on the rarest species.
- **Combining both works best overall** — it recovers almost all of the tail
  improvement *and* actually improves accuracy on common species above the
  baseline. *Careproctus* goes from undetected to a solid detection rate.

In short: neither individual fix is enough on its own, but together they
resolve the trade-off.

## What's in this repo

| Path | What it is |
|---|---|
| `scripts/` | Data download/build, oversampling, augmentation, training, evaluation |
| `data/` | Dataset manifests (train/val/test lists, species metadata, results CSVs) — not the raw images |
| `runs/{baseline,oversampled,augmented,combined}/` | Trained weights + per-run metrics for each of the four experiments |
| `figures/` | Result charts (head/mid/tail comparison, confusion matrices, failure case) |
| `proposal.md` / `proposal.pdf` | Original project proposal |
| `report.md` | Full write-up (motivation, data, methods, results, discussion) |
| `report.pdf`, `IEEE-conference-template-062824/` | The graded report, compiled in IEEE two-column conference format |
| `presentation/` | Poster-style slide + 3-minute talk script for the final presentation |

See `report.md` for the full details (exact numbers, pitfalls we hit and fixed
along the way, and limitations).
