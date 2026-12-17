# 3-Minute Poster Talk Script

*Long-Tailed Multi-Species Fish Detection in Underwater Imagery*
Zhongyi Shi, Lihan Zhou — target length ~430 words / ~3 min at a relaxed pace.

---

**[Motivation — ~30s]**
Underwater ROV surveys produce imagery where a handful of common species dominate,
and ecologically important species show up only a handful of times. A detector
trained naively on that distribution collapses onto the common species and fails
silently on the rare ones — exactly the species marine biologists most want
flagged. Our question: how much does explicitly addressing class imbalance
improve detection of rare "tail" species, and does combining multiple
mitigation techniques beat any single one alone?

**[Data — ~30s]**
The course's MarineSitu dataset only labels coarse categories — a single
generic "Fish" class, plus Seal, Crab, Diver — so it couldn't support a
species-level study. We used FathomNet from MBARI instead, which has real
per-species bounding boxes in deep-sea imagery. We built a 12-species dataset —
1,752 images, 3,150 boxes — split into head, mid, and tail tiers. The most
common species has 459 training boxes; the rarest, Careproctus, has just 12 —
a 38-to-1 imbalance.

**[Methods — ~40s]**
We trained four identical YOLO11n models — same architecture, same 20 epochs,
same split — differing only in the training list. Baseline: no mitigation.
Oversampled: we repeat tail-species images until every tail class reaches at
least 150 training entries — Careproctus is repeated 13 times. Augmented: every
tail image generates 4 new synthetic versions through flips, rotation, and
brightness jitter — genuinely new pixels, not repeats. Combined: target-balanced
oversampling applied on top of that augmented set.

**[Results — ~50s]**
*(point at the bar chart)* Baseline tail accuracy is 0.213 mAP, and Careproctus
specifically is never detected at all — zero. Oversampling alone gives the
biggest raw tail boost, 0.304, but it costs 8% on head and 18% on mid accuracy,
because the model over-focuses on repeated examples. Augmentation alone protects
head and mid accuracy but barely moves the tail, because uniform expansion still
leaves the rarest classes under-represented. Combining both gives the best
trade-off: tail accuracy rises 35% to 0.288, while head accuracy actually
*improves* over baseline, and overall test mAP50-95 reaches 0.383 — a 9% gain.
*(point at orange callout)* And Careproctus, completely undetected at baseline,
reaches 0.464 under the combined approach.

**[Conclusion — ~20s]**
Naive training silently fails on the rarest, most ecologically important
species. Oversampling and augmentation each fix different halves of the
problem, and combining them is what actually resolves the trade-off — boosting
tail detection without sacrificing the common species.

---

### Delivery notes
- Practice out loud once with a timer — this reads at ~2:50–3:05 depending on pace; trim the methods section first if running long (it's the densest).
- Gesture at the poster during Results — that's the section the audience needs to *see*, not just hear.
- Have the exact numbers (0.213 → 0.288 tail; 0.000 → 0.464 Careproctus) memorized cold — if questions run long, those two are the ones to repeat.
- Likely question to prep for: "Why not just use more epochs / a bigger model?" → Answer: budget was fixed at 20 epochs / yolo11n across all four conditions so the comparison is controlled; absolute scores would likely rise with a longer schedule, but the *relative* ranking is the finding, not the absolute numbers.
