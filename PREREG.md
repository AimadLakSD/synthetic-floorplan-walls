# Pre-registration: generated versus real training data for floor-plan wall segmentation

Written and committed on 5 December 2026, before the results listed under "Confirmatory" were read. Tagged
`prereg-v1` in this repository; the tag's date is the proof of order. Changes after the tag go in a dated
"Amendments" section at the end, never by editing the text above it.

## Question

How much is a procedural drawing generator worth in units of labelled real floor plans, at home (the real data's
own test set) and away (drawings neither training set came from)?

## Fixed design (unchanged since the first arm, 4 Dec 2026)

- **Network and loop:** the residual U-Net of `train/train_walls.py` (28.9 M weights, from scratch), AdamW, cosine
  schedule over a fixed time budget, mixed precision, averaged weights; 5 pages x 3 crops of 512 px per step; the
  same crop sampling and damage augmentation for every arm. One Kaggle T4 per run.
- **Reading and scoring:** scales 1.0 and 0.5 averaged with a mirrored read, threshold 0.5, final weights. No
  setting is chosen on any test score. Scorers: `train/rescore.py` (CubiCasa5K, official loader), `train/arm.py`
  (CubiCasa5K, CVC-FP), `train/waffle_eval.py` (WAFFLE).
- **Arms** (`train/arm.py`):
  - `S`: 49,791 generated sheets (generator v4, seeds 300000-349999 minus the last 200), no real image.
  - `R-k`: k real CubiCasa5K training plans, k = 10, 50, 200, 1,000, all (4,199); the k plans of seed s are the
    first k of one shuffle (seed 1000 + s).
  - `FT-k`: S's weights, then k real plans at learning rate 2e-4, k = 10, 50, 200.
  - `M`: half generated, half real (all real plans) pages.
- **Budgets:** R-10 1 h, R-50 1.5 h, R-200 3 h, R-1000 6 h, R-all / S / M 8 h; FT-k as R-k.
- **Generator frozen:** generator files last changed 2 Dec 2026 21:33-21:59; the 50,000 sheets were built from that
  code on 2 Dec. It is not changed for any arm below except the pre-registered ablations, which switch whole
  ingredients off.

## What has been seen already (exploratory; reported as such)

Read before this pre-registration: S seeds 0 and 1; R-10 / R-50 / R-200 seeds 1 and 2; R-1000 seeds 1 and 2;
R-all seed 1; FT-10 / FT-50 / FT-200 seed 1. Their scores on CubiCasa5K test, CVC-FP and WAFFLE are in `results/`
and in the README. The CubiCasa5K test split has been scored by every one of these runs (and twice by the first S
run); three of its pictures were seen on 3 Dec. WAFFLE pictures have not been looked at.

Data history: the generator was shaped by looking at 40 CubiCasa5K training plans and at a private set of
production drawings (not released, not scored here). The WAFFLE segmentation benchmark (with wall masks) was
downloaded on 4 Dec 2026 at 03:25, after the generator was frozen. The WAFFLE image collection without masks had
been on disk since 20 Nov 2026 as part of a dataset catalogue.

## Claims and what would falsify them

Scores are wall IoU (pooled over a test set unless stated). "Mean" is over seeds.

- **C1, exchange rate at home.** On CubiCasa5K test and on CVC-FP, the mean of S lies between the means of R-10 and
  R-200. Falsified if S's mean is above R-200's or below R-10's on either set.
- **C2, stability away from home.** On out-of-domain sets (WAFFLE and the extra sets below): (a) S's mean is above
  the mean of every R-k; (b) S's seed range is smaller than the seed range of R-50, R-200 and R-1000. Falsified if
  (a) fails on two or more of the out-of-domain sets scored, or if (b) fails on WAFFLE.
- **C3, the recipe.** For k = 10, 50, 200, FT-k's mean is above R-k's mean both on CubiCasa5K test and on WAFFLE.
  Falsified if FT-k loses on either set for two or more of the three k.
- **C4, the mechanism (exploratory).** Which generator ingredient, switched off, lowers S's out-of-domain score most.
  Reported whichever way it comes out; no threshold.

## Confirmatory runs (results not read when this was written)

Round 2 (pushed 4-5 Dec, still training or queued): R-10 / R-50 / R-200 seed 3; R-1000 seed 3; R-all seeds 2 and 3;
FT-10 / FT-50 / FT-200 seeds 2 and 3; M seeds 1, 2 and 3.

Round 3 (not started):
- Seeds: S seeds 2, 3, 4; R-10 / R-50 / R-200 seeds 4 and 5; FT-10 / FT-50 / FT-200 seeds 4 and 5.
- Budget control: R-200 trained for 8 h (instead of 3 h), seeds 1 and 2.
- Pretrained-encoder check: the same decoder on an ImageNet-pretrained ResNet-34 encoder; arms S, R-200, R-all,
  FT-50; seeds 1 and 2; same budgets.
- Generator ablations (each a rebuilt 50,000-sheet set from the same seeds, then one 8 h run, seeds 1 and 2): no
  lookalike clutter; one wall style only; no print / scan damage; plan sheets only.
- Volume: S trained on the first 2,000 and the first 10,000 sheets of the same set, seeds 1 and 2.

## Test sets

- In-domain for the real arms: CubiCasa5K test (400 plans). In-domain for S: 200 freshly generated sheets with
  seeds 400000-400199 (generator v4, never trained on).
- Near domain: CVC-FP (122 plans).
- Out of domain: WAFFLE segmentation benchmark (110 plans); Floor Plan CIS (500 plans, Zenodo record 17871080);
  MLSTRUCT-FP (if access is granted); R3D test split (53 plans). These extra sets are downloaded after this tag and
  scored once per frozen model; their pictures are not browsed.
- Wall convention: the walls-only mask is the headline where a set separates openings; the "openings counted as
  wall" variant is reported alongside.

## Analysis (fixed now)

- Per arm and test set: mean, minimum and maximum over seeds; every run shown as a dot in the figures.
- 95% bootstrap intervals over test images (2,000 resamples) for each run, and for the difference S minus R-k on
  the same images (paired).
- Exchange rate: the number of real plans at which the log-linear interpolation of the R-k means crosses S's mean,
  with an interval from resampling seeds.
- Effective robustness: x = in-domain score, y = out-of-domain score, one point per run; a line fitted on the R-k
  runs only; the vertical distance of S, FT and M runs to that line is reported.
- Nothing is dropped: failed runs are listed with the reason; a run is re-launched only for an infrastructure fault
  (no GPU, quota, crash before the first snapshot) and that is recorded.

## Amendments

**A1, 5 Dec 2026, about 16:00 UTC, before any confirmatory result was read.** C1 named "CVC-FP" without saying which
of its two metrics. Running `analysis/stats.py` on the exploratory runs showed that the choice matters: on ink pixels
S's mean (87.4) is just below R-10's (87.7), on all pixels it lies between R-10 and R-200. To avoid choosing after
seeing, C1 is judged on BOTH CVC-FP metrics (ink pixels, mean per plan; all pixels, mean per plan), and on CubiCasa5K
test: failing any one of the three counts as failing C1. The analysis script and its summary are added in the same
commit. (Exploratory status: on CVC-FP ink pixels C1 currently fails by 0.3 points.)

**A2, 5 Dec 2026, about 19:00 UTC, before any model was scored on MLSTRUCT-FP or on R3D.**
- *R3D is dropped:* its labels and images are no longer downloadable (every published link returns 404); it is
  replaced by nothing.
- *MLSTRUCT-FP protocol:* full-size floors are 6,000-9,500 px wide, too large to score every model at full size, so
  the evaluation set is fixed now as every 4th floor by floor id among floors with an image (239 floors), each
  resampled to 50 px per metre (a 20 cm wall is 10 px), walls only. The mapping from the dataset's metre coordinates
  to pixels follows its official loader and was checked by number on 12 floors and by eye on one. Labels stop at
  doors and windows, and some light partitions carry no label, so recall is reported next to IoU and precision is a
  lower bound. Code: `train/prep_mlstruct.py`, scorer `train/extra_eval.py` (set `mlstruct`).
- *Floor Plan CIS:* scored on all 500 plans (the dataset's own splits are reported as well).

**Erratum, 5 Dec 2026.** The clock times written inside A1 ("about 16:00 UTC") and A2 ("about 19:00 UTC") are wrong. The
commit times are the record: A1 at 15:13 UTC (commit 18bf71c), A2 at 17:00 UTC (commit a02de0a). Both still precede the
results they concern.
