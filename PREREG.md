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

**A3, 9 Dec 2026, after the confirmatory results below were read.** This records results and additions; it changes
no claim, falsifier or test set above.
- *Runs now in `results/`:* S seeds 0-4; R-10 / R-50 / R-200 seeds 1-5; R-1000 and R-all seeds 1-3; FT-10 / FT-50 /
  FT-200 seeds 1-4; M seeds 1-3; R-200 for 8 h seeds 1-2; the ResNet-34 encoder for R-200 and R-all (seeds 1-2) and
  S (seed 1); the four ablations, seed 1 each. Floor Plan CIS and MLSTRUCT-FP are scored for every run listed.
  Not run yet: FT seed 5, ablation seed 2, the volume curve, S seed 2 and FT-50 on the ResNet-34 encoder. They are added as they land, whichever
  way they come out.
- *Verdicts by the rules above* (computed by `analysis/stats.py`): **C1 holds** on all three home metrics.
  **C2(a) is falsified**: S leads every real arm on WAFFLE, but trails R-1000 on Floor Plan CIS and R-all on
  MLSTRUCT-FP (two of three sets). **C2(b) is falsified, narrowly**: on WAFFLE, S's seed range (3.9 points over 5
  seeds) is below R-50's (16.8) and R-200's (26.2) but not R-1000's (3.7 over 3 seeds). The claim as written
  compares ranges over different numbers of seeds, and a range grows with the number of seeds; that is a flaw of
  the claim, disclosed here, and the verdict stands as written. **C3 holds** (FT-k above R-k on CubiCasa5K and
  WAFFLE for k = 10, 50 and 200). **C4**: switching off lookalike clutter or style variety lowers every score,
  most of all at home; switching off scan damage changes little; plan sheets only is slightly better everywhere.
- *What a seed means.* For an R-k arm a seed changes the starting weights AND which k plans are drawn; for S it
  changes only the starting weights and the order of the same 50,000 sheets. The seed ranges in C2(b) therefore
  mix weight noise with data-sample noise on the real side only. This was not stated at `prereg-v1`.
- *Not pre-registered, added after reading results:* (1) a two-level bootstrap of the POOLED wall IoU difference,
  S minus arm, resampling test images (paired) and seeds within each arm, for the out-of-domain sets
  (`two_level_posthoc` in `analysis/summary.json`); (2) the third and fourth out-of-domain comparisons against the
  R-200 8 h control and the ResNet-34 arms; (3) the `home_vs_away.png` chart; (4) the same two-level bootstrap
  on the ResNet-34 encoder, S (ResNet-34) minus each real arm on that encoder (`two_level_posthoc_rn34`). They are
  reported as exploratory. Each bootstrap draws from its own generator, seeded from 20261205 and the comparison's
  name, so adding a run does not move any other interval; the intervals in this commit replace those of earlier
  drafts (never pushed), which shared one generator.
- *Infrastructure:* one scoring run read a weights file before its download had finished and failed on a corrupt
  archive; it was scored again from the complete file. No training run was re-launched.

**A4, 13 Dec 2026, after the last confirmatory results were read.** This records results; it changes no claim,
falsifier or test set above.
- *Runs added since A3:* FT-10 / FT-50 / FT-200 seed 5; the four ablations, seed 2; the volume curve (S on the
  first 2,000 and the first 10,000 sheets, seeds 1 and 2); S seed 2 and FT-50 seeds 1 and 2 on the ResNet-34
  encoder. Every training run listed in "Runs" is now in `results/`, each scored on CubiCasa5K test, CVC-FP,
  WAFFLE, Floor Plan CIS and MLSTRUCT-FP.
- *Verdicts by the rules above* (computed by `analysis/stats.py`): unchanged from A3. **C1 holds.** **C2(a) and
  C2(b) are falsified** (no run they use was added). **C3 holds** with five seeds per FT arm: k = 10, CubiCasa
  74.4 against 69.0, WAFFLE 62.9 against 41.8; k = 50, 77.2 against 74.9 and 66.8 against 53.3; k = 200, 79.2
  against 79.0 and 65.3 against 54.6. **C4**, with two seeds per ablation: switching off lookalike clutter or
  style variety lowers every score; switching off scan damage changes little; plan sheets only scores above S's
  mean on every set with both seeds; the volume curve is flat (2,000, 10,000 and 50,000 sheets within 1.2 points
  of each other on every set).
- *Not done:* the in-domain test for S named under "Test sets", 200 freshly generated sheets with seeds
  400000-400199. The sheets are built; no model has been scored on them. They will be scored for every model
  alike and reported; no claim above uses them.
- *Code:* `analysis/stats.py` now reads the volume runs (`arm_Sn<N>_s<seed>.json`) and reports them beside S as a
  variant, outside C1-C3 like the other variants. Nothing else in the analysis changed.
- *Infrastructure:* the computer that watched the notebooks restarted while two runs were still training on
  Kaggle; both finished there and were downloaded afterwards. No training run was re-launched.

**A5, 22 Dec 2026, closing the study.** This records an addition and an omission; it changes no claim, falsifier,
test set or verdict above.
- *Added, not pre-registered:* one run on a second generator (12,000 new sheets, ResNet-34 encoder, 8 hours, seed 1;
  tag `Sv5rn34`), compared with the first generator on the same encoder. The README had said its claims would be
  pre-registered before its final runs. They were not: this is a single exploratory run, and its test sets had been
  scored, and some of their drawings viewed, before the second generator was finished. Its crop zoom range and one
  damage step also differ. Difference in pooled wall IoU: CubiCasa5K +0.1, WAFFLE +0.5, Floor Plan CIS -8.9,
  MLSTRUCT-FP -4.0. No further runs are planned.
- *Not done:* the 200 held-out generated sheets (seeds 400000-400199) were built and never scored.
- *Code:* `analysis/stats.py` reads the new tag and reports it beside the other variants, outside C1-C3, with a two-level
  bootstrap against the first generator. No earlier number or interval moved.
