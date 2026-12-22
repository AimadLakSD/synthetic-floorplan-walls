# Synthetic floor-plan walls

A wall segmenter for floor plans that was trained **only on drawings made by a program**: no real drawing, no
pretrained weights. This repository holds the drawing generator, the training code, the weights, the scoring,
and a controlled comparison with the same network trained on real, hand-labelled plans.

The question behind it: how many labelled real plans is the generator worth? The controlled answer (same
network, same training, only the data changed; 5 seeds of the generated-only model, 3 to 5 per real-data arm;
claims fixed in advance in [`PREREG.md`](PREREG.md)). The study is closed as of 22 Dec 2026; the five-minute version is
[`NOTE.md`](NOTE.md):

- **At home, 50,000 generated sheets are worth about 19 real plans** (interval 14 to 23): on the CubiCasa5K
  test split, that is where the same network trained on real CubiCasa5K plans catches up.
- **Away from home, it depends on the set.** On WAFFLE (plans collected from the internet) the generated-only
  model beats every real-data arm, all 4,199 plans included: 68.0 against 57.9. On Floor Plan CIS it is level
  with all real plans (70.2 against 70.9) and worth about 680 of them. On MLSTRUCT-FP it is worth about 125 and
  loses to 1,000 or more (46.2 against 51.8). The pre-registered claim that it would lead everywhere away from
  home is **falsified**.
- **Generated first, then a few real plans, is the best recipe tried.** Fine-tuning the generated-only model on
  10, 50 or 200 real plans beats the same number of real plans alone, at home and on WAFFLE (pre-registered,
  holds on five seeds; at home the gain is 5.4 points with 10 plans and 0.2 with 200). Half generated and half
  real pages scores 79.3 at home and 69.9 on WAFFLE.
- **Real-only runs are unstable away from home.** With 200 real plans, five seeds scored between 40.9 and 67.0
  on WAFFLE while staying within 1.1 points of each other at home. The generated-only seeds span 3.9 points.
- **An ImageNet-pretrained encoder does not change the picture.** On a pretrained ResNet-34, the generated-only
  model (two seeds) scores 72.1 on WAFFLE against 61.1 for all real plans, and 71.2 against 73.3 on Floor Plan
  CIS; two seeds of 200 real plans land 14.7 points apart on WAFFLE (52.9 and 67.6).
- **What carries it: clutter and style variety.** A generator without lookalike clutter, or with one wall style,
  loses up to 44 points; without scan damage it loses almost nothing; without the construction and services
  sheets it gains 1 to 3 points on every set (two seeds each, exploratory).
- **More sheets do not help.** The first 2,000 generated sheets, the first 10,000 and all 50,000 score within
  1.2 points of each other on every test set, at the same 8-hour budget (two seeds each).
- **A second, richer generator did not help.** Level on CubiCasa5K and WAFFLE, 8.9 points worse on Floor Plan CIS and 4.0
  worse on MLSTRUCT-FP (one seed, not pre-registered; see "A second generator").

![A U.S. Army standard design floor plan with predicted walls tinted red and door and window openings tinted blue](examples/us_army_standard_design_walls.jpg)
<sub>A U.S. Army Corps of Engineers standard design floor plan (US federal work, rendered at 300 dpi), read by the
synthetic-only model: walls in red, door and window openings in blue. It never saw a real drawing in training.
Mistakes you can see: the heavy dashed line across the middle is read as a wall with openings, and some window
runs are marked in broken pieces (zoomed under "Limits").</sub>

## What it does

- **`build.py`** draws sheets: 1 to 3 floor plans in one office's drawing style, the clutter a real sheet carries
  (dimensions, grids, furniture, stairs, tags, title blocks, services lines), then print and scan damage. Every
  sheet comes with an exact label image.
- **`train/train_walls.py`** trains a residual U-Net (28.9 M weights) on those sheets from scratch.
- **`predict.py`** marks walls and openings on any plan image.
- **`train/rescore.py`, `train/baseline_eval.py`, `train/waffle_eval.py`, `train/extra_eval.py`** score a model
  on five public benchmarks with one pipeline, and score the public CubiCasa5K model the same way.
- **`train/arm.py`** runs one arm of the controlled comparison (generated, real, fine-tuned, mixed; optional
  ResNet-34 encoder); **`build.py --ablate`** switches one generator ingredient off.

![Three synthetic sheets, each shown beside its label image](examples/synthetic_sheets.jpg)
<sub>Three generated sheets (left) and their labels (right): wall red, window blue, door green, column purple,
railing yellow. Seeds 300008, 300011 and 300020; the full-size files are in `examples/`.</sub>

![Twelve crops of generated sheets, each in a different drawing look](examples/generator_variety.jpg)
<sub>Twelve generated sheets, one crop each, in different drawing looks: wall styles from solid black to single
line, colour and grey plots, a services sheet with the plan faded underneath, an inverted print, paper tone,
skew and blur. Each crop is the window with the most wall in it, picked from the sheet's own label. Built with
`build.py` (seeds 500000 to 500047) and `scripts/make_generator_grid.py`. It shows the range of looks, not how
often each is drawn, and not how well the model reads them.</sub>

## Results

Every pre-registered training run is in (13 December 2026). One pre-registered score was not done: every model
on 200 held-out generated sheets (see "What this does not check"). The claims were fixed in advance in
[`PREREG.md`](PREREG.md) (tag `prereg-v1`, 5 Dec); amendments A3 to A5 record what came in since and what was
added after reading it. Every number below is printed by
`analysis/stats.py` into [`analysis/summary.md`](analysis/summary.md) from the files in `results/`.

The models, all scored by one pipeline on their final weights:

- **Generated sheets only (S)**: the U-Net trained 8 hours on one T4 on 49,791 generated sheets. Five seeds;
  seed 0 is the released weights.
- **Same network, real plans (R-k)**: the same U-Net, loop, augmentation, reading and scoring, trained on k real
  CubiCasa5K training plans, k = 10, 50, 200, 1,000 and all 4,199, for 1, 1.5, 3, 6 and 8 hours (fixed in advance
  by size). Five seeds for k up to 200, three above. A seed draws a different set of k plans.
- **Generated, then real (FT-k)**: S's weights fine-tuned on k real plans; and **half and half (M)**: every
  batch half generated, half real (all plans). Five and three seeds.
- **Public CubiCasa model**: the pretrained model from the
  [CubiCasa5K repository](https://github.com/CubiCasa/CubiCasa5k), a different, larger network, raw segmentation
  with its four-rotation averaging. A reference only.

The six test sets: CubiCasa5K test (home of the real-data arms), CVC-FP (122 Spanish plans), and three sets no arm
trained on: WAFFLE (110 plans of buildings worldwide, from Wikimedia Commons), Floor Plan CIS (500 real-estate
plans) and MLSTRUCT-FP (239 floors of Chilean multi-unit buildings, every 4th floor, resampled to 50 px per metre).

| Test set | Metric | Generated sheets only (5 seeds) | Same network, all 4,199 real plans (3 seeds) | Public CubiCasa model |
|---|---|---|---|---|
| CubiCasa5K test, 400 plans | wall IoU, pooled | 71.3 | **82.0** | 74.4 (its paper reports 73.0) |
| Same, scored at the original image size | wall IoU, pooled | 69.2 | **79.2** | 72.3 |
| CVC-FP, 122 plans, ink pixels only | Jaccard, mean per plan | 87.1 | **92.0** | 85.1 (86.1 with its openings cut out) |
| CVC-FP, all pixels | wall IoU, mean per plan | 82.4 | **85.4** | 62.2 (72.9 with its openings cut out) |
| WAFFLE, 110 plans | wall IoU, pooled | **68.0** | 57.9 | 49.9 (the WAFFLE paper reports 48.8) |
| Same | wall IoU, mean per image | **59.1** | 48.4 | 43.4 |
| Floor Plan CIS, 500 plans | wall IoU, pooled | 70.2 | 70.9 | not scored |
| MLSTRUCT-FP, 239 floors | wall IoU, pooled | 46.2 | **51.8** | not scored |

![Bar chart of the three models on six test sets: the all-real-plans model is highest everywhere except WAFFLE, where the generated-only model leads; on Floor Plan CIS the two are within a point](examples/scores_by_test_set.png)
<sub>The table above as bars: blue is the mean of 5 generated-only seeds, orange the mean of 3 seeds of the same
network on all real plans (same loop and 8-hour budget; only the data differs), grey a different network shown for
scale. It does not show seed spread; that is in the next chart.</sub>

### How many real plans the generator is worth

Mean over seeds, wall IoU (CVC-FP mean per plan, the rest pooled). Seed-by-seed minimum and maximum are in
`analysis/summary.md`.

| Training data | Seeds | CubiCasa5K test | CVC-FP ink | CVC-FP all px | WAFFLE | Floor Plan CIS | MLSTRUCT-FP |
|---|---|---|---|---|---|---|---|
| 10 real plans | 5 | 69.0 | 85.6 | 77.3 | 41.8 | 49.4 | 37.8 |
| 50 real plans | 5 | 74.9 | 90.4 | 82.2 | 53.3 | 57.1 | 43.9 |
| 200 real plans | 5 | 79.0 | 91.0 | 83.5 | 54.6 | 63.6 | 47.4 |
| 1,000 real plans | 3 | 81.4 | 91.7 | 84.6 | 57.3 | **72.2** | 50.2 |
| all 4,199 real plans | 3 | **82.0** | **92.0** | **85.4** | 57.9 | 70.9 | **51.8** |
| **50,000 generated sheets** | 5 | 71.3 | 87.1 | 82.4 | 68.0 | 70.2 | 46.2 |
| generated, then 10 real | 5 | 74.4 | 88.3 | 81.2 | 62.9 | 63.8 | 45.1 |
| generated, then 50 real | 5 | 77.2 | 90.1 | 82.6 | 66.8 | 65.8 | 50.2 |
| generated, then 200 real | 5 | 79.2 | 91.3 | 83.8 | 65.3 | 66.9 | 51.2 |
| half generated, half real (all) | 3 | 79.3 | 91.0 | 84.9 | **69.9** | 71.6 | 50.6 |

How many real plans the 50,000 generated sheets match (log-linear interpolation between the real-data means;
interval from resampling seeds):

| CubiCasa5K test | CVC-FP ink | CVC-FP all px | WAFFLE | Floor Plan CIS | MLSTRUCT-FP |
|---|---|---|---|---|---|
| 18.7 (14.2 to 22.8) | 16.8 (10.6 to 24.6) | 59.9 (39.6 to 110.9) | more than all 4,199 | 684 (466 to 881) | 125 (35 to 322) |

![Six small charts, one per test set: score against the number of real training plans on a log scale, with the generated-only model as a dashed line and the fine-tuned models as diamonds](examples/real_data_curve.png)
<sub>Score against the number of real training plans, one panel per test set. Orange: real plans only (large
dots the mean, small dots single seeds). Dashed blue: generated sheets only, with the band spanning its five
seeds. Diamonds: generated sheets, then fine-tuned on that many real plans. Read where the orange line crosses the
dashed one. It does not show training budgets, which grow with the number of plans (1 to 8 hours).</sub>

Read it this way:

- **At home the generator is worth about 19 real plans.** Ten real plans fall below it, fifty rise above it.
- **Away from home it is worth far more, and how much depends on the set**: about 125 plans on MLSTRUCT-FP,
  about 680 on Floor Plan CIS, and more than all 4,199 on WAFFLE.
- **Generated first, then a few real plans** beats the same real plans alone at home and away. At 50 plans it
  gains 2.3 points at home and 13.5 on WAFFLE.
- **Half and half** is the best on WAFFLE (69.9), within 2.7 points of the best at home, and close to the best on
  the other two away sets.

### Home score does not predict away score

![Scatter plot: CubiCasa5K test score against WAFFLE score, one dot per run; the real-only runs scatter around a fitted line, the generated-only, fine-tuned and mixed runs all sit above it](examples/home_vs_away.png)
<sub>One dot per run (44 runs). The dotted line is fitted on the 21 real-only runs. The generated-only runs sit
19.4 to 22.9 points above it, the mixed runs 14.3 to 15.4, the fine-tuned runs 5.9 to 19.2. WAFFLE only; the same
view for the other two away sets is in `analysis/summary.json`.</sub>

The real-only runs are the unstable ones. With 200 real plans, five seeds land within 1.1 points of each other at
home (78.4 to 79.5) and between 40.9 and 67.0 on WAFFLE. With 50 plans: 45.0 to 61.8. The five generated-only
seeds span 3.9 points on WAFFLE (65.7 to 69.5). Part of the real-data spread is which plans a seed draws, not only
the starting weights (see "What this does not check").

### Is the WAFFLE lead larger than the noise?

Not pre-registered (amendment A3): the pooled wall IoU difference, generated only minus each arm, with a 95%
interval from resampling the test images (paired) and the seeds of each arm together.

| Generated only minus | WAFFLE | Floor Plan CIS | MLSTRUCT-FP |
|---|---|---|---|
| 200 real plans | +13.4 (+1.3 to +27.2) | +6.6 (+3.2 to +10.2) | -1.2 (-4.1 to +1.4) |
| 1,000 real plans | +10.7 (+2.7 to +18.4) | -2.0 (-4.3 to -0.2) | -4.0 (-7.7 to -1.0) |
| all 4,199 real plans | +10.1 (+3.0 to +17.0) | -0.8 (-3.4 to +1.5) | -5.6 (-8.2 to -3.2) |
| half and half | -1.9 (-6.0 to +2.1) | -1.4 (-3.5 to +0.7) | -4.4 (-6.8 to -2.5) |

On WAFFLE the lead over every real-data arm stays above zero. On Floor Plan CIS the generated-only model is level
with all real plans and behind 1,000. On MLSTRUCT-FP it is behind 1,000 and all 4,199.

### Two controls

- **Training time.** R-200 trained for 8 hours instead of 3 (two seeds): 81.5 at home (from 79.0), 70.4 on Floor
  Plan CIS (from 63.6), 49.5 on MLSTRUCT-FP, and 53.1 on WAFFLE, its two seeds at 42.8 and 63.4. The longer
  budget lifts the home score and CIS; it does not lift WAFFLE or calm its seeds.
- **A pretrained encoder.** The same decoder on an ImageNet-pretrained ResNet-34, budgets as in the main arms
  (200 real plans 3 hours, the other two 8 hours); mean over seeds, lowest and highest seed in brackets:

  | ResNet-34 encoder | Seeds | CubiCasa5K test | WAFFLE | Floor Plan CIS | MLSTRUCT-FP |
  |---|---|---|---|---|---|
  | 200 real plans | 2 | 81.1 | 60.2 (52.9, 67.6) | 72.1 (69.8, 74.4) | 50.8 (49.5, 52.1) |
  | all 4,199 real plans | 2 | 82.7 | 61.1 (59.9, 62.4) | 73.3 (72.3, 74.4) | 53.6 (52.8, 54.3) |
  | 50,000 generated sheets | 2 | 73.7 | 72.1 (71.8, 72.5) | 71.2 (71.0, 71.3) | 51.2 (50.4, 51.9) |
  | generated, then 50 real plans | 2 | 78.4 | 69.6 (68.1, 71.0) | 70.2 (68.8, 71.5) | 50.2 (48.6, 51.7) |

  Pretraining lifts the generated-only model on every set (against the mean of its five random-start seeds: +2.4
  at home, +4.1 on WAFFLE, +1.0 on CIS, +5.0 on MLSTRUCT-FP) and leaves the comparison as it was. It leads both
  pretrained real arms on WAFFLE, by 11.9 points over 200 plans (interval +1.8 to +24.6) and 11.0 over all of them
  (+5.6 to +16.1); it trails all real plans on CIS by 2.2 (-4.1 to -0.6); on MLSTRUCT-FP it is level with 200
  plans (+0.3, -2.0 to +2.7) and behind all of them (-2.4, -4.5 to -0.5). On the home-versus-away chart above its
  two seeds would sit 22.3 and 23.4 points over the real-only line, as the random-start seeds do (19.4 to 22.9).
  Fine-tuned on 50 real plans, the pretrained model scores 1.2 points higher at home and 2.8 higher on WAFFLE than
  the random-start fine-tune. The two pretrained 200-plan seeds land 14.7 points apart on WAFFLE: pretraining does
  not calm the real-only seeds. Post hoc; the intervals resample the test images and the seeds of both arms.

### What carries it: the generator, one ingredient off at a time

Each row is a new set of 50,000 sheets from the same seeds with one ingredient switched off, then 8-hour runs
(two seeds each, mean shown; exploratory, C4).

| Generator | CubiCasa5K test | WAFFLE | Floor Plan CIS | MLSTRUCT-FP |
|---|---|---|---|---|
| Full (mean of 5 seeds) | 71.3 | 68.0 | 70.2 | 46.2 |
| No lookalike clutter | 50.0 | 61.2 | 51.5 | 28.7 |
| One wall style | 34.2 | 66.2 | 50.1 | 2.4 |
| No print or scan damage | 70.3 | 68.8 | 66.8 | 47.1 |
| Plan sheets only (no construction or services sheets) | 72.1 | 70.2 | 72.8 | 48.6 |

- **Clutter and style variety carry it.** Without the things that look like walls but are not, the model loses
  7 to 31 points; with one wall style it collapses on MLSTRUCT-FP (2.4) and at home (34.2).
- **Scan damage barely matters** on these sets (within 3.4 points either way).
- **The construction and services sheets cost a little here.** Without them the model is 0.8 to 2.6 points
  better on every set, and both seeds are above the full generator's mean on every set. These benchmarks are
  simple plans; the denser sheets were meant for a kind of drawing no public benchmark covers.

### How many generated sheets are needed

The same full generator, trained on the first 2,000 or the first 10,000 of its sheets instead of all of them,
for the same 8 hours (two seeds each; pre-registered, reported under C4).

| Generated sheets | Seeds | CubiCasa5K test | CVC-FP ink | WAFFLE | Floor Plan CIS | MLSTRUCT-FP |
|---|---|---|---|---|---|---|
| 2,000 | 2 | 71.1 | 87.0 | 69.1 | 69.3 | 47.3 |
| 10,000 | 2 | 71.1 | 86.6 | 66.8 | 71.3 | 46.8 |
| 50,000 | 5 | 71.3 | 87.1 | 68.0 | 70.2 | 46.2 |

Every difference is within 1.2 points, less than the 50,000-sheet model's own seed spread on the away sets
(3.9 to 5.8 points). Past 2,000 sheets, adding more of the same does not move any score; what the sheets show
matters more than how many there are.

### A second generator

After the runs above I rebuilt the generator from what real drawings show: over a thousand public drawings were read and
tagged, and the new version adds sheet types (permit, marketing, evacuation, historic, wall-free pages), wall styles,
lettering treatments, trade layers and many things that are not walls. One model (ResNet-34 encoder, 8 hours, seed 1)
was trained on 12,000 of its sheets and scored like the others.

| Generated sheets only, ResNet-34 | Seeds | CubiCasa5K test | CVC-FP all px | WAFFLE | Floor Plan CIS | MLSTRUCT-FP |
|---|---|---|---|---|---|---|
| First generator | 2 | 73.7 | 83.2 | 72.1 | 71.2 | 51.2 |
| Second generator | 1 | 73.9 | 81.4 | 72.6 | 62.3 | 47.2 |
| Difference (95% interval) | | +0.1 (-0.7 to +1.1) | -1.8 | +0.5 (-4.4 to +5.7) | -8.9 (-10.7 to -7.0) | -4.0 (-6.1 to -1.9) |

- **It did not improve on the first one.** The losses are mostly missed walls: on Floor Plan CIS it finds 66% of the wall
  area against 78%.
- **Likely cause on Floor Plan CIS, not tested by a run:** 95% of the lost wall area is on the 222 plans with mid-grey
  walls. In a sample of sheets on light paper, plain mid-grey areas were wall 99% of the time in the first generator and
  15% in the second, where terraces, roads and neighbouring buildings are grey too. No cause was found for MLSTRUCT-FP.
- **This is not a blind test.** The second generator was designed knowing the first one's scores here, after looking at
  CubiCasa5K training and validation plans, the scored MLSTRUCT-FP floors and other drawings, some of them private; test
  drawings had been viewed by then.
- **It is not only the sheets that changed.** The crop zoom range was moved (0.12 to 1.2 instead of 0.3 to 2.5) because the
  new sheets have thicker walls in pixels, and a damage step that could erase labelled walls was fixed.
- The interval resamples images and the first generator's two seeds; it cannot include the second one's seed noise.
  The second generator's code is not in this repository; its result files are (`results/arm_Sv5rn34_s1*.json`).

### The pre-registered claims

| Claim | What it said | Status |
|---|---|---|
| C1 | At home, S lies between R-10 and R-200 | **Holds** on CubiCasa5K and both CVC-FP metrics |
| C2(a) | Away from home, S beats every R-k | **Falsified**: holds on WAFFLE, fails on Floor Plan CIS and MLSTRUCT-FP |
| C2(b) | S's seed spread on WAFFLE is below R-50's, R-200's and R-1000's | **Falsified, narrowly**: 3.9 points against 16.8, 26.2 and 3.7 (R-1000 has 3 seeds, S has 5) |
| C3 | FT-k beats R-k at home and on WAFFLE, k = 10, 50, 200 | **Holds** for all three (five seeds; at k = 200 by 0.2 at home) |
| C4 | Which ingredient matters most (no threshold) | Clutter and style variety; scan damage little; plan sheets only slightly better; 2,000 sheets as good as 50,000 |

### What this does not check

- **What a seed means.** A seed of a real-data arm changes the starting weights and which plans are drawn. A
  seed of the generated-only arm changes only the weights and the order of the same 50,000 sheets. The spreads
  compare those two different things.
- **Budgets.** The real-data arms below all plans trained for less time (1 to 6 hours), fixed in advance by
  size. The R-200 8-hour control shows the budget matters at home and on CIS. The other small arms have no such
  control yet.
- **Pretraining.** Every main arm starts from random weights. The ResNet-34 check (above) has two seeds per arm
  and fine-tunes on 50 plans only.
- **Ablations and volume: two seeds each.** Seed-to-seed spread for S is about 4 points on WAFFLE, so the small
  differences (scan damage, sheet count) are within noise. Plan sheets only is ahead on both seeds on every set, but by
  less than that spread on WAFFLE.
- **The volume runs reuse the first 2,000 or 10,000 sheets** of the same 50,000; they are not a fresh draw.
- **The held-out generated sheets were not scored.** The pre-registration names 200 freshly generated sheets (seeds
  400000 to 400199, never trained on) as the generated-only model's own home test. They were built, but no model was
  scored on them before the study closed. No claim uses them.
- **Significance is post hoc.** The intervals in "Is the WAFFLE lead larger than the noise?" were added after the
  results were read.
- **Why WAFFLE differs.** "Least like CubiCasa" is a judgement by eye (churches, castles, houses and stations in
  many drawing styles), not a measured distance.
- **Labels of the away sets.** MLSTRUCT-FP wall rectangles stop at doors and windows and some light partitions
  carry none, so its precision is a lower bound (recall is in the result files). Floor Plan CIS walls have openings
  cut out; all 500 plans are scored, its own train / valid / test split is in the result files.
- **Two label conversions on CubiCasa5K.** Seed 0's CubiCasa score comes from the training notebook's own label
  conversion; every other run's from the dataset's official loader. The two label sets agree at 99.5 IoU on the
  test split (`results/run2_official_labels.json`).
- **The public model is a different network**, fed shrunken images where a page would not fit in memory (49 of
  the 400 CubiCasa test plans and 113 of the 122 CVC-FP plans, reduced to 4 megapixels). It is a reference, not
  part of the controlled comparison.
- **The CubiCasa test split is scored by every arm**, and I had seen three of its pictures
  when the first generator's runs were scored. No setting or weight was chosen from a test score: every arm is scored on its final weights.
- **Construction-document sheets.** The six test sets are mostly marketing-style plans. The generator is aimed at
  denser production sheets, and I know of no public benchmark with wall labels for those. I checked a private set
  of production drawings; it cannot be shown and is not reported here.
- **The published figures** (73.0, 48.8) are quoted from the papers, not re-derived.

### The first run had a bug

Run 1 computed the cross-entropy on half-precision values over about 3.9 million pixels per batch; the pixel
count overflows, the loss reads NaN and its gradient is zero. The model trained on the Dice term alone and learnt
to put every wall in the "window" class. Its scores are kept in `results/run1_bug_synthetic.json` (64.8 on
CubiCasa test with openings counted as wall; 0.0 on walls alone, which is how the bug was found). The fix is in
`train_walls.py`: cross-entropy on full-precision values, and training stops if the loss is not finite. Run 2
repeated the same protocol on the same data. Both runs are reported.

## Quick start

```bash
git clone https://github.com/pipo-x/synthetic-floorplan-walls
cd synthetic-floorplan-walls
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# weights (58 MB) from the release page
mkdir -p weights
curl -L -o weights/walls_synthetic_run2.pt \
  https://github.com/pipo-x/synthetic-floorplan-walls/releases/download/v1/walls_synthetic_run2.pt

# mark walls on your own plan (PNG or JPEG)
python predict.py weights/walls_synthetic_run2.pt your_plan.png --out out/

# draw 20 sheets with their labels
python build.py sheets --n 20 --seed0 0 --workers 4 --thumbs

# redraw the three charts and the statistics from the result files (needs matplotlib)
python scripts/make_figures.py
python analysis/stats.py
```

`predict.py` writes `<name>_walls.png`, `<name>_openings.png` and `<name>_overlay.jpg`. On a large construction
sheet, `--scales 0.5` is faster and often enough. It runs on CPU, on a CUDA GPU or on Apple silicon
(`--device mps`).

`build.py` writes, for page seed `s`: `pages/s.jpg` (the sheet), `pages/s_lab.png` (the labels) and
`pages/s_kind.png` (which lookalike each non-wall mark is), plus one JSON line per page in `index.jsonl`. A page
is drawn from its seed alone. Lettering uses the fonts installed on the machine, so the same seed gives the same
page only on the same kind of machine.

Label values: 0 paper, 1 wall, 2 window in a wall, 3 door in a wall, 4 column, 5 curtain wall, 6 railing,
7 low or site wall, 8 wall to be demolished.

## How it works

**The generator.** A sheet is one of three kinds: a simple plan (marketing style), a construction sheet (title
strip, grid, tags, fire-rating lines) or a services sheet (the architecture faded to an underlay, with pipes,
sprinklers and callouts over it). Buildings are apartments, houses, offices, multi-unit blocks with corridors
and basement car parks; footprints are boxes, L, T, U, Z and plus shapes with bays, curved facades, chamfers and
angled wings. Walls are drawn in the styles offices use: solid black, grey, outline, outline with a material
hatch, layered exterior walls, single line, renovation colours, hand sketch. Everything that looks like a wall
but is not one (dimension lines, grid lines, stairs, counters, furniture, borders, tables, revision clouds) is
drawn too and never labelled wall. Then the page is damaged the way prints and scans are: paper tone, blueprint,
skew, ink spread or thinning, toner dropout, halftone, folds, stamps, 1-bit scanning, blur, JPEG.

**The data.** 50,000 sheets, seeds 300000 to 349999, built by four CPU notebooks on Kaggle
(`kaggle/make_kernel.py`). The last 200 are held out as a synthetic check (wall IoU 83.6 there).

**Training.** Each step takes 5 pages and 3 crops of 512 px from each, cut at a random zoom (0.3x to 2.5x) and
centred on a wall 70% of the time, turned, flipped and damaged again. Loss: cross-entropy plus Dice on
wall-with-openings. AdamW, cosine schedule over a fixed time budget of 8 hours, mixed precision, averaged weights.
23,566 steps on one T4.

**Reading a page.** Tiles of 768 px with overlap, at full and half size, plus a mirrored read, averaged;
threshold 0.5. These settings were fixed before any real image was scored.

**Scoring.** CubiCasa5K labels come from the dataset's own loader (wall = room class 2, which runs through doors
and windows), one confusion matrix pooled over the 400 test plans. CVC-FP uses its per-image Jaccard on ink
pixels, and I add an all-pixel IoU. WAFFLE uses its wall masks, pooled over the 110 images.

## Data and licences

- **Code and weights in this repository:** [Apache-2.0](LICENSE). The weights were trained on generated sheets
  only, so no dataset licence attaches to them. They are stored in half precision (58 MB); the reported scores
  were measured in full precision, and on a test crop the two differ by at most 0.006 in probability.
- **Benchmarks are not included** and keep their own terms: CubiCasa5K (CC BY-NC 4.0), CVC-FP (see its
  site for terms), WAFFLE (I found no licence stated when I downloaded it), Floor Plan CIS (CC BY 4.0, Zenodo
  record 17871080), MLSTRUCT-FP (by request from its authors; see its repository).
  `train/prep_mlstruct.py` builds the MLSTRUCT-FP evaluation subset from your own copy. The scripts download CubiCasa5K and CVC-FP from
  their public homes; WAFFLE you fetch yourself.
- **The official CubiCasa5K code and pretrained weights** are downloaded at run time for the baseline, not
  copied here. They are non-commercial.
- **What shaped the generator:** I designed it by looking at 40 plans from the CubiCasa5K training split and at a
  private set of production drawings. None of those drawings, or anything traced from them, is in the generator
  or its output.
- **Example pictures:** the generated sheets and the twelve-look grid are this repository's own output. The real
  sheet at the top, and the zooms under "Limits", are a U.S. Army Corps of Engineers standard design, a US federal
  work. The three charts are drawn from `results/` by `scripts/make_figures.py`. No picture from CubiCasa5K, CVC-FP
  or WAFFLE is shown.

## Limits

- The model marks wall-like things on any drawing, including sections and details. It does not know whether a
  page is a floor plan.
- On the one real construction sheet shown above, its mistakes are a heavy dashed line and some window runs. I
  have not measured how common those are.

![Three zooms of the U.S. Army plan with the model's walls: toilets and kitchen traced correctly, a heavy dashed line read as a wall, a run of windows split between wall and opening](examples/prediction_zooms.jpg)
<sub>Zooms at the sheet's full resolution (3,427 x 4,642 px), with a map of where each sits. 1: walls and door
openings traced, the thin toilet partitions not marked. 2: a heavy dashed line read as a wall, its gaps as
openings. 3: several window panes split between wall and opening. One sheet read once, the settings as scored;
drawn by `scripts/make_prediction_zooms.py` from `predict.py`'s overlay. It does not show how often either
mistake happens elsewhere.</sub>

- **The study is closed** (`train/arm.py`, `kaggle/make_arm_kernel.py`, results above). The first generator and its
  weights stay as the released version.
- **If someone picks this up:** balance how often each grey, hatch and line style means "wall" and "not wall" before
  adding more kinds of clutter, and test on a labelled set nobody has looked at.

## Credits

- CubiCasa5K: Kalervo, Ylioinas, Häikiö, Karhu and Kannala, "CubiCasa5K: A Dataset and an Improved Multi-Task
  Model for Floorplan Image Analysis", 2019.
- CVC-FP: de las Heras, Terrades, Robles and Sánchez, "CVC-FP and SGT: a new database for structural floor plan
  analysis and its groundtruthing tool", 2015.
- WAFFLE: Ganon, Alper, Mikulinsky and Averbuch-Elor, "WAFFLE: Multimodal Floorplan Understanding in the Wild",
  2024.
- Floor Plan CIS: Parashchuk and Kaspshitskiy, Zenodo record 17871080.
- MLSTRUCT-FP: Pizarro, Hitschfeld and Sipiran, Automation in Construction 156, 105132, 2023.
