# Synthetic floor-plan walls

A wall segmenter for floor plans that was trained **only on drawings made by a program**: no real drawing, no
pretrained weights. This repository holds the drawing generator, the training code, the weights, the scoring,
and a controlled comparison with the same network trained on real, hand-labelled plans.

The question behind it: how many labelled real plans is the generator worth? The controlled answer so far
(same network, same training, only the data changed; one seed each):

- **On CubiCasa5K and CVC-FP, 50,000 generated sheets are worth about 20 to 50 real plans.** The network trained
  on 10 real CubiCasa5K plans scores below the generated-only model; trained on 50, it scores above it.
- **On WAFFLE, plans collected from the internet, the generated-only model is ahead of every real-data run**:
  10, 50, 200 and 1,000 plans.

The run on all 4,200 real plans and a second synthetic seed are still training; this page will be updated with
them.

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
- **`train/rescore.py`, `train/baseline_eval.py`, `train/waffle_eval.py`** score a model on three public
  benchmarks with one pipeline, and score the public CubiCasa5K model the same way.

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

Three models, one scoring pipeline:

- **Generated sheets only**: this repository's model (run 2), trained 8 hours on one T4 on 49,791 generated
  sheets.
- **Same network, 1,000 real plans**: the controlled arm R-1000. The same U-Net, training loop, augmentation,
  reading and scoring, trained 6 hours on one T4 on 1,000 plans from the CubiCasa5K training split, labelled by
  the dataset's own loader. Seed 1. Scored on its final weights, as the generated-only model is.
- **Public CubiCasa model**: the pretrained model from the
  [CubiCasa5K repository](https://github.com/CubiCasa/CubiCasa5k), a different, larger network trained by its
  authors on all 4,200 training plans. I used its raw segmentation with their four-rotation averaging and no
  polygon post-processing.

| Test set | Metric | Generated sheets only | Same network, 1,000 real plans | Public CubiCasa model |
|---|---|---|---|---|
| CubiCasa5K test, 400 plans (home set of both real-data models) | wall IoU, pooled | 71.4 | **81.3** | 74.4 (its paper reports 73.0) |
| Same, scored at the original image size | wall IoU, pooled | 69.4 | **78.6** | 72.3 |
| CVC-FP, 122 plans, ink pixels only | Jaccard, mean per plan | 87.6 | **91.4** | 85.1 (86.1 with its openings cut out) |
| CVC-FP, all pixels | wall IoU, mean / pooled | 82.9 / 84.0 | **85.0 / 84.4** | 62.2 / 58.3 (72.9 / 65.5 with its openings cut out) |
| WAFFLE, 110 plans collected from the internet | wall IoU, pooled | **67.9** | 59.3 | 49.9 (the WAFFLE paper reports 48.8) |
| Same | wall IoU, mean per image | **59.4** | 46.9 | 43.4 |

![Bar chart of the three models on five scores: the 1,000-real-plan model is highest on CubiCasa5K and CVC-FP, the generated-only model is highest on both WAFFLE scores](examples/scores_by_test_set.png)
<sub>The table above as bars. Compare the blue and orange bars: same network and loop, only the training data
differs. The grey bar is a different network and is there for scale. It does not show run-to-run spread (one
seed each) or the different training times (8 h against 6 h).</sub>

Read it this way:

- **Real plans win at home.** On the CubiCasa5K test split, the same network trained on 1,000 of its real
  training plans scores 81.3 against 71.4 for the generated-only model.
- **Real plans also win on CVC-FP**, a set neither model trained on: 91.4 against 87.6 on ink pixels, 85.0
  against 82.9 on all pixels (pooled, 84.4 against 84.0, nearly level).
- **Generated sheets win on WAFFLE**: 67.9 against 59.3 pooled, 59.4 against 46.9 per image.
- **The earlier lead on CVC-FP was against the public model, not against real data.** Before this arm, the
  generated-only model led the public CubiCasa model on CVC-FP and WAFFLE. That comparison mixed a change of
  data with a change of network. With the network held fixed and 1,000 real plans, only the WAFFLE lead survives.
- The scoring reproduces the public model's published figure to within 1.4 points (74.4 against 73.0), and its
  WAFFLE figure to within 1.1 (49.9 against 48.8).

### How many real plans the generator is worth

The same network, trained on 10, 50, 200 and 1,000 real CubiCasa5K training plans (budgets fixed in advance:
1, 1.5, 3 and 6 hours), against the generated-only model:

| Real plans | CubiCasa5K test | CVC-FP, ink pixels | CVC-FP, all pixels | WAFFLE, pooled |
|---|---|---|---|---|
| 10 | 66.8 | 86.0 | 74.1 | 46.0 |
| 50 | 74.7 | 90.7 | 82.9 | 61.8 |
| 200 | 78.6 | 91.8 | 85.0 | 67.1 |
| 1,000 | 81.3 | 91.4 | 85.0 | 59.3 |
| Generated sheets only, mean of 2 seeds (seed 0, seed 1) | 71.1 (71.4, 70.8) | 87.4 (87.6, 87.1) | 82.4 (82.9, 82.0) | **67.9** (67.9, 67.9) |

![Four small charts, one per test set: score against the number of real training plans on a log scale, with the generated-only model as a dashed line](examples/real_data_curve.png)
<sub>Score against the number of real training plans, one panel per test set; the dashed line is the
generated-only model. Read where the orange line crosses it: between 10 and 50 plans on CubiCasa5K and CVC-FP;
never on WAFFLE, where 200 plans come within 0.8 and 1,000 plans drop back (59.3). One seed per point, so a dip
like that one may be run-to-run spread; the 4,200-plan point is added by `scripts/make_figures.py` when it lands.</sub>

Every number above, with per-plan detail, is in `results/` (`arm_R<k>_s1.json` and `arm_R<k>_s1_waffle.json`
for the real-data arms).

### What this does not check

- **Seeds.** The generated-only model was trained twice (seeds 0 and 1: within 1 point of each other on every
  score). Each real-data arm was trained once so far. Run-to-run spread
  is unknown until the other seeds finish.
- **Budgets differ.** The generated-only model trained for 8 hours (23,566 steps), the 1,000-plan arm for 6
  hours (18,659 steps), as fixed in advance for each arm. Neither budget was tuned.
- **Two label conversions on CubiCasa5K.** The generated-only model's CubiCasa score comes from the training
  notebook's own label conversion; the arm's from the dataset's official loader. The two label sets agree at
  99.5 IoU on the test split (`results/run2_official_labels.json`). The original-size row uses the official
  labels for all three models.
- **Why WAFFLE goes the other way.** "Least like CubiCasa" is a judgement by eye (churches, castles, houses and
  stations from Wikimedia Commons, in many drawing styles), not a measured distance. One seed per side cannot rule out run-to-run spread as
  part of the gap.
- **The public model is a different network.** It is a larger multi-task network with pretrained weights and its
  own training schedule, so it is a reference, not part of the controlled comparison.
- **The public model was fed shrunken images** where a page would not fit in memory: 49 of the 400 CubiCasa test
  plans and 113 of the 122 CVC-FP plans were reduced to 4 megapixels for its forward pass. That costs it on thin
  walls.
- **The CubiCasa test split is scored by every arm**, and I have seen three of its pictures. The first training
  run had a bug (below), so the protocol was run again. No setting or weight was chosen from a test score: every
  arm is scored on its final weights.
- **Construction-document sheets.** The three benchmarks are mostly marketing-style plans. The generator is aimed
  at denser production sheets, and I know of no public benchmark with wall labels for those. I checked a private
  set of production drawings; it cannot be shown and is not reported here.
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

# redraw the two charts from the result files (needs matplotlib)
python scripts/make_figures.py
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
  site for terms), WAFFLE (I found no licence stated when I downloaded it). The scripts download CubiCasa5K and CVC-FP from
  their public homes; WAFFLE you fetch yourself.
- **The official CubiCasa5K code and pretrained weights** are downloaded at run time for the baseline, not
  copied here. They are non-commercial.
- **What shaped the generator:** I designed it by looking at 40 plans from the CubiCasa5K training split and at a
  private set of production drawings. None of those drawings, or anything traced from them, is in the generator
  or its output.
- **Example pictures:** the generated sheets and the twelve-look grid are this repository's own output. The real
  sheet at the top, and the zooms under "Limits", are a U.S. Army Corps of Engineers standard design, a US federal
  work. The two charts are drawn from `results/` by `scripts/make_figures.py`. No picture from CubiCasa5K, CVC-FP
  or WAFFLE is shown.

## Limits and what is next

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

- **The controlled experiment is running** (`train/arm.py`, `kaggle/make_arm_kernel.py`): the same network, loop,
  augmentation, reading and scoring for every arm, with only the training data changed. Arms: synthetic only;
  real only on 10, 50, 200, 1,000 and all 4,200 CubiCasa training plans; half synthetic and half real; synthetic
  first, then fine-tuned on 10, 50 or 200 real plans. Three seeds each, budgets fixed in advance (1 to 8 hours).
  It answers "how many labelled real plans is the generator worth", on CubiCasa and on drawings neither side
  trained on. The first arm (1,000 real plans, seed 1) is in the results above. The 10, 50, 200 and 4,200-plan
  arms and a second synthetic seed are running, and will be added here when they finish, whichever way they
  come out.
- After that: remove one part of the generator at a time (clutter, style variety, scan damage) to see what
  carries the result, and a 2,000 / 10,000 / 50,000 sheet curve.

## Credits

- CubiCasa5K: Kalervo, Ylioinas, Häikiö, Karhu and Kannala, "CubiCasa5K: A Dataset and an Improved Multi-Task
  Model for Floorplan Image Analysis", 2019.
- CVC-FP: de las Heras, Terrades, Robles and Sánchez, "CVC-FP and SGT: a new database for structural floor plan
  analysis and its groundtruthing tool", 2015.
- WAFFLE: Ganon, Alper, Mikulinsky and Averbuch-Elor, "WAFFLE: Multimodal Floorplan Understanding in the Wild",
  2024.
