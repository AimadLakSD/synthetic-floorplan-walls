# Synthetic floor-plan walls

A wall segmenter for floor plans that was trained **only on drawings made by a program**: no real drawing, no
pretrained weights. This repository holds the drawing generator, the training code, the weights and the scoring
that compares the result with a public model trained on 4,200 real plans.

The question behind it: how close can drawn data alone get to a model trained on real, hand-labelled plans?

![A U.S. Army standard design floor plan with predicted walls tinted red and door and window openings tinted blue](examples/us_army_standard_design_walls.jpg)
<sub>A U.S. Army Corps of Engineers standard design floor plan (US federal work, rendered at 300 dpi), read by the
synthetic-only model: walls in red, door and window openings in blue. It never saw a real drawing in training.
Mistakes you can see: the heavy dashed line across the middle is read as a wall with openings, and the glazed
front beside it is marked in broken pieces.</sub>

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

## Results

Both models go through the same scoring code. "Public CubiCasa model" is the pretrained model from the
[CubiCasa5K repository](https://github.com/CubiCasa/CubiCasa5k), trained by its authors on 4,200 real plans; I used
its raw segmentation with their four-rotation averaging and no polygon post-processing.

| Test set | Metric | This model (synthetic only) | Public CubiCasa model (4,200 real plans) |
|---|---|---|---|
| CubiCasa5K test, 400 plans (its home set) | wall IoU, pooled | 71.5 | **74.4** (its paper reports 73.0) |
| Same, scored at the original image size | wall IoU, pooled | 69.4 | **72.3** |
| CVC-FP, 122 plans, ink pixels only | Jaccard, mean per plan | **87.6** | 85.1 (86.1 with its openings cut out) |
| CVC-FP, all pixels | wall IoU, mean / pooled | **82.9 / 84.0** | 62.2 / 58.3 (72.9 / 65.5 with its openings cut out) |
| WAFFLE, 110 plans collected from the internet | wall IoU, pooled | **67.9** | 49.9 (the WAFFLE paper reports 48.8) |

Read it this way:

- **On CubiCasa's own test set the real-data model is ahead by about 3 points.**
- **On the two sets neither model trained on, the synthetic-only model is ahead.** On CVC-FP, walls stop at doors
  and windows while the CubiCasa model's wall class runs through them, so the fairer figure for it is the one
  "with its openings cut out" (72.9).
- The scoring reproduces the public model's published figure to within 1.4 points (74.4 against 73.0), and its
  WAFFLE figure to within 1.1 (49.9 against 48.8).

Every number above, with per-plan detail, is in `results/`.

### What this does not check

- **One training run.** The synthetic model was trained once (8 hours on one T4). Run-to-run spread is unknown
  until the seeds below finish.
- **Not the same network or compute.** The public model is a larger multi-task network with pretrained weights
  and its own training schedule. The controlled comparison (same network, same budget, only the data changed) is
  the experiment described under "What is next".
- **The public model was fed shrunken images** where a page would not fit in memory: 49 of the 400 CubiCasa test
  plans and 113 of the 122 CVC-FP plans were reduced to 4 megapixels for its forward pass. That costs it on thin
  walls.
- **The CubiCasa test split was scored twice by me**, and I have seen three of its pictures. The first training
  run had a bug (below), so the protocol was run again. No setting was chosen from a test score.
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
- **Example pictures:** the generated sheets are this repository's own output. The real sheet at the top is a
  U.S. Army Corps of Engineers standard design, a US federal work.

## Limits and what is next

- The model marks wall-like things on any drawing, including sections and details. It does not know whether a
  page is a floor plan.
- On the one real construction sheet shown above, its mistakes are a heavy dashed line and a glazed front. I
  have not measured how common those are.
- **The controlled experiment is running** (`train/arm.py`, `kaggle/make_arm_kernel.py`): the same network, loop,
  augmentation, reading and scoring for every arm, with only the training data changed. Arms: synthetic only;
  real only on 10, 50, 200, 1,000 and all 4,200 CubiCasa training plans; half synthetic and half real; synthetic
  first, then fine-tuned on 10, 50 or 200 real plans. Three seeds each, budgets fixed in advance (1 to 8 hours).
  It answers "how many labelled real plans is the generator worth", on CubiCasa and on drawings neither side
  trained on. Results will be added here when the seeds finish, whichever way they come out.
- After that: remove one part of the generator at a time (clutter, style variety, scan damage) to see what
  carries the result, and a 2,000 / 10,000 / 50,000 sheet curve.

## Credits

- CubiCasa5K: Kalervo, Ylioinas, Häikiö, Karhu and Kannala, "CubiCasa5K: A Dataset and an Improved Multi-Task
  Model for Floorplan Image Analysis", 2019.
- CVC-FP: de las Heras, Terrades, Robles and Sánchez, "CVC-FP and SGT: a new database for structural floor plan
  analysis and its groundtruthing tool", 2015.
- WAFFLE: Ganon, Alper, Mikulinsky and Averbuch-Elor, "WAFFLE: Multimodal Floorplan Understanding in the Wild",
  2024.
