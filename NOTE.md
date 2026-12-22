# How many labelled floor plans is a drawing generator worth?

Research note, 22 December 2026. The study is closed. Full tables, methods and limits are in the
[README](README.md); the claims were fixed in advance in [PREREG.md](PREREG.md).

## The question

Finding walls on a floor plan normally takes plans that people labelled by hand. I wrote a program that draws floor
plans together with exact labels, and asked how many real labelled plans it replaces. The same network, training loop
and scoring were used throughout; the main comparison changes only the training drawings and, for small sets, the
training time. The score is the overlap between the walls found
and the true walls (wall IoU, out of 100).

## The answer

It depends on where the model is used.

| Trained on | CubiCasa5K (home of the real plans) | WAFFLE (internet plans) | Floor Plan CIS (real estate) | MLSTRUCT-FP (multi-unit buildings) |
|---|---|---|---|---|
| 50,000 generated sheets, no real plan | 71.3 | 68.0 | 70.2 | 46.2 |
| 200 real plans | 79.0 | 54.6 | 63.6 | 47.4 |
| all 4,199 real plans | **82.0** | 57.9 | 70.9 | **51.8** |
| generated sheets, then 50 real plans | 77.2 | 66.8 | 65.8 | 50.2 |
| half generated, half real (all) | 79.3 | **69.9** | **71.6** | 50.6 |

Means over 3 to 5 runs, network trained from random weights.

![Score against the number of real training plans, one panel per test set](examples/real_data_curve.png)

1. **At home, the generator is worth about 19 real plans** (interval 14 to 23). If the drawings to be read look like
   the labelled ones, label real plans.
2. **Away from home it is worth far more, but not everywhere.** On WAFFLE it beats all 4,199 real plans by 10 points
   (interval 3 to 17). On Floor Plan CIS it is level with them. On MLSTRUCT-FP it loses by 6. I had claimed in advance
   that it would win on all three. That claim is false.
3. **The best use is both together.** Generated sheets followed by a few real plans beat the same real plans alone, at
   home and on WAFFLE. With 10 real plans the gain at home is 5 points; with 200 it is almost nothing.
4. **What the sheets show matters, not how many there are.** 2,000 sheets score the same as 50,000. Removing the
   things that look like walls but are not costs up to 31 points; using one wall style costs up to 44.
5. **A good home score says little about other drawings.** Five models trained on 200 real plans each scored within
   1.1 points of each other at home and 26 points apart on WAFFLE.

## The second generator did not help

I then rebuilt the generator after reading over a thousand public drawings, to see whether copying what real drawings
show would close the gap. It added sheet types, wall styles, lettering, trade layers and many more things that are not
walls. One model was trained on 12,000 of its sheets (ImageNet-pretrained ResNet-34 encoder, 8 hours).

| Generated sheets only, ResNet-34 encoder | CubiCasa5K | WAFFLE | Floor Plan CIS | MLSTRUCT-FP |
|---|---|---|---|---|
| First generator (2 runs) | 73.7 | 72.1 | 71.2 | 51.2 |
| Second generator (1 run) | 73.9 | 72.6 | **62.3** | **47.2** |
| Difference, with 95% interval | +0.1 (-0.7 to +1.1) | +0.5 (-4.4 to +5.7) | -8.9 (-10.7 to -7.0) | -4.0 (-6.1 to -1.9) |

It is level on two sets and worse on two. On Floor Plan CIS nearly all of the loss is missed walls on plans whose walls
are plain mid-grey. The likely reason: in the first generator a plain grey area was almost always a wall; in the second
it was usually a terrace, a road or a neighbouring building, so the model learned to distrust grey. That explanation
fits the counts but I did not test it with another run. I found no cause for the MLSTRUCT-FP drop.

The lesson I take from it: a drawing that looks more real to a person is not automatically better training data. Every
non-wall thing added also teaches the model what to doubt.

## What to keep in mind

- One task (walls), one generator family, one source of real training plans, one small GPU per run. Runs on
  fewer real plans were trained for less time (1 to 6 hours against 8), fixed in advance.
- The second generator was designed after the first one's results on these same test sets were known, and after looking
  at some of their drawings. Its scores are not a blind test. It has one run, and its training also used a different crop
  zoom and a small label fix, so the difference is not due to the sheets alone.
- The intervals and the comparison between generators were not pre-registered.
- No public benchmark has wall labels on full construction sheets, the kind of drawing the generator was aimed at.
- One planned check was not done: scoring every model on 200 unseen generated sheets. No claim uses it.

## In one sentence

Use a generator when you have few labelled plans or do not know what drawings will come; add real plans as soon as you
have them; and test on drawings from somewhere else before trusting any score.
