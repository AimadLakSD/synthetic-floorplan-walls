"""Score a wall model on a folder of generated sheets (the in-domain test set for arm S). Evaluation only.

    python gen_eval.py WEIGHTS GEN_DIR OUT [--device mps]

GEN_DIR is a folder made by build.py (GEN_DIR/pages/<seed>.jpg + <seed>_lab.png), or a folder holding those files
directly. Labels are render.CLASSES; the convention is the one of train_walls' held-out synthetic check (fit() ->
held_iou, through train_walls.MAP): wall = label 1, openings = labels 2 (window) and 3 (door); labels 5 (curtain
wall), 7 (low / site wall), 8 (demolished) and any unknown value are IGNORED (counted neither way); 0 paper,
4 column, 6 railing are background.
Reading: config A, fixed before any test (scales 1.0 and 0.5 averaged, mirror, threshold 0.5), on the whole sheet.
Reported, each as one pooled confusion matrix and as the mean over sheets, with raw per-sheet counts for an exact
bootstrap:
  wall_open: P(wall) + P(opening) >= 0.5 against labels 1-3 (the held-out check's quantity, "openings as wall");
  wall:      P(wall body) >= 0.5 against label 1 (openings are background here).
Any checkpoint of ours (train_walls.load_model). Predictions are saved (probability x 255 PNGs).
This does not check: the held-out check's exact number (it scores 512 px crops centred on walls with an argmax, this
scores whole sheets with config A); that the sheets were never trained on (the caller picks the seeds: PREREG uses
400000-400199, outside every training set).
"""
import argparse, json, os, sys
from pathlib import Path
import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_walls as tw  # noqa: E402

A = ((1.0, 0.5), 0.5)


def prf(c):
    tp, fp, fn = (float(x) for x in c)
    p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return {"iou": tp / max(tp + fp + fn, 1), "precision": p, "recall": r, "f1": 2 * p * r / max(p + r, 1e-9)}


def counts(c):
    tp, fp, fn = (int(x) for x in c)
    return {"tp": tp, "fp": fp, "fn": fn, "gt": tp + fn}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("weights"); ap.add_argument("gen_dir"); ap.add_argument("out")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    a = ap.parse_args()
    dev = torch.device(a.device)
    src = os.path.join(a.gen_dir, "pages") if os.path.isdir(os.path.join(a.gen_dir, "pages")) else a.gen_dir
    index = tw.build_index(src)                                   # (seed, img ref, lab ref), seeds ascending
    print("sheets:", len(index), "in", src, "| device", dev, flush=True)
    if not index:
        sys.exit("zero sheets (need <seed>.jpg + <seed>_lab.png): stop")
    model = tw.load_model(a.weights, dev)
    out = Path(a.out); (out / "pred").mkdir(parents=True, exist_ok=True)
    keys = ("wall_open", "wall")
    pool = {k: np.zeros(3) for k in keys}; per = []
    for seed, ri, rl in index:
        img = cv2.imdecode(tw._read(ri), cv2.IMREAD_COLOR)
        lab = cv2.imdecode(tw._read(rl), cv2.IMREAD_GRAYSCALE)
        if img is None or lab is None or img.shape[:2] != lab.shape:
            sys.exit(f"sheet {seed}: unreadable or picture / label sizes differ: stop")
        y = tw.MAP[lab]                                           # the training classes; 255 = ignored
        ok = y != 255
        p = tw.predict(model, img, A[0], dev)
        cv2.imwrite(str(out / "pred" / f"{seed}_w.png"), np.clip(p[0] * 255 + 0.5, 0, 255).astype(np.uint8))
        cv2.imwrite(str(out / "pred" / f"{seed}_o.png"), np.clip(p[1] * 255 + 0.5, 0, 255).astype(np.uint8))
        c = {"wall_open": tw._cnt(((p[0] + p[1]) >= A[1]) & ok, (y >= 1) & (y <= 3) & ok),
             "wall": tw._cnt((p[0] >= A[1]) & ok, (y == 1) & ok)}
        for k in keys:
            pool[k] += c[k]
        per.append({"seed": int(seed), "size": [img.shape[1], img.shape[0]], "ignored_pixels": int((~ok).sum()),
                    **{k: prf(v) for k, v in c.items()}, "counts": {k: counts(v) for k, v in c.items()}})
        print(seed, {k: round(per[-1][k]["iou"], 4) for k in keys}, flush=True)
    res = {"weights": str(a.weights), "arch": model.meta.get("arch", "unet"), "step": model.meta.get("step"), "gen_dir": str(a.gen_dir),
           "sheets": len(per), "seed_first": per[0]["seed"], "seed_last": per[-1]["seed"], "reading": "config A: scales 1.0+0.5, mirror, threshold 0.5",
           "pooled": {k: prf(v) for k, v in pool.items()},
           "mean_per_image": {k: {m: float(np.mean([r[k][m] for r in per])) for m in ("iou", "precision", "recall", "f1")} for k in keys},
           "per_image": per}
    json.dump(res, open(out / "gen_eval.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "per_image"}, indent=1))


if __name__ == "__main__":
    main()
