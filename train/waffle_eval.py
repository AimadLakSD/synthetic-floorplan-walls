"""Score the wall model on the WAFFLE segmentation benchmark (110 in-the-wild floor plans). Evaluation only.

    python waffle_eval.py WEIGHTS WAFFLE_FILES_DIR OUT [--device mps]

WAFFLE_FILES_DIR holds pngs/ and segmented_descrete_pngs/ (masks: red walls, blue doors, cyan windows, white interior,
black background). Images have transparency: they are laid on white paper first.
Inference is config A, fixed before any real data (scales 1.0 and 0.5 averaged, mirror, threshold 0.5).
Reported: wall = model wall body against red; also wall+doors+windows against red+blue+cyan. Each as one pooled
confusion matrix over the 110 images AND as the mean over images (the WAFFLE paper does not say which it uses;
its CubiCasa-model wall row is precision 0.737, recall 0.590, IoU 0.488).
TEST set: pictures are not looked at; predictions are saved for later re-scoring.
Per image, per_image[i].counts holds the raw tp / fp / fn / gt pixel counts of every variant (exact bootstrap).
Any checkpoint of ours is accepted (train_walls.load_model: from-scratch UNet or the ResNet-34 encoder variant).
This does not check: that our image scale matches what each plan was drawn at (sizes range 136 to 3600 px).
"""
import argparse, glob, json, os, sys
from pathlib import Path
import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_walls as tw  # noqa: E402


def prf(c):
    tp, fp, fn = (float(x) for x in c)
    p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return {"iou": tp / max(tp + fp + fn, 1), "precision": p, "recall": r, "f1": 2 * p * r / max(p + r, 1e-9)}


def counts(c):
    """tw._cnt output -> {tp, fp, fn, gt} as integers (gt = tp + fn), for an exact bootstrap over test images."""
    tp, fp, fn = (int(round(float(x))) for x in c)
    return {"tp": tp, "fp": fp, "fn": fn, "gt": tp + fn}


def read(f, flag):
    return cv2.imdecode(np.fromfile(f, np.uint8), flag)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("weights"); ap.add_argument("data"); ap.add_argument("out")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    ap.add_argument("--cc5k", default="", help="path of the official CubiCasa5k repo: WEIGHTS is then their .pkl (baseline)")
    a = ap.parse_args()
    dev = torch.device(a.device)
    if a.cc5k:
        import baseline_cc5k
        model = baseline_cc5k.load(a.weights, a.cc5k, dev); ck = {}
    else:
        model = tw.load_model(a.weights, dev); ck = model.meta          # any arch; old checkpoints = the UNet
    shrunk = 0
    out = Path(a.out); (out / "pred").mkdir(parents=True, exist_ok=True)
    ims = sorted(glob.glob(os.path.join(a.data, "pngs", "*.png")))
    print("images:", len(ims), "| device", dev, flush=True)
    if not ims:
        sys.exit("zero images: stop")
    pool = {"wall": np.zeros(3), "wall_open": np.zeros(3)}; per = []; resized = 0
    for i, f in enumerate(ims):
        stem = Path(f).stem
        m = read(os.path.join(a.data, "segmented_descrete_pngs", stem + "_seg_colors.png"), cv2.IMREAD_COLOR)
        im = read(f, cv2.IMREAD_UNCHANGED)
        if m is None or im is None:
            print("unreadable:", stem, flush=True); continue
        if im.ndim == 2:
            im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
        if im.shape[2] == 4:                                     # transparent drawing -> on white paper
            al = im[:, :, 3:4].astype(np.float32) / 255
            im = (im[:, :, :3].astype(np.float32) * al + 255 * (1 - al)).astype(np.uint8)
        if m.shape[:2] != im.shape[:2]:
            m = cv2.resize(m, (im.shape[1], im.shape[0]), interpolation=cv2.INTER_NEAREST); resized += 1
        b, g, r = m[:, :, 0], m[:, :, 1], m[:, :, 2]
        wall = (r > 127) & (g < 128) & (b < 128)
        door = (b > 127) & (g < 128) & (r < 128)
        win = (b > 127) & (g > 127) & (r < 128)
        if a.cc5k:
            q = baseline_cc5k.predict(model, np.ascontiguousarray(im), dev)
            shrunk += q["shrunk"]
            op = q["door"] | q["window"]
            cv2.imwrite(str(out / "pred" / f"{i:03d}_w.png"), q["wall"].astype(np.uint8) * 255)
            cv2.imwrite(str(out / "pred" / f"{i:03d}_o.png"), op.astype(np.uint8) * 255)
            # their Wall class runs through doors and windows: scored as it is (as the WAFFLE paper did) and,
            # in its favour, with its own predicted openings cut out
            c = {"wall": tw._cnt(q["wall"], wall), "wall_open": tw._cnt(q["wall"] | op, wall | door | win),
                 "wall_minus_own_openings": tw._cnt(q["wall"] & ~op, wall)}
            pool.setdefault("wall_minus_own_openings", np.zeros(3))
        else:
            p = tw.predict(model, np.ascontiguousarray(im), (1.0, 0.5), dev)
            cv2.imwrite(str(out / "pred" / f"{i:03d}_w.png"), np.clip(p[0] * 255 + 0.5, 0, 255).astype(np.uint8))
            cv2.imwrite(str(out / "pred" / f"{i:03d}_o.png"), np.clip(p[1] * 255 + 0.5, 0, 255).astype(np.uint8))
            c = {"wall": tw._cnt(p[0] >= 0.5, wall), "wall_open": tw._cnt((p[0] + p[1]) >= 0.5, wall | door | win)}
        for k in pool:
            pool[k] += c[k]
        per.append({"i": i, "name": stem, "size": [im.shape[1], im.shape[0]], "gt_wall_share": float(wall.mean()), **{k: prf(v) for k, v in c.items()},
                    "counts": {k: counts(v) for k, v in c.items()}})
    if not per:
        sys.exit("zero images scored: stop")
    res = {"weights": str(a.weights), "model": "cubicasa5k_public" if a.cc5k else "ours", "step": ck.get("step"), "images": len(per), "masks_resized": resized,
           "images_shrunk_for_memory": int(shrunk),
           "pooled": {k: prf(v) for k, v in pool.items()},
           "mean_per_image": {k: {m: float(np.mean([r[k][m] for r in per])) for m in ("iou", "precision", "recall", "f1")} for k in pool},
           "published_cc5k_wall": {"precision": 0.737, "recall": 0.590, "iou": 0.488}, "per_image": per}
    json.dump(res, open(out / "waffle.json", "w"), indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in res.items() if k != "per_image"}, indent=1))


if __name__ == "__main__":
    main()
