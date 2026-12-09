"""Score one frozen wall model on an out-of-domain set. Evaluation only; scored once per frozen model.

    python extra_eval.py WEIGHTS SET_NAME SET_DIR OUT [--device mps]

SET_NAME / SET_DIR:
  waffle         data/waffle_benchmark/files   (pngs/ + segmented_descrete_pngs/, read exactly
                 as waffle_eval.py does: red wall, blue door, cyan window)
  floorplan_cis  data/floorplan_cis/extracted  (Roboflow COCO export: train/ valid/ test/, each
                 with _annotations.coco.json; categories wall / door / window as polygons; wall polygons have the
                 openings already subtracted). All 500 plans are scored (no model was trained on any of them); the
                 published train/valid/test split is reported as a breakdown.
  r3d            DeepFloorplan layout: r3d_test.txt (official 53-plan test list) + newyork/test/<id>.jpg, <id>_wall.png,
                 <id>_close.png (doors and windows). Only the test list is scored.

Reading = config A, copied from waffle_eval.py: image decoded unchanged; grey -> 3 channels; an alpha channel is laid
on white paper; tw.predict(model, im, (1.0, 0.5), dev) (scales 1.0 and 0.5 averaged, mirrored read); threshold 0.5.
"wall" = P(wall body) >= 0.5 against the walls-only mask; "wall_open" = P(wall) + P(opening) >= 0.5 against
wall | door | window. A mask whose size differs from its image is resized to the image with nearest neighbour.
Reported per image (tp/fp/fn/gt pixel counts, IoU/P/R/F1), pooled over the set, and as the mean over images.
TEST sets: pictures are not looked at; predictions are saved for later re-scoring.
This does not check: that our image scale matches what each plan was drawn at; nor whether a set's openings are drawn
in the wall gap or as the swing (the wall_open variant depends on it, the walls-only headline does not).
"""
import argparse, glob, hashlib, json, os, sys
from pathlib import Path
import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_walls as tw  # noqa: E402

SETS = ("floorplan_cis", "r3d", "waffle", "mlstruct")


def counts(pred, gt):
    tp, fp, fn = (int(x) for x in tw._cnt(pred, gt))
    p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return {"tp": tp, "fp": fp, "fn": fn, "gt": tp + fn, "iou": tp / max(tp + fp + fn, 1), "precision": p, "recall": r,
            "f1": 2 * p * r / max(p + r, 1e-9)}


def prf(c):                                   # same formulas as waffle_eval.prf, on a pooled [tp, fp, fn]
    tp, fp, fn = (float(x) for x in c)
    p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return {"iou": tp / max(tp + fp + fn, 1), "precision": p, "recall": r, "f1": 2 * p * r / max(p + r, 1e-9),
            "tp": int(tp), "fp": int(fp), "fn": int(fn)}


def read(f, flag):
    return cv2.imdecode(np.fromfile(f, np.uint8), flag)


def paper(im):
    if im.ndim == 2:
        im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
    if im.shape[2] == 4:                                         # transparent drawing -> on white paper
        al = im[:, :, 3:4].astype(np.float32) / 255
        im = (im[:, :, :3].astype(np.float32) * al + 255 * (1 - al)).astype(np.uint8)
    return im


def fit(m, im, st):
    if m.shape[:2] != im.shape[:2]:
        m = cv2.resize(m, (im.shape[1], im.shape[0]), interpolation=cv2.INTER_NEAREST); st["masks_resized"] += 1
    return m


# ------------------------------------------------------------------ sets: yield (name, split, image, wall, opening)
def waffle_items(root, st):
    for f in sorted(glob.glob(os.path.join(root, "pngs", "*.png"))):
        stem = Path(f).stem
        m = read(os.path.join(root, "segmented_descrete_pngs", stem + "_seg_colors.png"), cv2.IMREAD_COLOR)
        im = read(f, cv2.IMREAD_UNCHANGED)
        if m is None or im is None:
            yield stem, None, None, None, None; continue
        im = paper(im); m = fit(m, im, st)
        b, g, r = m[:, :, 0], m[:, :, 1], m[:, :, 2]
        wall = (r > 127) & (g < 128) & (b < 128)
        door = (b > 127) & (g < 128) & (r < 128)
        win = (b > 127) & (g > 127) & (r < 128)
        yield stem, "all", im, wall, door | win


def _poly(seg):
    return np.round(np.asarray(seg, np.float64).reshape(-1, 2) * 16).astype(np.int32)


def cis_items(root, st):
    for split in ("train", "valid", "test"):
        d = json.load(open(os.path.join(root, split, "_annotations.coco.json")))
        cat = {c["id"]: c["name"] for c in d["categories"]}
        by = {}
        for a in d["annotations"]:
            by.setdefault(a["image_id"], []).append(a)
        for info in sorted(d["images"], key=lambda x: x["file_name"]):
            name = f"{split}/{info['file_name']}"
            im = read(os.path.join(root, split, info["file_name"]), cv2.IMREAD_UNCHANGED)
            if im is None:
                yield name, split, None, None, None; continue
            im = paper(im)
            H, W = info["height"], info["width"]
            if (H, W) != im.shape[:2]:
                st["json_size_differs"].append(name)
            wall, op = np.zeros((H, W), np.uint8), np.zeros((H, W), np.uint8)
            for a in by.get(info["id"], []):
                k = cat[a["category_id"]]
                if k not in ("wall", "door", "window"):
                    st["other_category"] += 1; continue
                if a.get("iscrowd"):
                    st["crowd_skipped"] += 1; continue
                for seg in a["segmentation"]:
                    if len(seg) >= 6:
                        cv2.fillPoly(wall if k == "wall" else op, [_poly(seg)], 1, cv2.LINE_8, shift=4)
            if (H, W) != im.shape[:2] and (W, H) == im.shape[:2]:
                # 5 plans (Plan_008/011/012/018/024): the JSON frame is the image turned 90 deg. Of the 8 rotations /
                # flips, clockwise is the one whose wall pixels are darkest on all 5 (checked by number on all 5 and
                # by eye on Plan_018, see the set's NOTES.md); a nearest-neighbour stretch would be wrong.
                wall, op = np.rot90(wall, -1).copy(), np.rot90(op, -1).copy(); st["masks_rotated_cw"].append(name)
            wall, op = fit(wall, im, st), fit(op, im, st)
            yield name, split, im, wall.astype(bool), op.astype(bool)


def mlstruct_items(root, st):
    """MLSTRUCT-FP subset made by prep_mlstruct.py (PREREG.md amendment A2): images/<floor>.png + masks/<floor>.png.
    Wall rectangles stop at doors and windows and some light partitions are unlabelled, so there is no opening class
    (openings mask empty) and precision is a lower bound."""
    idx = json.load(open(os.path.join(root, "index.json")))
    for f in idx["floors"]:
        name = str(f["floor"])
        im = read(os.path.join(root, "images", name + ".png"), cv2.IMREAD_UNCHANGED)
        m = read(os.path.join(root, "masks", name + ".png"), cv2.IMREAD_GRAYSCALE)
        if im is None or m is None:
            yield name, None, None, None, None; continue
        im = paper(im)
        wall = fit((m > 127).astype(np.uint8), im, st)
        yield name, "all", im, wall.astype(bool), np.zeros_like(wall, dtype=bool)


def r3d_items(root, st):
    lf = next((p for p in (os.path.join(root, "r3d_test.txt"), os.path.join(root, "split", "r3d_test.txt")) if os.path.exists(p)), None)
    if lf is None:
        sys.exit("r3d: no r3d_test.txt in SET_DIR or SET_DIR/split: stop")
    lst = [ln.split("\t") for ln in open(lf).read().splitlines() if ln.strip()]
    if len(lst) != 53:
        print(f"r3d: test list has {len(lst)} rows, the official split has 53", flush=True)
    for row in lst:
        f = lambda p: os.path.join(root, p.replace("../dataset/", "").lstrip("./"))  # noqa: E731
        name = Path(row[0]).stem
        im, wm, cm = read(f(row[0]), cv2.IMREAD_UNCHANGED), read(f(row[1]), cv2.IMREAD_GRAYSCALE), read(f(row[2]), cv2.IMREAD_GRAYSCALE)
        if im is None or wm is None or cm is None:
            yield name, None, None, None, None; continue
        im = paper(im); wm, cm = fit(wm, im, st), fit(cm, im, st)
        yield name, "test", im, wm > 127, cm > 127


# ------------------------------------------------------------------ model
def load(path, dev):
    ck = torch.load(path, map_location="cpu")
    if hasattr(tw, "load_model"):
        model = tw.load_model(path, dev); how = "train_walls.load_model"
    else:
        model = tw.UNet(tuple(ck.get("widths", (32, 64, 128, 256, 384, 512))))
        model.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in ck["ema"].items()})
        how = "UNet(widths) + ck['ema'] as float"
    model.eval().to(dev)
    return model, ck, how


def shown(p):
    p = os.path.abspath(p); h = os.path.expanduser("~")
    return "~/" + os.path.relpath(p, h) if p.startswith(h + os.sep) else os.path.basename(p)


def summary(rows, keys):
    pool = {k: np.zeros(3) for k in keys}
    for r in rows:
        for k in keys:
            pool[k] += [r[k]["tp"], r[k]["fp"], r[k]["fn"]]
    return {"images": len(rows), "pooled": {k: prf(v) for k, v in pool.items()},
            "mean_per_image": {k: {m: float(np.mean([r[k][m] for r in rows])) for m in ("iou", "precision", "recall", "f1")} for k in keys}}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("weights"); ap.add_argument("set_name", choices=SETS)
    ap.add_argument("set_dir"); ap.add_argument("out")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    a = ap.parse_args()
    dev = torch.device(a.device)
    model, ck, how = load(a.weights, dev)
    out = Path(a.out); (out / "pred").mkdir(parents=True, exist_ok=True)
    st = {"masks_resized": 0, "json_size_differs": [], "masks_rotated_cw": [], "other_category": 0, "crowd_skipped": 0}
    items = {"waffle": waffle_items, "floorplan_cis": cis_items, "r3d": r3d_items, "mlstruct": mlstruct_items}[a.set_name](a.set_dir, st)
    keys = ("wall", "wall_open")
    per, unreadable = [], []
    for i, (name, split, im, wall, op) in enumerate(items):
        if im is None:
            print("unreadable:", name, flush=True); unreadable.append(name); continue
        p = tw.predict(model, np.ascontiguousarray(im), (1.0, 0.5), dev)
        cv2.imwrite(str(out / "pred" / f"{i:03d}_w.png"), np.clip(p[0] * 255 + 0.5, 0, 255).astype(np.uint8))
        cv2.imwrite(str(out / "pred" / f"{i:03d}_o.png"), np.clip(p[1] * 255 + 0.5, 0, 255).astype(np.uint8))
        c = {"wall": counts(p[0] >= 0.5, wall), "wall_open": counts((p[0] + p[1]) >= 0.5, wall | op)}
        per.append({"i": i, "name": name, "split": split, "size": [im.shape[1], im.shape[0]],
                    "gt_wall_share": float(wall.mean()), "gt_wall_and_opening_overlap_px": int((wall & op).sum()), **c})
        if len(per) % 25 == 0:
            print(len(per), "scored", flush=True)
    print("images scored:", len(per), "| unreadable:", len(unreadable), "| device", dev, flush=True)
    if not per:
        sys.exit("zero images scored: stop")
    h = hashlib.sha256(open(a.weights, "rb").read()).hexdigest()
    res = {"set": a.set_name, "set_dir": shown(a.set_dir), "weights": shown(a.weights), "weights_sha256": h,
           "loaded_with": how, "step": ck.get("step"), "reading": "config A: scales (1.0, 0.5) + mirror, threshold 0.5",
           **summary(per, keys), "unreadable": unreadable, "images_with_empty_wall_gt": sum(r["wall"]["gt"] == 0 for r in per),
           **{k: v for k, v in st.items() if v}}
    splits = sorted({r["split"] for r in per})
    if len(splits) > 1:
        res["by_split"] = {s: summary([r for r in per if r["split"] == s], keys) for s in splits}
    res["per_image"] = per
    json.dump(res, open(out / f"{a.set_name}.json", "w"), indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in res.items() if k != "per_image"}, indent=1))


if __name__ == "__main__":
    main()
