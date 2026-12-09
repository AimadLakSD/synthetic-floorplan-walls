"""Prepare the MLSTRUCT-FP evaluation subset (Pizarro et al. 2023) for extra_eval.py. Evaluation only; not redistributed.

    python prep_mlstruct.py SRC_DIR OUT_DIR [--ppm 50] [--every 4] [--check 12]

SRC_DIR holds fp.json and the floor PNGs. Protocol (PREREG.md amendment A2): floors sorted by floor id, every
`every`-th one kept (offset 0) among floors whose image exists; each image resampled from its own scale
(px per metre, fp.json "floor".scale) to `ppm` px per metre; the label is every wall rectangle of that floor ("rect",
coordinates in metres) filled into a mask at the same resolution, with the official loader's mapping
px = x * scale, py = -y * scale (origin at the image's top-left; MLStructFP/db/image/_rect_photo.py, no rotation).
Images are read as data only; transparent pixels become white paper; RGBA inverted images follow the loader's rule
(an all-black RGB layer means the drawing is in the alpha channel).

Writes OUT_DIR/images/<floor>.png, OUT_DIR/masks/<floor>.png (255 = wall) and OUT_DIR/index.json.
--check N: before writing, measures alignment on N floors WITHOUT showing them: share of mask pixels that are ink
(walls are drawn as outlines, so: share of the mask's OUTLINE lying within 2 px of ink) for the loader mapping, for a vertically mirrored mapping and for a 1 m shifted mapping. The loader mapping must
win on every floor, or the script stops.
This does not check: whether every drawn wall has a rectangle (unlabelled walls count as false positives) or how doors
and windows are treated (wall rectangles stop at openings in the samples checked).
"""
import argparse, json, sys
from pathlib import Path
import cv2
import numpy as np


def read_plan(p):
    im = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    if im is None:
        raise RuntimeError(f"cannot read {p}")
    if im.ndim == 2:
        g = im
    elif im.shape[2] == 4:
        rgb, a = im[:, :, :3], im[:, :, 3]
        if rgb.max() == 0:                      # drawing lives in the alpha channel
            g = 255 - a
        else:
            g = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY)
            g = np.where(a < 128, 255, g).astype(np.uint8)
    else:
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    return g


def mask_for(rects, scale, shape, mirror=False, shift=0.0):
    h, w = shape
    m = np.zeros((h, w), np.uint8)
    for r in rects:
        xs = (np.array(r["x"]) + shift) * scale
        ys = np.array(r["y"]) * scale
        ys = ys if mirror else -ys
        pts = np.stack([xs, ys], 1).round().astype(np.int32)
        cv2.fillPoly(m, [pts], 255)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src"); ap.add_argument("out")
    ap.add_argument("--ppm", type=float, default=50.0); ap.add_argument("--every", type=int, default=4)
    ap.add_argument("--check", type=int, default=12)
    a = ap.parse_args()
    src, out = Path(a.src), Path(a.out)
    d = json.load(open(src / "fp.json"))
    by_floor = {}
    for r in d["rect"].values():
        by_floor.setdefault(r["floorID"], []).append(r)
    floors = sorted((int(k), v) for k, v in d["floor"].items())
    have = [(fid, f) for fid, f in floors if (src / f["image"]).exists() and by_floor.get(fid)]
    print(f"floors {len(floors)}, with image and rects {len(have)}")
    if not have:
        sys.exit("zero floors: stop")
    keep = have[::a.every]
    print(f"kept every {a.every}th: {len(keep)} floors")
    # alignment check on a few kept floors (numbers only)
    if a.check:
        bad = 0
        for fid, f in keep[:: max(1, len(keep) // a.check)][: a.check]:
            g = read_plan(src / f["image"])
            ink = cv2.dilate((g < 160).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0   # ink within 2 px
            res = {}
            for name, kw in (("loader", {}), ("mirrored", {"mirror": True}), ("shift_1m", {"shift": 1.0})):
                m = mask_for(by_floor[fid], f["scale"], g.shape, **kw)
                edge = cv2.morphologyEx(m, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0   # the mask's outline
                res[name] = float(ink[edge].mean()) if edge.any() else 0.0
            ok = res["loader"] > max(res["mirrored"], res["shift_1m"])
            bad += not ok
            print(f"  floor {fid}: mask outline on ink  loader {res['loader']:.2f}  mirrored {res['mirrored']:.2f}  shifted {res['shift_1m']:.2f}  {'ok' if ok else 'FAIL'}")
        if bad:
            sys.exit(f"{bad} floors fail the alignment check: stop")
    (out / "images").mkdir(parents=True, exist_ok=True); (out / "masks").mkdir(parents=True, exist_ok=True)
    index = []
    for fid, f in keep:
        g = read_plan(src / f["image"])
        m = mask_for(by_floor[fid], f["scale"], g.shape)
        s = a.ppm / f["scale"]
        size = (max(1, round(g.shape[1] * s)), max(1, round(g.shape[0] * s)))
        gi = cv2.resize(g, size, interpolation=cv2.INTER_AREA)
        mi = (cv2.resize(m, size, interpolation=cv2.INTER_AREA) >= 128).astype(np.uint8) * 255
        cv2.imwrite(str(out / "images" / f"{fid}.png"), gi); cv2.imwrite(str(out / "masks" / f"{fid}.png"), mi)
        index.append({"floor": fid, "image": f["image"], "scale_src": f["scale"], "size": list(size),
                      "rects": len(by_floor[fid]), "wall_share": round(float((mi > 0).mean()), 4)})
    json.dump({"ppm": a.ppm, "every": a.every, "floors": index}, open(out / "index.json", "w"), indent=1)
    print(f"wrote {len(index)} floors to {out}")


if __name__ == "__main__":
    main()
