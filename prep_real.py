"""Real reference pages for the review: CubiCasa5K TRAIN split only (never val or test), with their wall, window and door
polygons written into the same class map as the synthetic pages (1 wall, 2 window, 3 door, 6 railing).

    python prep_real.py CUBICASA_ROOT OUT --n 40 --seed 7

CubiCasa's SVG is in the F1_scaled.png frame. Its wall polygons run through doors and windows (the openings lie
inside them), which is why the synthetic label keeps openings as their own classes inside the wall.
"""
import argparse
import json
import random
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np

NS = "{http://www.w3.org/2000/svg}"


def pts(p):
    v = [float(x) for x in re.split(r"[ ,]+", p.get("points").strip()) if x]
    return np.round(np.array(v, np.float32).reshape(-1, 2) * 16).astype(np.int32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    root, out = Path(a.root), Path(a.out)
    train = [l.strip().strip("/") for l in open(root / "train.txt") if l.strip()]
    random.Random(a.seed).shuffle(train)
    (out / "pages").mkdir(parents=True, exist_ok=True)
    (out / "thumbs").mkdir(exist_ok=True)
    rows = []
    for i, name in enumerate(train[: a.n]):
        d = root / name
        img = cv2.imread(str(d / "F1_scaled.png"))
        if img is None:
            continue
        H, W = img.shape[:2]
        lab = np.zeros((H, W), np.uint8)
        tree = ET.parse(d / "model.svg").getroot()
        order = [("Wall", 1), ("Railing", 6), ("Window", 2), ("Door", 3)]
        for cls, v in order:
            for g in tree.iter(NS + "g"):
                c = g.get("class", "")
                if c.split(" ")[0] == cls:
                    p = g.find(NS + "polygon")
                    if p is not None:
                        cv2.fillPoly(lab, [pts(p)], v, cv2.LINE_8, shift=4)
        s = 900000 + i
        cv2.imwrite(str(out / "pages" / f"{s}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        cv2.imwrite(str(out / "pages" / f"{s}_lab.png"), lab)
        cv2.imwrite(str(out / "pages" / f"{s}_kind.png"), np.zeros_like(lab))
        f = 360 / max(H, W)
        cv2.imwrite(str(out / "thumbs" / f"{s}.jpg"), cv2.resize(img, (int(W * f), int(H * f)), interpolation=cv2.INTER_AREA))
        cnt = np.bincount(lab.ravel(), minlength=9)
        rows.append({"seed": s, "real": True, "source": f"CubiCasa5K train /{name}/", "look": "real", "kind": name.split("/")[0], "size": [W, H],
                     "wall_share": round(float(np.isin(lab, (1, 2, 3)).mean()), 4), "degrade": ["real"],
                     "class_px": {k: int(cnt[j]) for j, k in ((1, "wall"), (2, "window"), (3, "door"), (6, "railing")) if cnt[j]}})
    with open(out / "index.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(len(rows), "real train pages")


if __name__ == "__main__":
    main()
