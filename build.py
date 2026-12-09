"""Build synthetic wall pages.

    python build.py OUT --n 200 --seed0 0 [--workers 4] [--look NAME] [--thumbs] [--ablate NAME ...]

Writes, for page seed s: OUT/pages/s.jpg (the sheet), OUT/pages/s_lab.png (classes, render.CLASSES),
OUT/pages/s_kind.png (lookalikes, clutter.KIND), and one JSON line per page in OUT/index.jsonl.
With --thumbs also OUT/thumbs/s.jpg (360 px) for the review page.
Page s is drawn from np.random.default_rng(s) alone, so the same seed gives the same page on the same kind of
machine (lettering depends on the fonts installed). A page that fails is logged and skipped, never retried.
--ablate (repeatable): no-clutter, one-look, no-damage, plan-only (page.ABLATIONS); the index then carries "ablate".
"""
import argparse
import json
import os
import sys
import time
import traceback
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import page  # noqa: E402

ARGS = None


def one(s):
    a = ARGS
    t0 = time.time()
    try:
        rng = np.random.default_rng(s)
        img, lab, kind, meta = page.make_page(rng, look=a.look, ablate=a.ablate)
    except Exception as e:
        return {"seed": s, "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-600:]}
    out = Path(a.out)
    cv2.imwrite(str(out / "pages" / f"{s}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, a.quality])
    cv2.imwrite(str(out / "pages" / f"{s}_lab.png"), lab, [cv2.IMWRITE_PNG_COMPRESSION, 9])
    if not a.no_kind:
        cv2.imwrite(str(out / "pages" / f"{s}_kind.png"), kind, [cv2.IMWRITE_PNG_COMPRESSION, 9])
    if a.thumbs:
        h, w = img.shape[:2]
        f = 360 / max(h, w)
        cv2.imwrite(str(out / "thumbs" / f"{s}.jpg"), cv2.resize(img, (max(1, int(w * f)), max(1, int(h * f))), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 85])
    meta["seed"] = s
    meta["sec"] = round(time.time() - t0, 2)
    return meta


def init(a):
    global ARGS
    ARGS = a
    cv2.setNumThreads(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--look", default=None)
    ap.add_argument("--thumbs", action="store_true")
    ap.add_argument("--quality", type=int, default=93)
    ap.add_argument("--no-kind", action="store_true")           # training sets: skip the lookalike map
    ap.add_argument("--ablate", action="append", default=[], choices=page.ABLATIONS)
    a = ap.parse_args()
    out = Path(a.out)
    (out / "pages").mkdir(parents=True, exist_ok=True)
    if a.thumbs:
        (out / "thumbs").mkdir(exist_ok=True)
    seeds = list(range(a.seed0, a.seed0 + a.n))
    t0 = time.time()
    ok = bad = 0
    with open(out / "index.jsonl", "a") as f, Pool(a.workers, initializer=init, initargs=(a,)) as pool:
        for m in pool.imap_unordered(one, seeds, chunksize=4):
            f.write(json.dumps(m, ensure_ascii=False) + "\n")
            if "error" in m:
                bad += 1
                print("FAIL", m["seed"], m["error"], flush=True)
            else:
                ok += 1
            if (ok + bad) % 200 == 0:
                print(f"{ok + bad}/{len(seeds)} pages, {bad} failed, {time.time() - t0:.0f} s", flush=True)
    print(f"done: {ok} pages, {bad} failed, {time.time() - t0:.0f} s")
    if ok == 0:
        sys.exit("no page was built")


if __name__ == "__main__":
    main()
