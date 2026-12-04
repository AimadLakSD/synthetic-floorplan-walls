"""The public CubiCasa5K model through OUR scoring code, so its numbers and ours come from one pipeline.

    python baseline_eval.py --out OUT [--weights model_best_val_loss_var.pkl] [--only cubicasa,cvc]

1. CubiCasa5K test (400): official labels (House), wall = room class 2. Input F1_scaled, scored on that grid
   (pooled, weighted to F1_original area, like our model's number). Also input F1_original with labels
   nearest-resized, as their loader does with original_size=True. Published wall IoU: 73.0.
2. CVC-FP (122): the same four numbers as our model gets in rescore.py (ink-only per-image Jaccard; all-pixel),
   for its Wall class as it is and with its own predicted doors/windows cut out (CVC walls stop at openings).
Weights come from the link in the official README (Google Drive) unless --weights is given; opened with the safe loader.
This does not check: the polygon post-processing of the original paper (raw segmentation only).
"""
import argparse, glob, json, os, re, subprocess, sys, zipfile
import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baseline_cc5k, rescore, train_walls as tw  # noqa: E402

GDRIVE = "https://drive.usercontent.google.com/download?id=1gRB7ez1e4H7a9Y09lLqRuna0luZO5VRK&export=download&confirm=t"
SHA = "dd20b4e1bf1d670f2125107b079df06958b1ccd36e49a464ab739aeb00b8e7a2"


def get_weights(path):
    if path and os.path.exists(path):
        return path
    dst = "/tmp/cc5k_weights.pkl"
    subprocess.run(["curl", "-s", "-L", "-o", dst, GDRIVE], check=True)
    import hashlib
    h = hashlib.sha256(open(dst, "rb").read()).hexdigest()
    print("weights sha256", h, "(expected)" if h == SHA else "(DIFFERENT from the copy checked on 4 Dec)", flush=True)
    if h != SHA:
        raise RuntimeError("weights file differs from the checked copy: stop")
    return dst


def cubicasa(model, dev, tmp):
    from PIL import Image
    House = rescore.official_house()
    root, lists = tw.get_cubicasa(tmp)
    tot = {k: np.zeros(3) for k in ("scaled_input", "original_input")}; per = []; shrunk = 0
    for n in lists["test"]:
        d = os.path.join(root, n.strip("/"))
        img = cv2.imread(os.path.join(d, "F1_scaled.png")); org = cv2.imread(os.path.join(d, "F1_original.png"))
        if img is None or org is None:
            continue
        H, W = img.shape[:2]; ho, wo = org.shape[:2]
        g = House(os.path.join(d, "model.svg"), H, W).get_segmentation_tensor()[0] == 2
        q = baseline_cc5k.predict(model, img, dev); shrunk += q["shrunk"]
        c = tw._cnt(q["wall"], g); tot["scaled_input"] += c * (wo * ho) / float(W * H)
        q2 = baseline_cc5k.predict(model, org, dev)
        gu = cv2.resize(g.astype(np.uint8), (wo, ho), interpolation=cv2.INTER_NEAREST) > 0
        c2 = tw._cnt(q2["wall"], gu); tot["original_input"] += c2
        per.append({"plan": n, "scaled": tw._iou(c), "original": tw._iou(c2)})
    if not per:
        raise RuntimeError("zero CubiCasa plans scored")
    return {"plans": len(per), "shrunk_for_memory": int(shrunk), "published_wall_iou": 0.730,
            **{k: rescore.prf(v) for k, v in tot.items()}, "per_plan": per}


def cvc(model, dev, tmp):
    z = os.path.join(tmp, "cvc.zip")
    if not os.path.isdir(os.path.join(tmp, "cvc")):
        if not tw.fetch("http://dag.cvc.uab.es/DATASETS/CVC-FP.zip", z):
            raise RuntimeError("CVC-FP download failed")
        with zipfile.ZipFile(z) as zf:
            zf.extractall(os.path.join(tmp, "cvc"))
    keys = ("ink_wall", "all_wall", "ink_wall_cut", "all_wall_cut")
    pool = {k: np.zeros(3) for k in keys}; per = []; shrunk = 0
    for svg in sorted(glob.glob(os.path.join(tmp, "cvc", "**", "*_gt_*.svg"), recursive=True)):
        stem = os.path.basename(svg).split("_gt_")[0]
        f = next((p for p in (os.path.join(os.path.dirname(svg), stem + e) for e in (".png", ".jpg", ".PNG", ".JPG")) if os.path.exists(p)), None)
        if f is None:
            continue
        img = cv2.imread(f); H, W = img.shape[:2]
        gt = np.zeros((H, W), np.uint8)
        txt = open(svg, encoding="utf-8", errors="ignore").read()
        for m in re.finditer(r'<polygon[^>]*class="Wall"[^>]*points="([^"]+)"|<polygon[^>]*points="([^"]+)"[^>]*class="Wall"', txt):
            v = [float(x) for x in re.split(r"[ ,]+", (m.group(1) or m.group(2)).strip()) if x]
            if len(v) >= 6:
                cv2.fillPoly(gt, [np.round(np.array(v, np.float32).reshape(-1, 2) * 16).astype(np.int32)], 1, cv2.LINE_8, shift=4)
        g = gt > 0
        ink = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) < 128
        q = baseline_cc5k.predict(model, img, dev); shrunk += q["shrunk"]
        w, wc = q["wall"], q["wall"] & ~(q["door"] | q["window"])
        c = {"ink_wall": tw._cnt(w & ink, g & ink), "all_wall": tw._cnt(w, g), "ink_wall_cut": tw._cnt(wc & ink, g & ink), "all_wall_cut": tw._cnt(wc, g)}
        for k in keys:
            pool[k] += c[k]
        per.append({"plan": stem, **{k: rescore.prf(v) for k, v in c.items()}})
    if not per:
        raise RuntimeError("zero CVC-FP plans scored")
    mean = {k: {m: float(np.mean([r[k][m] for r in per])) for m in ("iou", "precision", "recall", "f1")} for k in keys}
    return {"plans": len(per), "shrunk_for_memory": int(shrunk), "mean_per_image": mean, "pooled": {k: rescore.prf(v) for k, v in pool.items()}, "per_plan": per}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="."); ap.add_argument("--weights", default=""); ap.add_argument("--only", default="cubicasa,cvc")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rescore.official_house()                                    # clones the repo, applies the numpy fix, puts it on sys.path
    model = baseline_cc5k.load(get_weights(a.weights), os.environ.get("CC5K_REPO", "/tmp/CubiCasa5k"), dev)
    tmp = "/tmp/bench"; os.makedirs(tmp, exist_ok=True)
    res = {"model": "cubicasa5k_public", "device": str(dev)}
    for name, fn in (("cubicasa_test", cubicasa), ("cvc_fp", cvc)):
        if name.split("_")[0] not in a.only:
            continue
        try:
            res[name] = fn(model, dev, tmp)
            print(name, json.dumps({k: v for k, v in res[name].items() if k != "per_plan"}), flush=True)
        except Exception as e:
            res[name + "_error"] = repr(e)
            print(name, "failed:", repr(e), flush=True)
        json.dump(res, open(os.path.join(a.out, "baseline_cc5k.json"), "w"), indent=1)
    print("done", flush=True)


if __name__ == "__main__":
    main()
