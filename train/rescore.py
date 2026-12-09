"""Re-score an already trained wall model with the benchmarks' own conventions. No training, no choice made here.

    python rescore.py --weights walls_final.pt --out OUT

Why (4 Dec 2026): run 2 scored 71.4 on CubiCasa5K test and 87.6 on CVC-FP with OUR reading of the ground truth.
Before those are quoted next to published numbers:
  1. CubiCasa5K test, ground truth built by the OFFICIAL loader (CubiCasa5k repo, floortrans.loaders.house.House,
     wall = class 2 of the room map, at F1_original size, one pooled confusion matrix as in their eval.py).
     Predictions are the same as in the training notebook (on F1_scaled, configs A and B), upsampled to F1_original.
     Our own ground truth is scored again next to it: it must reproduce the notebook's number (same predictions).
  2. CVC-FP, 122 plans: the notebook's ink-only per-image Jaccard again, plus all-pixel recall / F1 / IoU
     (pooled and mean per image), walls only and walls with openings counted as wall.
Predictions are saved (probability x 255 PNGs) so later re-scoring needs no GPU.
Per plan, row["counts"] holds the raw tp / fp / fn / gt pixel counts of every variant (an exact bootstrap over test
images can rebuild each pooled number from them; "ours" pools counts x counts.weight_ours, the rest as they are).
Any checkpoint is accepted (train_walls.load_model: from-scratch UNet or the ResNet-34 encoder variant).
This does not check: that published papers used exactly these conventions (stated per number in the write-up),
or run-to-run variation (one training run).
"""
import argparse, glob, json, os, re, subprocess, sys
import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_walls as tw  # noqa: E402


def prf(c):
    tp, fp, fn = c
    p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return {"iou": float(tp / max(tp + fp + fn, 1)), "precision": float(p), "recall": float(r), "f1": float(2 * p * r / max(p + r, 1e-9))}


def counts(c):
    """tw._cnt output -> {tp, fp, fn, gt} as integers (gt = tp + fn), for an exact bootstrap over test images."""
    tp, fp, fn = (int(round(float(x))) for x in c)
    return {"tp": tp, "fp": fp, "fn": fn, "gt": tp + fn}


def official_house():
    """-> the official House class, or raises. CC5K_REPO / CC5K_NO_PIP let a local test use a prepared checkout."""
    repo = os.environ.get("CC5K_REPO", "/tmp/CubiCasa5k")
    if not os.path.isdir(repo):
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/CubiCasa/CubiCasa5k", repo], check=True)
    if not os.environ.get("CC5K_NO_PIP"):
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "svgpathtools", "lmdb"], check=False)
    # The 2019 code relies on old numpy turning a 1x1 matrix into a scalar on assignment; new numpy refuses.
    # Same values, explicit conversion (the only edit made to the official code):
    f = os.path.join(repo, "floortrans", "loaders", "svg_utils.py")
    s = open(f).read()
    if "ravel()[0]" not in s:
        n = s.count("X[i] = new_x") + s.count("Y[i] = new_y")
        s = s.replace("X[i] = new_x", "X[i] = float(np.asarray(new_x).ravel()[0])").replace("Y[i] = new_y", "Y[i] = float(np.asarray(new_y).ravel()[0])")
        open(f, "w").write(s)
        print("official svg_utils.py: numpy-compatibility conversion applied at", n, "assignments", flush=True)
    for k, v in (("int", int), ("float", float), ("bool", bool)):      # aliases removed from new numpy; old code uses them
        if not hasattr(np, k):
            setattr(np, k, v)
    sys.path.insert(0, repo)
    from floortrans.loaders.house import House
    return House


def cubicasa(model, dev, out, tmp):
    root, lists = tw.get_cubicasa(tmp)
    names = lists["test"]
    res = {"plans_listed": len(names)}
    try:
        House = official_house()
    except Exception as e:
        House = None
        res["official_loader_error"] = repr(e)
        print("official loader failed:", repr(e), flush=True)
    os.makedirs(os.path.join(out, "pred_cubicasa_test"), exist_ok=True)
    cfg = {"A": ((1.0, 0.5), 0.5), "B": ((0.5,), 0.3)}                  # B = the pair run 2 picked on val
    ours = {k: np.zeros(3) for k in cfg}; off = {k: np.zeros(3) for k in cfg}; off_cut = {k: np.zeros(3) for k in cfg}
    agree = np.zeros(3); per = []; fails = []
    from PIL import Image
    for n in names:
        d = os.path.join(root, n.strip("/"))
        img = cv2.imread(os.path.join(d, "F1_scaled.png"))
        if img is None:
            fails.append((n, "no image")); continue
        H, W = img.shape[:2]
        wo, ho = Image.open(os.path.join(d, "F1_original.png")).size
        wall, op = tw.cubicasa_gt(os.path.join(d, "model.svg"), H, W)
        g_ours = wall > 0
        g_off = g_off_open = None
        if House is not None:
            try:
                # as svg_loader.get_txt with original_size=True: labels are drawn at F1_scaled size (room polygons
                # are drawn after walls and overwrite them where they overlap), then nearest-resized to F1_original
                seg = House(os.path.join(d, "model.svg"), H, W).get_segmentation_tensor()
                up = lambda m: cv2.resize(m.astype(np.uint8), (wo, ho), interpolation=cv2.INTER_NEAREST) > 0
                g_off = up(seg[0] == 2)
                g_off_open = up((seg[1] == 1) | (seg[1] == 2))          # icon classes 1 window, 2 door
            except Exception as e:
                fails.append((n, repr(e)[:120]))
        row = {"plan": n}
        cnt = {"weight_ours": (wo * ho) / float(W * H)}                   # raw per-plan counts (ours: x weight to pool)
        for k, (scales, th) in cfg.items():
            p = tw.predict(model, img, scales, dev)
            if k == "A":
                tag = n.strip("/").replace("/", "_")
                cv2.imwrite(os.path.join(out, "pred_cubicasa_test", tag + "_w.png"), np.clip(p[0] * 255 + 0.5, 0, 255).astype(np.uint8))
                cv2.imwrite(os.path.join(out, "pred_cubicasa_test", tag + "_o.png"), np.clip(p[1] * 255 + 0.5, 0, 255).astype(np.uint8))
            c = tw._cnt((p[0] + p[1]) >= th, g_ours)
            ours[k] += c * (wo * ho) / float(W * H)
            row[k + "_ours"] = tw._iou(c)
            cnt[k + "_ours"] = counts(c)
            if g_off is not None:
                pu = cv2.resize(p[0] + p[1], (wo, ho), interpolation=cv2.INTER_LINEAR) >= th
                c2 = tw._cnt(pu, g_off)
                off[k] += c2; row[k + "_official"] = tw._iou(c2)
                pw = cv2.resize(p[0], (wo, ho), interpolation=cv2.INTER_LINEAR) >= th
                c3 = tw._cnt(pw, g_off & ~g_off_open)
                off_cut[k] += c3
                cnt[k + "_official"], cnt[k + "_official_openings_cut"] = counts(c2), counts(c3)
        if g_off is not None:
            agree += tw._cnt(cv2.resize(g_ours.astype(np.uint8), (wo, ho), interpolation=cv2.INTER_NEAREST) > 0, g_off)
        row["counts"] = cnt
        per.append(row)
    res.update(plans_scored=len(per), plans_with_official_gt=sum("A_official" in r for r in per), failures=fails[:40], n_failures=len(fails),
               ours={k: prf(v) for k, v in ours.items()}, official={k: prf(v) for k, v in off.items()},
               official_openings_cut={k: prf(v) for k, v in off_cut.items()},
               our_gt_vs_official_gt=prf(agree), per_plan=per)
    if not per:
        raise RuntimeError("zero CubiCasa plans scored")
    return res


def cvc(model, dev, out, tmp):
    z = os.path.join(tmp, "cvc.zip")
    if not tw.fetch("http://dag.cvc.uab.es/DATASETS/CVC-FP.zip", z):
        raise RuntimeError("CVC-FP download failed")
    import zipfile
    with zipfile.ZipFile(z) as zf:
        zf.extractall(os.path.join(tmp, "cvc"))
    os.makedirs(os.path.join(out, "pred_cvc"), exist_ok=True)
    per = []; pool = {k: np.zeros(3) for k in ("ink_wall", "all_wall", "all_wall_open")}
    for svg in sorted(glob.glob(os.path.join(tmp, "cvc", "**", "*_gt_*.svg"), recursive=True)):
        stem = os.path.basename(svg).split("_gt_")[0]
        f = next((p for p in (os.path.join(os.path.dirname(svg), stem + e) for e in (".png", ".jpg", ".PNG", ".JPG")) if os.path.exists(p)), None)
        if f is None:
            continue
        img = cv2.imread(f)
        H, W = img.shape[:2]
        gt = np.zeros((H, W), np.uint8)
        txt = open(svg, encoding="utf-8", errors="ignore").read()
        for m in re.finditer(r'<polygon[^>]*class="Wall"[^>]*points="([^"]+)"|<polygon[^>]*points="([^"]+)"[^>]*class="Wall"', txt):
            v = [float(x) for x in re.split(r"[ ,]+", (m.group(1) or m.group(2)).strip()) if x]
            if len(v) >= 6:
                cv2.fillPoly(gt, [np.round(np.array(v, np.float32).reshape(-1, 2) * 16).astype(np.int32)], 1, cv2.LINE_8, shift=4)
        g = gt > 0
        ink = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) < 128
        p = tw.predict(model, img, (1.0, 0.5), dev)
        cv2.imwrite(os.path.join(out, "pred_cvc", stem + "_w.png"), np.clip(p[0] * 255 + 0.5, 0, 255).astype(np.uint8))
        cv2.imwrite(os.path.join(out, "pred_cvc", stem + "_o.png"), np.clip(p[1] * 255 + 0.5, 0, 255).astype(np.uint8))
        w, wo_ = p[0] >= 0.5, (p[0] + p[1]) >= 0.5
        c = {"ink_wall": tw._cnt(w & ink, g & ink), "all_wall": tw._cnt(w, g), "all_wall_open": tw._cnt(wo_, g)}
        for k in pool:
            pool[k] += c[k]
        per.append({"plan": stem, "gt_wall_share": float(g.mean()), **{k: prf(v) for k, v in c.items()}, "counts": {k: counts(v) for k, v in c.items()}})
    if not per:
        raise RuntimeError("zero CVC-FP plans scored")
    mean = {k: {m: float(np.mean([r[k][m] for r in per])) for m in ("iou", "precision", "recall", "f1")} for k in pool}
    return {"plans": len(per), "mean_per_image": mean, "pooled": {k: prf(v) for k, v in pool.items()}, "per_plan": per}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--weights", required=True); ap.add_argument("--out", default="."); ap.add_argument("--only", default="cubicasa,cvc")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = tw.load_model(a.weights, dev)                             # any arch; old checkpoints = the UNet
    ck = model.meta
    print("device", dev, "| step", ck.get("step"), "| arch", ck.get("arch", "unet"), flush=True)
    tmp = "/tmp/bench"; os.makedirs(tmp, exist_ok=True)
    res = {"weights_step": ck.get("step"), "device": str(dev), "arch": ck.get("arch", "unet")}
    for name, fn in (("cubicasa_test", cubicasa), ("cvc_fp", cvc)):
        if name.split("_")[0] not in a.only:
            continue
        try:
            res[name] = fn(model, dev, a.out, tmp)
            print(name, json.dumps({k: v for k, v in res[name].items() if k not in ("per_plan", "failures")}), flush=True)
        except Exception as e:
            res[name + "_error"] = repr(e)
            print(name, "failed:", repr(e), flush=True)
        json.dump(res, open(os.path.join(a.out, "rescore.json"), "w"), indent=1)
    print("done", flush=True)


if __name__ == "__main__":
    main()
