"""One arm of the controlled experiment (see the README and PREREG.md). The network, the training loop (train_walls.fit),
the augmentation, the inference (scales 1.0 and 0.5 averaged, mirror, threshold 0.5) and the scoring are the same for
every arm; only the training DATA changes.

    python arm.py --arm S  --seed 1 --hours 8 --syn '/tmp/walls/walls_*.tar' --out OUT
    python arm.py --arm R  --k 200 --seed 1 --hours 3 --out OUT              # k real CubiCasa5K TRAIN plans (0 = all)
    python arm.py --arm M  --seed 1 --hours 8 --syn ... --out OUT            # half the pages synthetic, half real (all)
    python arm.py --arm FT --k 50 --seed 1 --hours 1 --init S.pt --out OUT   # S weights, then k real plans, lr 2e-4

Real training plans: F1_scaled.png as it is, labels from the OFFICIAL loader (House) at that size: wall = room class 2
(it runs through doors and windows, exactly what the test counts as wall), door / window icons inside it, railing.
The k plans of a seed are the first k of one shuffle of the train list (seed 1000 + seed), so k = 10 is inside k = 50.
Arms that use real data keep the weights that score best on 40 validation plans (8 looks over the run + the end) and
both those and the last weights are scored; arm S never sees a real plan and is scored on its last weights only.

Scores per set of weights (nothing is chosen on them):
  CubiCasa5K test (400): official labels, wall IoU pooled on the F1_scaled grid weighted to F1_original area (the
    protocol of the 71.5 / 74.4 numbers); the same with predictions resized to F1_original; walls with openings cut.
  CVC-FP (122): ink-only per-image Jaccard, all-pixel IoU / precision / recall / F1, walls alone and openings as wall.
This does not check: WAFFLE, Floor Plan CIS and MLSTRUCT-FP (scored separately from the saved weights); run-to-run variation
beyond the seeds; that 8 h is the best budget for any arm (it is the same for all).

Round 3 options (PREREG.md):
    python arm.py --arm S --seed 1 --hours 8 --syn ... --syn-limit 2000 --out OUT          # volume: first 2,000 sheets
    python arm.py --arm R --k 200 --seed 1 --hours 3 --encoder resnet34-imagenet --out OUT   # pretrained encoder
  --syn-limit N (arm S only): train on the first N sheets of the training part of the index (seeds ascending; the
    held-out tail is cut first, exactly as without the option), so N = 2,000 is inside N = 10,000. results.json
    records syn_limit and syn_pages_used (and the first / last seed used).
  --encoder resnet34-imagenet: train_walls.ResNet34UNet, the same decoder on torchvision's ResNet-34 with ImageNet
    weights. Optimiser, schedule, augmentation, crops, budgets and scoring are the same as every other arm; the only
    difference is the encoder. The ImageNet weights are DOWNLOADED AT RUN TIME (torchvision, download.pytorch.org):
    on Kaggle this needs the notebook's internet, which make_arm_kernel.py enables. With --init (FT) nothing is
    downloaded and the --init weights must be of the same arch. results.json records encoder and params.
Per-image counts (for an exact bootstrap over test images): cubicasa_test.per_plan_counts (one entry per scored
plan, same order as per_plan: raw tp / fp / fn / gt pixels per metric variant, plus the weight the pooled sums use)
and cvc_fp.per_plan[i].counts. Existing keys and numbers are unchanged.
"""
import argparse, glob, json, multiprocessing, os, re, shutil, sys, time, zipfile
import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rescore, train_walls as tw  # noqa: E402

A = ((1.0, 0.5), 0.5)
_H = None                                                     # the official House class (set in the parent, inherited by fork)


def _conv(job):
    """One real plan -> DST/<i>.png (the picture, untouched) + DST/<i>_lab.png (our label values). -> (i, error or '')"""
    i, d, dst = job
    try:
        lp = os.path.join(dst, f"{i}_lab.png")
        if os.path.exists(lp) and os.path.exists(os.path.join(dst, f"{i}.png")):
            return i, ""
        img = cv2.imread(os.path.join(d, "F1_scaled.png"))
        H, W = img.shape[:2]
        seg = _H(os.path.join(d, "model.svg"), H, W).get_segmentation_tensor()
        wall = seg[0] == 2
        lab = np.zeros((H, W), np.uint8)
        lab[seg[0] == 8] = 6                                   # railing
        lab[wall] = 1
        lab[wall & (seg[1] == 1)] = 2                          # window in a wall
        lab[wall & (seg[1] == 2)] = 3                          # door in a wall
        if not wall.any():
            return i, "no wall pixel"
        shutil.copyfile(os.path.join(d, "F1_scaled.png"), os.path.join(dst, f"{i}.png"))
        cv2.imwrite(lp + ".tmp.png", lab)
        os.replace(lp + ".tmp.png", lp)
        return i, ""
    except Exception as e:
        return i, repr(e)[:160]


def prep_real(root, picks, dst, workers):
    """picks: [(i, name)]. -> ids converted, {i: error}."""
    os.makedirs(dst, exist_ok=True)
    jobs = [(i, os.path.join(root, n.strip("/")), dst) for i, n in picks]
    t0 = time.time()
    out = None
    if workers > 1 and len(jobs) > 8:
        try:
            with multiprocessing.get_context("fork").Pool(workers) as pool:
                out = pool.map(_conv, jobs, chunksize=8)
        except Exception as e:
            print("parallel conversion failed, one by one instead:", repr(e), flush=True)
    if out is None:
        out = [_conv(j) for j in jobs]
    bad = {i: e for i, e in out if e}
    print(f"real plans: {len(jobs) - len(bad)} of {len(jobs)} converted in {time.time() - t0:.0f} s; failures {len(bad)} {list(bad.items())[:5]}", flush=True)
    return [i for i, e in out if not e], bad


def official_gt(root, n, H, W):
    seg = _H(os.path.join(root, n.strip("/"), "model.svg"), H, W).get_segmentation_tensor()
    return seg[0] == 2, (seg[1] == 1) | (seg[1] == 2)


def val_scorer(root, names, dev):
    """-> f(model) = pooled wall IoU on these validation plans, half scale + mirror, threshold 0.5 (fast)."""
    cache = {}

    def f(model):
        model.eval()
        c = np.zeros(3)
        for n in names:
            if n not in cache:
                img = cv2.imread(os.path.join(root, n.strip("/"), "F1_scaled.png"))
                try:
                    cache[n] = (img, official_gt(root, n, *img.shape[:2])[0])
                except Exception:
                    cache[n] = None
            if cache[n] is None:
                continue
            img, g = cache[n]
            p = tw.predict(model, img, (0.5,), dev)
            c += tw._cnt((p[0] + p[1]) >= 0.5, g)
        if c.sum() == 0:
            raise RuntimeError("validation snapshot scored zero pixels")
        return tw._iou(c)
    return f


counts = rescore.counts                                       # tw._cnt -> {tp, fp, fn, gt} integers


def score_cubicasa(model, dev, root, names):
    """per_plan_counts: raw (unweighted) pixel counts per plan; the pooled scaled_grid / openings_cut_scaled sums are
    counts x weight (F1_original area / F1_scaled area), original_grid_bilinear sums the counts as they are."""
    from PIL import Image
    tot = {k: np.zeros(3) for k in ("scaled_grid", "original_grid_bilinear", "openings_cut_scaled")}
    per, fails, per_counts = [], [], []
    for n in names:
        d = os.path.join(root, n.strip("/"))
        img = cv2.imread(os.path.join(d, "F1_scaled.png"))
        if img is None:
            fails.append((n, "no image")); continue
        H, W = img.shape[:2]
        try:
            g, op = official_gt(root, n, H, W)
            wo, ho = Image.open(os.path.join(d, "F1_original.png")).size
        except Exception as e:
            fails.append((n, repr(e)[:120])); continue
        p = tw.predict(model, img, A[0], dev)
        c = tw._cnt((p[0] + p[1]) >= A[1], g)
        wgt = (wo * ho) / float(W * H)
        tot["scaled_grid"] += c * wgt
        cc = tw._cnt(p[0] >= A[1], g & ~op)
        tot["openings_cut_scaled"] += cc * wgt
        gu = cv2.resize(g.astype(np.uint8), (wo, ho), interpolation=cv2.INTER_NEAREST) > 0
        co = tw._cnt(cv2.resize(p[0] + p[1], (wo, ho), interpolation=cv2.INTER_LINEAR) >= A[1], gu)
        tot["original_grid_bilinear"] += co
        per.append([n, tw._iou(c)])
        per_counts.append({"plan": n, "weight": wgt, "scaled_grid": counts(c), "original_grid_bilinear": counts(co),
                           "openings_cut_scaled": counts(cc)})
    if not per:
        raise RuntimeError("zero CubiCasa plans scored")
    return {"plans": len(per), "n_failures": len(fails), "failures": fails[:20], **{k: rescore.prf(v) for k, v in tot.items()},
            "mean_per_plan_iou": float(np.mean([x for _, x in per])), "per_plan": per, "per_plan_counts": per_counts}


def score_cvc(model, dev, root, limit=0):
    keys = ("ink_wall", "all_wall", "all_wall_open")
    pool = {k: np.zeros(3) for k in keys}; per = []
    svgs = sorted(glob.glob(os.path.join(root, "**", "*_gt_*.svg"), recursive=True))
    for svg in svgs[:limit] if limit else svgs:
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
        p = tw.predict(model, img, A[0], dev)
        w, wo_ = p[0] >= A[1], (p[0] + p[1]) >= A[1]
        c = {"ink_wall": tw._cnt(w & ink, g & ink), "all_wall": tw._cnt(w, g), "all_wall_open": tw._cnt(wo_, g)}
        for k in keys:
            pool[k] += c[k]
        per.append({"plan": stem, **{k: rescore.prf(v) for k, v in c.items()}, "counts": {k: counts(v) for k, v in c.items()}})
    if not per:
        raise RuntimeError("zero CVC-FP plans scored")
    mean = {k: {m: float(np.mean([r[k][m] for r in per])) for m in ("iou", "precision", "recall", "f1")} for k in keys}
    return {"plans": len(per), "mean_per_image": mean, "pooled": {k: rescore.prf(v) for k, v in pool.items()}, "per_plan": per}


def get_cvc(tmp):
    root = os.path.join(tmp, "cvc")
    if not os.path.isdir(root):
        z = os.path.join(tmp, "cvc.zip")
        if not tw.fetch("http://dag.cvc.uab.es/DATASETS/CVC-FP.zip", z):
            raise RuntimeError("CVC-FP download failed")
        with zipfile.ZipFile(z) as zf:
            zf.extractall(root)
    return root


def main():
    global _H
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=("S", "R", "M", "FT"))
    ap.add_argument("--k", type=int, default=0, dest="plans")           # real plans (0 = the whole train split)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--hours", type=float, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--syn", default="")
    ap.add_argument("--init", default="")
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--mix", type=float, default=0.5)
    ap.add_argument("--pages", type=int, default=5)
    ap.add_argument("--crops", type=int, default=3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--conv-workers", type=int, default=4)
    ap.add_argument("--tmp", default="/tmp/bench")
    ap.add_argument("--smoke", default="")       # local code test "cubicasa_root|cvc_root": tiny model, 12 steps, TRAIN plans stand in for val and test
    ap.add_argument("--syn-limit", type=int, default=0)                 # arm S: first N training sheets only (0 = all)
    ap.add_argument("--encoder", default="unet", choices=tw.ARCHS)
    a = ap.parse_args()
    if a.arm in ("S", "M") and not a.syn:
        sys.exit("arm S and M need --syn")
    if a.syn_limit and a.arm != "S":
        sys.exit("--syn-limit is for arm S only")
    if a.syn_limit < 0:
        sys.exit("--syn-limit must be positive")
    if a.arm == "FT" and not a.init:
        sys.exit("arm FT needs --init")
    if a.arm in ("S", "M") and a.plans and not (a.smoke and a.arm == "M"):
        sys.exit("--k has no meaning for arm S or M (M uses the whole train split)")
    a.lr = a.lr if a.lr is not None else (2e-4 if a.arm == "FT" else 1e-3)
    a.k = a.crops                                                       # the name fit() reads
    if a.arm != "M":
        a.mix = 0.0
    os.makedirs(a.out, exist_ok=True); os.makedirs(a.tmp, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t00 = time.time()
    if a.smoke:
        root, cvc_root = a.smoke.split("|")
        tr = [l.strip() for l in open(os.path.join(root, "train.txt")) if l.strip()]
        lists = {"train": tr[:-12], "val": tr[-12:-6], "test": tr[-6:]}
    else:
        root, lists = tw.get_cubicasa(a.tmp, splits=("train", "val", "test"))
        cvc_root = get_cvc(a.tmp)
    print({k: len(v) for k, v in lists.items()}, f"benchmarks ready in {time.time() - t00:.0f} s; device {dev}", flush=True)
    _H = rescore.official_house()
    os.environ["CC5K_NO_PIP"] = "1"
    res = {"arm": a.arm, "k": a.plans, "seed": a.seed, "smoke": bool(a.smoke), "encoder": a.encoder}

    real = None
    if a.arm in ("R", "M", "FT"):
        names = sorted(lists["train"])
        order = np.random.default_rng(1000 + a.seed).permutation(len(names))
        k = a.plans or len(names)
        pick = sorted(int(i) for i in order[:k])
        ok, bad = prep_real(root, [(i, names[i]) for i in pick], os.path.join(a.tmp, "cc_train"), 1 if a.smoke else a.conv_workers)
        keep = set(ok)
        real = [r for r in tw.build_index(os.path.join(a.tmp, "cc_train")) if r[0] in keep]
        res.update(real_plans_asked=k, real_plans_used=len(real), real_plan_failures=bad, real_plans=[names[i] for i in sorted(keep)])
        print("real plans in training:", len(real), "of", k, flush=True)
        if len(real) < max(1, int(0.97 * k)):
            sys.exit("too many real plans failed to convert: stop")
    syn = held = None
    if a.arm in ("S", "M"):
        index = tw.build_index(a.syn)
        print(len(index), "synthetic pages indexed", flush=True)
        if len(index) < 20:
            sys.exit("too few synthetic pages: stop")
        held = index[-200:] if len(index) > 2000 else index[-4:]
        syn = index[:-len(held)]
        res["syn_pages_available"] = len(syn)
        if a.syn_limit:
            if len(syn) < a.syn_limit:
                sys.exit(f"--syn-limit {a.syn_limit} but only {len(syn)} training sheets: stop")
            syn = syn[:a.syn_limit]                                      # the index is sorted by seed: the first N seeds
        res.update(syn_limit=a.syn_limit or None, syn_pages_used=len(syn), syn_seed_first=syn[0][0], syn_seed_last=syn[-1][0])
        print("synthetic pages in training:", len(syn), "| limit", a.syn_limit or "none", "| seeds", syn[0][0], "to", syn[-1][0], flush=True)
    snapshot = None
    if a.arm != "S":
        vsub = sorted(lists["val"])[::10] if not a.smoke else lists["val"][:2]
        snapshot = val_scorer(root, vsub, dev)
        res["val_snapshot_plans"] = len(vsub)
    train, train2 = (syn, real) if a.arm == "M" else ((syn, None) if a.arm == "S" else (real, None))
    ema, best_state, info = tw.fit(a, dev, train, held, train2, snapshot)
    res["train"] = info
    res["params"] = info["params"]
    json.dump(res, open(os.path.join(a.out, "results.json"), "w"), indent=1)

    def score(model, tag):
        model.eval()
        out = {}
        for name, fn in (("cubicasa_test", lambda: score_cubicasa(model, dev, root, lists["test"])),
                         ("cvc_fp", lambda: score_cvc(model, dev, cvc_root, 2 if a.smoke else 0))):
            t0 = time.time()
            try:
                out[name] = fn()
                print(tag, name, f"{time.time() - t0:.0f} s", json.dumps({k: v for k, v in out[name].items() if k not in ("per_plan", "failures", "per_plan_counts")}), flush=True)
            except Exception as e:
                out[name + "_error"] = repr(e)
                print(tag, name, "failed:", repr(e), flush=True)
            res[tag] = out
            json.dump(res, open(os.path.join(a.out, "results.json"), "w"), indent=1)

    score(ema, "last_weights")
    if best_state is not None:
        ema.load_state_dict(best_state)
        score(ema, "best_on_validation")
    else:
        res["best_on_validation"] = "the last weights" if snapshot else "not used (no real data in this arm)"
    ck = os.path.join(a.out, "walls_ckpt.pt")
    if os.path.exists(ck):
        os.remove(ck)
    json.dump(res, open(os.path.join(a.out, "results.json"), "w"), indent=1)
    print("done", a.arm, a.plans, "seed", a.seed, flush=True)


if __name__ == "__main__":
    main()
