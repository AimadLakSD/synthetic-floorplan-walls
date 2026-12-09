"""Train a wall segmenter on synthetic sheets only, then score it once on real benchmarks. One self-contained file.

    python train_walls.py --data '/kaggle/input/*/walls_*.tar' --hours 8 --out /kaggle/working --eval cubicasa,cvc

Training data: tars made by build.py (pages/<seed>.jpg + pages/<seed>_lab.png), read by offset without unpacking.
No real image and no pretrained weight is used in training. Classes: 0 paper, 1 wall, 2 window in a wall, 3 door in
a wall, 4 column, 5 railing; curtain walls, low/site walls and walls to be demolished are ignored in the loss.

Each step: 5 pages x 3 crops of 512 px. A crop is cut at a random scale (0.3x to 2.5x, so walls of about 1 to 60 px),
70% of the time centred on a wall pixel, turned and flipped, then given the damage real scans have (grey, blur, lost
resolution, 1-bit, noise, JPEG, ink spread, paper tone, rare inversion). Loss: cross-entropy + Dice on wall-with-openings.
Model: a residual U-Net from scratch (about 17 M weights). AdamW, cosine over the time budget, AMP, weight EMA.
Round 3 (arm.py --encoder resnet34-imagenet): the same decoder on an ImageNet-pretrained ResNet-34 encoder
(ResNet34UNet; everything else unchanged). Checkpoints carry 'arch'; load any of them with load_model(path, dev).

Scoring protocol, fixed before the run (README "The test it is aimed at"):
  CubiCasa5K, official test split (400): wall IoU, counts pooled over plans at F1_original size. Wall = wall polygons
    of the SVG (they run through doors and windows). Config A "no real data at all": scales 1.0 and 0.5 averaged,
    flip, threshold 0.5. Config B "selected on the real validation split": one scale and one threshold chosen on the
    official val split (400). Also reported: openings cut out (wall class against wall polygons minus doors/windows).
  CVC-FP, all 122 plans: per-image Jaccard on ink pixels only, mean over images, config A, walls without openings.
The GT rasteriser is our own reading of the SVGs (not the CubiCasa repo's code).
"""
import argparse
import glob
import json
import math
import os
import random
import re
import subprocess
import sys
import tarfile
import time
import xml.etree.ElementTree as ET
import zipfile

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

NC = 6
MAP = np.full(256, 255, np.uint8)
MAP[[0, 1, 2, 3, 4, 6]] = [0, 1, 2, 3, 4, 5]
S = 512


# ------------------------------------------------------------------ data
def build_index(pattern):
    """-> list of (container, img (offset, size) or path, lab (offset, size) or path), sorted by seed."""
    items = {}
    for p in sorted(glob.glob(pattern, recursive=True)):
        if p.endswith(".tar"):
            with tarfile.open(p) as tf:
                for m in tf:
                    n = os.path.basename(m.name)
                    if n.endswith("_lab.png"):
                        items.setdefault(int(n[:-8]), {})["lab"] = (p, m.offset_data, m.size)
                    elif n.endswith(".jpg") or n.endswith(".png"):
                        items.setdefault(int(n[:-4]), {})["img"] = (p, m.offset_data, m.size)
        elif os.path.isdir(p):
            for f in glob.glob(os.path.join(p, "*_lab.png")):
                im = next((f[:-8] + e for e in (".jpg", ".png") if os.path.exists(f[:-8] + e)), None)
                if im:
                    items[int(os.path.basename(f)[:-8])] = {"img": (im, -1, 0), "lab": (f, -1, 0)}
    return [(s, v["img"], v["lab"]) for s, v in sorted(items.items()) if "img" in v and "lab" in v]


_fh = {}


def _read(ref):
    p, off, size = ref
    if off < 0:
        return np.fromfile(p, np.uint8)
    f = _fh.get(p)
    if f is None:
        f = _fh[p] = open(p, "rb")
    f.seek(off)
    return np.frombuffer(f.read(size), np.uint8)


def damage(img, rng):
    """What copying and scanning do; the picture only (geometry is untouched)."""
    if rng.random() < 0.25:
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        img = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
    if rng.random() < 0.10:
        k = np.ones((2, 2), np.uint8)
        img = cv2.erode(img, k) if rng.random() < 0.5 else cv2.dilate(img, k)
    if rng.random() < 0.2:
        a, b = rng.uniform(0.75, 1.0), rng.uniform(-10, 25)
        tone = np.array([rng.uniform(0.9, 1.0), rng.uniform(0.92, 1.0), rng.uniform(0.94, 1.0)], np.float32)
        img = np.clip(img.astype(np.float32) * a * tone + b, 0, 255).astype(np.uint8)
    if rng.random() < 0.3:
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.4, 1.6))
    if rng.random() < 0.25:
        f = rng.uniform(0.4, 0.8)
        h, w = img.shape[:2]
        img = cv2.resize(cv2.resize(img, (max(8, int(w * f)), max(8, int(h * f))), interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_LINEAR)
    if rng.random() < 0.12:
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        img = cv2.cvtColor(np.where(g < rng.uniform(110, 200), 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    if rng.random() < 0.3:
        img = np.clip(img.astype(np.float32) + rng.normal(0, rng.uniform(3, 14), img.shape), 0, 255).astype(np.uint8)
    if rng.random() < 0.4:
        img = cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(20, 86))])[1], 1)
    if rng.random() < 0.03:
        img = 255 - img
    return img


class Pages(torch.utils.data.Dataset):
    def __init__(self, index, k=3, size=S, length=1 << 30, train=True, seed=None, index2=None, mix=0.0):
        self.index, self.k, self.size, self.length, self.train = index, k, size, length, train
        self.seed, self.index2, self.mix = seed, index2, mix     # index2: a second source, drawn with probability mix

    def __len__(self):
        return self.length if self.train else len(self.index)

    def __getitem__(self, i):
        if not self.train:
            rng = np.random.default_rng(i)
        elif self.seed is None:
            rng = np.random.default_rng((os.getpid() * 1000003 + i * 7919 + int(time.time() * 1000)) % (1 << 32))
        else:
            rng = np.random.default_rng([self.seed, i])
        src_index = self.index2 if (self.train and self.index2 and rng.random() < self.mix) else self.index
        _, ri, rl = src_index[int(rng.integers(len(src_index))) if self.train else i]
        s = float(math.exp(rng.uniform(math.log(0.3), math.log(2.5)))) if self.train else 1.0
        red = self.train and s <= 0.5                       # small scales: decode the JPEG at half size
        img = cv2.imdecode(_read(ri), cv2.IMREAD_REDUCED_COLOR_2 if red else cv2.IMREAD_COLOR)
        lab = cv2.imdecode(_read(rl), cv2.IMREAD_GRAYSCALE)
        if red:
            lab = cv2.resize(lab, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
            s *= 2
        H, W = lab.shape
        sub = lab[::8, ::8]
        wy, wx = np.nonzero((sub >= 1) & (sub <= 3))
        xs, ys = [], []
        for _ in range(self.k):
            src = int(round(self.size / s))
            if len(wy) and (not self.train or rng.random() < 0.7):
                j = int(rng.integers(len(wy)))
                cy, cx = wy[j] * 8 + rng.integers(-src // 3, src // 3 + 1), wx[j] * 8 + rng.integers(-src // 3, src // 3 + 1)
            else:
                cy, cx = rng.integers(0, H), rng.integers(0, W)
            y0, x0 = int(cy - src // 2), int(cx - src // 2)
            a0, b0, a1, b1 = max(y0, 0), max(x0, 0), min(y0 + src, H), min(x0 + src, W)
            ci = np.full((src, src, 3), 255, np.uint8)
            cl = np.zeros((src, src), np.uint8)
            if a1 > a0 and b1 > b0:
                ci[a0 - y0:a1 - y0, b0 - x0:b1 - x0] = img[a0:a1, b0:b1]
                cl[a0 - y0:a1 - y0, b0 - x0:b1 - x0] = lab[a0:a1, b0:b1]
            if src != self.size:
                ci = cv2.resize(ci, (self.size, self.size), interpolation=cv2.INTER_AREA if src > self.size else cv2.INTER_LINEAR)
                cl = cv2.resize(cl, (self.size, self.size), interpolation=cv2.INTER_NEAREST)
            if self.train:
                kk = int(rng.integers(4))
                ci, cl = np.rot90(ci, kk), np.rot90(cl, kk)
                if rng.random() < 0.5:
                    ci, cl = ci[:, ::-1], cl[:, ::-1]
                ci, cl = np.ascontiguousarray(ci), np.ascontiguousarray(cl)
                if rng.random() < 0.25:
                    M = cv2.getRotationMatrix2D((self.size / 2, self.size / 2), float(rng.uniform(-12, 12)), 1.0)
                    ci = cv2.warpAffine(ci, M, (self.size, self.size), flags=cv2.INTER_LINEAR, borderValue=(255, 255, 255))
                    cl = cv2.warpAffine(cl, M, (self.size, self.size), flags=cv2.INTER_NEAREST, borderValue=0)
                ci = damage(ci, rng)
            xs.append(torch.from_numpy(ci).permute(2, 0, 1))
            ys.append(torch.from_numpy(MAP[cl]))
        return torch.stack(xs), torch.stack(ys)


def collate(b):
    return torch.cat([x for x, _ in b]), torch.cat([y for _, y in b])


def norm(x):
    return x.float().div_(127.5).sub_(1.0)


# ------------------------------------------------------------------ model
class Block(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.c1, self.b1 = nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o)
        self.c2, self.b2 = nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o)
        self.sk = None if i == o else nn.Conv2d(i, o, 1, bias=False)

    def forward(self, x):
        y = F.relu(self.b1(self.c1(x)), inplace=True)
        y = self.b2(self.c2(y))
        return F.relu(y + (x if self.sk is None else self.sk(x)), inplace=True)


class UNet(nn.Module):
    def __init__(self, widths=(32, 64, 128, 256, 384, 512), nc=NC):
        super().__init__()
        self.enc = nn.ModuleList()
        i = 3
        for w in widths:
            self.enc.append(nn.Sequential(Block(i, w), Block(w, w)))
            i = w
        self.dec = nn.ModuleList()
        for w in reversed(widths[:-1]):
            self.dec.append(nn.Sequential(Block(i + w, w), Block(w, w)))
            i = w
        self.head = nn.Conv2d(i, nc, 1)

    def forward(self, x):
        skips = []
        for j, e in enumerate(self.enc):
            if j:
                x = F.max_pool2d(x, 2)
            x = e(x)
            skips.append(x)
        skips.pop()
        for d in self.dec:
            sk = skips.pop()
            x = F.interpolate(x, size=sk.shape[-2:], mode="bilinear", align_corners=False)
            x = d(torch.cat([x, sk], 1))
        return self.head(x)


class ResNet34UNet(nn.Module):
    """The pretrained-encoder variant (PREREG Round 3): the UNet above with its encoder levels 1/2 .. 1/32 replaced by
    torchvision's ResNet-34 (stem 64 @1/2, layer1 64 @1/4, layer2 128 @1/8, layer3 256 @1/16, layer4 512 @1/32).
    The full-resolution level is the UNet's own first level (Block(3, 32), Block(32, 32), from scratch: ResNet has no
    stride-1 feature), and the decoder is the UNet's decoder with the same widths (384, 256, 128, 64, 32) and the same
    1x1 head to NC classes. Input is what norm() makes (uint8 / 127.5 - 1); forward() turns it into ImageNet's
    normalisation itself, so predict(), fit() and every scorer are unchanged.
    pretrained=True downloads the ImageNet weights (torchvision IMAGENET1K_V1) at construction time -- on Kaggle that
    needs the notebook's internet (enabled by make_arm_kernel.py). load_model() builds it with pretrained=False."""

    def __init__(self, widths=(32, 64, 128, 256, 384, 512), nc=NC, pretrained=True):
        super().__init__()
        import torchvision
        r = torchvision.models.resnet34(weights=torchvision.models.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu)
        self.pool, self.layers = r.maxpool, nn.ModuleList([r.layer1, r.layer2, r.layer3, r.layer4])
        self.full = nn.Sequential(Block(3, widths[0]), Block(widths[0], widths[0]))
        enc = (widths[0], 64, 64, 128, 256, 512)                 # channels of the 6 skip levels, full res to 1/32
        self.dec = nn.ModuleList()
        i = enc[-1]
        for w, sk in zip(reversed(widths[:-1]), reversed(enc[:-1])):
            self.dec.append(nn.Sequential(Block(i + sk, w), Block(w, w)))
            i = w
        self.head = nn.Conv2d(i, nc, 1)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)

    def forward(self, x):
        skips = [self.full(x)]
        # norm() gives (BGR as cv2 reads it) in [-1, 1]; torchvision's weights expect RGB in [0, 1], ImageNet-normalised
        z = ((x.flip(1) + 1) * 0.5 - self.mean) / self.std
        z = self.stem(z)
        skips.append(z)
        z = self.pool(z)
        for layer in self.layers:
            z = layer(z)
            skips.append(z)
        x = skips.pop()
        for d in self.dec:
            sk = skips.pop()
            x = F.interpolate(x, size=sk.shape[-2:], mode="bilinear", align_corners=False)
            x = d(torch.cat([x, sk], 1))
        return self.head(x)


ARCHS = ("unet", "resnet34-imagenet")


def make_model(arch="unet", widths=(32, 64, 128, 256, 384, 512), pretrained=True):
    """arch: 'unet' (the from-scratch residual U-Net) or 'resnet34-imagenet' (ResNet34UNet)."""
    if arch == "unet":
        return UNet(tuple(widths))
    if arch == "resnet34-imagenet":
        return ResNet34UNet(tuple(widths), pretrained=pretrained)
    raise ValueError(f"unknown arch {arch!r} (known: {ARCHS})")


def load_model(path, dev):
    """Rebuild the right network from any checkpoint this code has written, load its weights, -> model (eval, on dev).
    Checkpoints without 'arch' (everything before Round 3) are the UNet with ck['widths'] (default: the full widths).
    A half-precision state dict (the released weights) is cast to float32 before loading. A bare state dict (no 'ema'
    key) is accepted too (its arch read from the key names). The other checkpoint fields are kept as model.meta (e.g. model.meta.get('step'))."""
    ck = torch.load(path, map_location="cpu")
    sd = ck["ema"] if isinstance(ck, dict) and "ema" in ck else ck
    meta = {k: v for k, v in ck.items() if k != "ema"} if sd is not ck else {}
    sd = {k: (v.float() if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in sd.items()}
    arch = meta.get("arch") or ("resnet34-imagenet" if any(k.startswith("layers.") for k in sd) else "unet")
    model = make_model(arch, tuple(meta.get("widths") or (32, 64, 128, 256, 384, 512)), pretrained=False)
    model.load_state_dict(sd)
    model.meta = meta
    return model.eval().to(dev)


def loss_fn(logits, y):
    # fp32 on purpose: on fp16 logits the pixel count (millions) overflows half precision, the loss reads NaN and its
    # gradient is zero -- run 1 (3 Dec) trained on the dice term alone because of this.
    logits = logits.float()
    ce = F.cross_entropy(logits, y.long(), ignore_index=255)
    p = logits.softmax(1)
    pw = p[:, 1] + p[:, 2] + p[:, 3]
    ok = (y != 255).float()
    t = ((y >= 1) & (y <= 3)).float()
    inter = (pw * t * ok).sum((1, 2))
    dice = 1 - (2 * inter + 1) / ((pw * ok).sum((1, 2)) + (t * ok).sum((1, 2)) + 1)
    return ce + 0.5 * dice.mean(), ce.detach()


# ------------------------------------------------------------------ inference
@torch.no_grad()
def predict(model, img, scales, dev, tile=768, ov=128, flip=True):
    """-> (2, H, W) float32: P(wall body), P(door or window in a wall), averaged over scales (and a mirror)."""
    H, W = img.shape[:2]
    out = torch.zeros(2, H, W)
    win = torch.hann_window(tile + 2, periodic=False)[1:-1]
    w2 = (win[:, None] * win[None, :] + 1e-3).to(dev)
    for s in scales:
        h, w = max(32, int(round(H * s))), max(32, int(round(W * s)))
        im = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR) if s != 1 else img
        ph, pw = max(tile, h), max(tile, w)
        x = torch.full((3, ph, pw), 255, dtype=torch.uint8)
        x[:, :h, :w] = torch.from_numpy(np.ascontiguousarray(im)).permute(2, 0, 1)
        acc = torch.zeros(2, ph, pw, device=dev)
        wsum = torch.zeros(1, ph, pw, device=dev)
        step = tile - ov
        ys = sorted(set(list(range(0, ph - tile, step)) + [ph - tile]))
        xs = sorted(set(list(range(0, pw - tile, step)) + [pw - tile]))
        for y in ys:
            for x0 in xs:
                t = norm(x[None, :, y:y + tile, x0:x0 + tile].to(dev))
                with torch.autocast("cuda", enabled=dev.type == "cuda"):
                    lg = model(t)
                    if flip:
                        lg = lg + model(t.flip(3)).flip(3)
                p = lg.float().softmax(1)[0]
                acc[:, y:y + tile, x0:x0 + tile] += torch.stack([p[1], p[2] + p[3]]) * w2
                wsum[:, y:y + tile, x0:x0 + tile] += w2
        p = (acc / wsum)[:, :h, :w]
        if (h, w) != (H, W):
            p = F.interpolate(p[None], size=(H, W), mode="bilinear", align_corners=False)[0]
        out += p.cpu()
    return (out / len(scales)).numpy()


# ------------------------------------------------------------------ benchmarks
NS = "{http://www.w3.org/2000/svg}"


def _pts(p):
    v = [float(x) for x in re.split(r"[ ,]+", p.get("points").strip()) if x]
    return np.round(np.array(v, np.float32).reshape(-1, 2) * 16).astype(np.int32)


def cubicasa_gt(svg, H, W):
    """Wall polygons (they run through doors and windows) and door/window polygons, in the F1_scaled frame."""
    wall, op = np.zeros((H, W), np.uint8), np.zeros((H, W), np.uint8)
    for g in ET.parse(svg).getroot().iter(NS + "g"):
        c = (g.get("class") or "").split(" ")[0]
        if c in ("Wall", "Door", "Window"):
            p = g.find(NS + "polygon")
            if p is not None and p.get("points"):
                cv2.fillPoly(wall if c == "Wall" else op, [_pts(p)], 1, cv2.LINE_8, shift=4)
    return wall, op


def _cnt(pred, gt):
    return np.array([int((pred & gt).sum()), int((pred & ~gt).sum()), int((~pred & gt).sum())], np.float64)


def _iou(c):
    return float(c[0] / max(c.sum(), 1))


def eval_cubicasa(model, root, names, dev, configs, out=None, grid=None):
    """configs: {name: (scales, thr)}. grid: (scales, thrs) -> counts for every pair instead (selection on val).
    Counts are weighted to F1_original size (pooled), as in the official evaluation."""
    from PIL import Image
    res = {k: {"all": np.zeros(3), "cut": np.zeros(3), "per": []} for k in configs}
    G = np.zeros((len(grid[0]), len(grid[1]), 3)) if grid else None
    cache = {}
    for n in names:
        d = os.path.join(root, n.strip("/"))
        img = cv2.imread(os.path.join(d, "F1_scaled.png"))
        if img is None:
            continue
        H, W = img.shape[:2]
        try:
            wo, ho = Image.open(os.path.join(d, "F1_original.png")).size
        except Exception:
            wo, ho = W, H
        wgt = (wo * ho) / float(W * H)
        wall, op = cubicasa_gt(os.path.join(d, "model.svg"), H, W)
        gt_all, gt_cut = wall > 0, (wall > 0) & (op == 0)
        cache.clear()

        def P(scales):
            key = tuple(scales)
            if key not in cache:
                cache[key] = predict(model, img, scales, dev)
            return cache[key]
        if grid:
            for i, s in enumerate(grid[0]):
                p = P((s,))
                for j, th in enumerate(grid[1]):
                    G[i, j] += _cnt((p[0] + p[1]) >= th, gt_all) * wgt
        for k, (scales, th) in configs.items():
            p = P(scales)
            ca, cc = _cnt((p[0] + p[1]) >= th, gt_all), _cnt(p[0] >= th, gt_cut)
            res[k]["all"] += ca * wgt
            res[k]["cut"] += cc * wgt
            res[k]["per"].append((n, _iou(ca), _iou(cc)))
    outd = {k: {"wall_iou_pooled": _iou(v["all"]), "wall_iou_openings_cut_pooled": _iou(v["cut"]),
                "wall_iou_mean_per_plan": float(np.mean([a for _, a, _ in v["per"]])) if v["per"] else None,
                "precision": float(v["all"][0] / max(v["all"][0] + v["all"][1], 1)), "recall": float(v["all"][0] / max(v["all"][0] + v["all"][2], 1)),
                "plans": len(v["per"]), "per_plan": v["per"]} for k, v in res.items()}
    if grid:
        outd["_grid"] = [[_iou(G[i, j]) for j in range(len(grid[1]))] for i in range(len(grid[0]))]
    return outd


def eval_cvc(model, root, dev, scales, th):
    """CVC-FP: per-image Jaccard on ink pixels only (the official evaluator's rule), mean over images."""
    per = []
    for svg in sorted(glob.glob(os.path.join(root, "**", "*_gt_*.svg"), recursive=True)):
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
        ink = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) < 128
        p = predict(model, img, scales, dev)
        pr, g = (p[0] >= th) & ink, (gt > 0) & ink
        per.append((stem, float((pr & g).sum() / max((pr | g).sum(), 1)), float(((p[0] + p[1] >= th) & ink & g).sum() / max((((p[0] + p[1] >= th) & ink) | g).sum(), 1))))
    return {"wall_jaccard_ink_mean": float(np.mean([a for _, a, _ in per])) if per else None,
            "wall_jaccard_ink_mean_openings_as_wall": float(np.mean([b for _, _, b in per])) if per else None, "plans": len(per), "per_plan": per}


def fetch(url, dst, tries=4):
    for _ in range(tries):
        r = subprocess.run(["wget", "-q", "-c", "--tries=3", "--timeout=60", "-O", dst, url])
        if r.returncode == 0 and os.path.getsize(dst) > 1000:
            return True
        time.sleep(20)
    return False


def get_cubicasa(tmp, splits=("val", "test")):
    """-> (root, {split: names}). The train split comes without F1_original.png (not needed to train)."""
    root = os.path.join(tmp, "cubicasa")
    mark = os.path.join(root, "_lists.json")
    if os.path.exists(mark):
        lists = json.load(open(mark))
        if all(s in lists for s in splits):
            return root, lists
    z = os.path.join(tmp, "cubicasa5k.zip")
    if not fetch("https://zenodo.org/records/2613548/files/cubicasa5k.zip?download=1", z):
        raise RuntimeError("CubiCasa5K download failed")
    with zipfile.ZipFile(z) as zf:
        names = zf.namelist()
        pre = next(n for n in names if n.endswith("test.txt"))[:-len("test.txt")]
        lists = {s: [l.strip() for l in zf.read(pre + s + ".txt").decode().splitlines() if l.strip()] for s in splits}
        want = set()
        for sp, s in lists.items():
            for n in s:
                for f in ("F1_scaled.png", "model.svg") if sp == "train" else ("F1_scaled.png", "F1_original.png", "model.svg"):
                    want.add(pre + n.strip("/") + "/" + f)
        for n in names:
            if n in want:
                dst = os.path.join(root, n[len(pre):])
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                with zf.open(n) as a, open(dst, "wb") as b:
                    b.write(a.read())
    os.remove(z)
    json.dump(lists, open(mark, "w"))
    return root, lists


# ------------------------------------------------------------------ training loop (the same for every arm)
def fit(a, dev, train, held=None, train2=None, snapshot=None):
    """a: out, hours, pages, k, lr, workers, smoke; optional seed, mix, init. train2: a second source drawn with
    probability a.mix. held: pages for the progress line only. snapshot(ema) -> score is called about 8 times over the
    budget and once at the end (its time is not counted in the budget); the best-scoring weights are kept. Only arms
    that are allowed real validation data pass it. -> (ema, best_state or None if the last weights are best, info)"""
    seed = getattr(a, "seed", None)
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
    size = 256 if a.smoke else S
    arch = getattr(a, "encoder", None) or "unet"
    # the ResNet-34 encoder is fixed, so its smoke model keeps the full decoder widths too
    widths = (8, 16, 24, 32) if a.smoke and arch == "unet" else (32, 64, 128, 256, 384, 512)
    init = getattr(a, "init", "") or ""
    model = make_model(arch, widths, pretrained=not init).to(dev).to(memory_format=torch.channels_last)
    ema = make_model(arch, widths, pretrained=False).to(dev).to(memory_format=torch.channels_last)
    if init:
        rng_state = torch.get_rng_state()                       # building m0 draws random weights: keep the stream as before
        m0 = load_model(init, torch.device("cpu"))
        torch.set_rng_state(rng_state)
        if m0.meta.get("arch", "unet") != arch:
            sys.exit(f"--init weights are {m0.meta.get('arch', 'unet')!r}, this run is {arch!r}: stop")
        print("start from", init, "| step", m0.meta.get("step"), "|", model.load_state_dict(m0.state_dict()), flush=True)
        del m0
    ema.load_state_dict(model.state_dict())
    for p in ema.parameters():
        p.requires_grad_(False)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{n_params / 1e6:.1f} M weights | arch {arch}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    scaler = torch.cuda.amp.GradScaler(enabled=dev.type == "cuda")
    ds = Pages(train, a.k, size, seed=seed, index2=train2, mix=getattr(a, "mix", 0.0) or 0.0)
    dl = torch.utils.data.DataLoader(ds, batch_size=a.pages, num_workers=a.workers, collate_fn=collate,
                                     persistent_workers=a.workers > 0, prefetch_factor=4 if a.workers else None, pin_memory=dev.type == "cuda")
    hv = Pages(held[:60], 2, size, train=False) if held else None
    budget = a.hours * 3600
    log = open(os.path.join(a.out, "log.jsonl"), "a")
    t0, step, last_ck, last_hv, run, nbad, paused = time.time(), 0, time.time(), time.time(), None, 0, 0.0
    info = {"pages_train": len(train), "pages_train2": len(train2) if train2 else 0, "pages_held": len(held) if held else 0,
            "args": {k: v for k, v in vars(a).items() if isinstance(v, (int, float, str, bool, type(None)))},
            "arch": arch, "params": n_params}
    meta = {"widths": list(widths), "seed": seed, "arch": arch, "params": n_params}
    curve, best, best_state, next_snap = [], -1.0, None, budget / 8

    def held_iou():
        if hv is None:
            return None
        ema.eval()
        c = np.zeros(3)
        with torch.no_grad():
            for i in range(len(hv)):
                x, y = hv[i]
                with torch.autocast("cuda", enabled=dev.type == "cuda"):
                    p = ema(norm(x.to(dev)).contiguous(memory_format=torch.channels_last)).float().argmax(1).cpu()
                ok = y != 255
                pr, gt = ((p >= 1) & (p <= 3)) & ok, ((y >= 1) & (y <= 3)) & ok
                c += [int((pr & gt).sum()), int((pr & ~gt).sum()), int((~pr & gt).sum())]
        return round(_iou(c), 4)

    def snap(el, last=False):
        nonlocal best, best_state, paused
        ts = time.time()
        sc = float(snapshot(ema))
        curve.append({"step": step, "hours": round(el / 3600, 3), "score": round(sc, 4)})
        print("snapshot:", json.dumps(curve[-1]), flush=True)
        if sc > best:
            best = sc
            best_state = None if last else {k: v.detach().cpu().clone() for k, v in ema.state_dict().items()}
        paused += time.time() - ts

    model.train()
    for x, y in dl:
        el = time.time() - t0 - paused
        if el >= budget or (a.smoke and step >= 12):
            break
        frac = el / budget
        lr = a.lr * min(1.0, (step + 1) / 800) * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * frac)))
        for g in opt.param_groups:
            g["lr"] = lr
        x = norm(x.to(dev, non_blocking=True)).contiguous(memory_format=torch.channels_last)
        y = y.to(dev, non_blocking=True)
        with torch.autocast("cuda", enabled=dev.type == "cuda"):
            logits = model(x)
        loss, ce = loss_fn(logits, y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        scaler.step(opt)
        scaler.update()
        step += 1
        d = min(0.9995, (1 + step) / (10 + step))
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.mul_(d).add_(pm.detach(), alpha=1 - d)
            for be, bm in zip(ema.buffers(), model.buffers()):
                be.copy_(bm)
        if not math.isfinite(float(ce)):
            nbad += 1
            if nbad >= 20:
                sys.exit(f"stop: cross-entropy not finite on {nbad} batches (step {step}); the class loss is not training")
        run = float(loss) if run is None or not math.isfinite(run) else 0.98 * run + 0.02 * float(loss)
        if step % 200 == 0:
            rec = {"step": step, "hours": round(el / 3600, 3), "loss": round(run, 4), "lr": round(lr, 6), "it_s": round(step / max(el, 1), 2)}
            if hv is not None and time.time() - last_hv > 1500:
                rec["held_synthetic_wall_iou"] = held_iou()
                last_hv = time.time()
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()
        if snapshot and (el >= next_snap or (a.smoke and step == 6)):
            snap(el)
            next_snap += budget / 8
        if time.time() - last_ck > 1800:
            torch.save({"ema": ema.state_dict(), "step": step, **meta}, os.path.join(a.out, "walls_ckpt.pt"))
            last_ck = time.time()
    el = time.time() - t0 - paused
    if snapshot:
        snap(el, last=True)
    info.update(steps=step, train_hours=round(el / 3600, 2), held_synthetic_wall_iou=held_iou(), loss_end=None if run is None else round(run, 4),
                bad_batches=nbad, snapshots=curve, best_snapshot=None if not curve else ("last" if best_state is None else "earlier"),
                gpu=torch.cuda.get_device_name(0) if dev.type == "cuda" else str(dev))
    torch.save({"ema": ema.state_dict(), "step": step, **meta}, os.path.join(a.out, "walls_final.pt"))
    if best_state is not None:
        torch.save({"ema": best_state, "step": step, **meta, "note": "best snapshot on validation"}, os.path.join(a.out, "walls_best.pt"))
    json.dump(info, open(os.path.join(a.out, "train_info.json"), "w"), indent=1)
    print("trained:", json.dumps(info), flush=True)
    return ema, best_state, info


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default=".")
    ap.add_argument("--hours", type=float, default=8.0)
    ap.add_argument("--pages", type=int, default=5)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--eval", default="cubicasa,cvc")
    ap.add_argument("--seed", type=int, default=None)      # None: crops drawn from the clock, as in runs 1 and 2
    ap.add_argument("--smoke", default="")                 # local code test: "cubicasa_root|cvc_root"; tiny model, TRAIN plans only
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t00 = time.time()
    index = build_index(a.data)
    print(f"{len(index)} pages indexed in {time.time() - t00:.0f} s; device {dev}", flush=True)
    if len(index) < 20:
        sys.exit("too few pages: stop")
    held = index[-200:] if len(index) > 2000 else index[-4:]
    train = index[:-len(held)]
    ema, _, info = fit(a, dev, train, held)
    ema.eval()
    results = {"train": info}
    A = ((1.0, 0.5), 0.5)
    if a.smoke:                                             # code-path test only, on TRAIN plans, untrained weights
        cc, cv_ = a.smoke.split("|")
        names = [l.strip() for l in open(os.path.join(cc, "train.txt")) if l.strip()][:3]
        r = eval_cubicasa(ema, cc, names, dev, {"A": A}, grid=((0.5, 1.0), (0.4, 0.5)))
        print("smoke cubicasa ok:", r["A"]["plans"], "plans; grid", np.array(r["_grid"]).shape)
        import shutil
        tmp = os.path.join(a.out, "cvc2")
        shutil.rmtree(tmp, ignore_errors=True)
        os.makedirs(tmp)
        for f in sorted(glob.glob(os.path.join(cv_, "*_gt_*.svg")))[:2]:
            shutil.copy(f, tmp)
            shutil.copy(os.path.join(cv_, os.path.basename(f).split("_gt_")[0] + ".png"), tmp)
        r = eval_cvc(ema, tmp, dev, (0.5,), 0.5)
        print("smoke cvc ok:", r["plans"], "plans")
        return
    tmp = "/tmp/bench"
    os.makedirs(tmp, exist_ok=True)
    if "cubicasa" in a.eval:
        try:
            root, lists = get_cubicasa(tmp)
            scales, thrs = (0.35, 0.5, 0.75, 1.0, 1.4), (0.3, 0.4, 0.5, 0.6, 0.7)
            val = eval_cubicasa(ema, root, lists["val"], dev, {"A": A}, grid=(scales, thrs))
            g = np.array(val["_grid"])
            i, j = np.unravel_index(np.argmax(g), g.shape)
            B = ((scales[i],), thrs[j])
            results["cubicasa_val"] = {"A_wall_iou_pooled": val["A"]["wall_iou_pooled"], "grid_scales": scales, "grid_thresholds": thrs, "grid_wall_iou": val["_grid"], "B_chosen": {"scale": scales[i], "threshold": thrs[j], "val_iou": float(g[i, j])}}
            json.dump(results, open(os.path.join(a.out, "results.json"), "w"), indent=1)
            print("val:", json.dumps(results["cubicasa_val"]), flush=True)
            test = eval_cubicasa(ema, root, lists["test"], dev, {"A": A, "B": B})      # the one scored run
            results["cubicasa_test"] = test
            print("TEST A:", {k: v for k, v in test["A"].items() if k != "per_plan"}, flush=True)
            print("TEST B:", {k: v for k, v in test["B"].items() if k != "per_plan"}, flush=True)
            per = sorted(test["A"]["per_plan"], key=lambda t: t[1])                    # three example pictures: lowest, median, highest
            for tag, (n, iou, _) in (("lowest", per[0]), ("median", per[len(per) // 2]), ("highest", per[-1])):
                d = os.path.join(root, n.strip("/"))
                img = cv2.imread(os.path.join(d, "F1_scaled.png"))
                p = predict(ema, img, A[0], dev)
                wall, _ = cubicasa_gt(os.path.join(d, "model.svg"), *img.shape[:2])
                pr, gt = (p[0] + p[1]) >= 0.5, wall > 0
                ov = img.copy()
                ov[pr & gt] = (0.4 * ov[pr & gt] + np.array([0, 150, 0]) * 0.6).astype(np.uint8)
                ov[pr & ~gt] = (0.4 * ov[pr & ~gt] + np.array([0, 0, 220]) * 0.6).astype(np.uint8)
                ov[~pr & gt] = (0.4 * ov[~pr & gt] + np.array([220, 120, 0]) * 0.6).astype(np.uint8)
                cv2.imwrite(os.path.join(a.out, f"example_{tag}_{iou:.3f}.jpg"), np.hstack([img, ov]), [cv2.IMWRITE_JPEG_QUALITY, 85])
        except Exception as e:
            results["cubicasa_error"] = repr(e)
            print("cubicasa failed:", repr(e), flush=True)
        json.dump(results, open(os.path.join(a.out, "results.json"), "w"), indent=1)
    if "cvc" in a.eval:
        try:
            z = os.path.join(tmp, "cvc.zip")
            if not fetch("http://dag.cvc.uab.es/DATASETS/CVC-FP.zip", z):
                raise RuntimeError("CVC-FP download failed")
            with zipfile.ZipFile(z) as zf:
                zf.extractall(os.path.join(tmp, "cvc"))
            results["cvc_fp"] = eval_cvc(ema, os.path.join(tmp, "cvc"), dev, A[0], A[1])
            print("CVC-FP:", {k: v for k, v in results["cvc_fp"].items() if k != "per_plan"}, flush=True)
        except Exception as e:
            results["cvc_error"] = repr(e)
            print("cvc failed:", repr(e), flush=True)
        json.dump(results, open(os.path.join(a.out, "results.json"), "w"), indent=1)
    print("done", flush=True)


if __name__ == "__main__":
    main()
