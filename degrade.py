"""What printing, copying, scanning and photographing do to a drawing. Geometric changes move the label maps with the
picture (nearest neighbour), so labels stay exact.

    degrade(img, maps, rng, level=None) -> img, maps, ops     maps = list of uint8 maps (label, lookalike)

Levels: clean (a vector PDF render), light, medium, heavy. Steps, each with its own chance:
  paper tone and uneven light, yellowing; blueprint (white on blue), diazo (blue on white), sepia
  skew (0.2-3 deg), phone-photo perspective with shading
  ink spread or thinning, toner dropout (broken lines), Kanungo edge noise (pixels near edges flip), speckle
  binarisation (fax / 1-bit scan), halftone screen on greys
  show-through of the back side, fold crease, punch holes, a stamp, dark scanner bands at the page edge
  blur, resolution loss (down and up), JPEG blocking
Kanungo et al.: flip probability alpha0 * exp(-alpha * d^2) by distance d from an edge, plus a closing (scanner blur).
"""
import math

import cv2
import numpy as np

LEVELS = {"clean": 0.22, "light": 0.33, "medium": 0.30, "heavy": 0.15}


def _warp(img, maps, M, persp=False, border=(255, 255, 255)):
    H, W = img.shape[:2]
    f = cv2.warpPerspective if persp else cv2.warpAffine
    img = f(img, M, (W, H), flags=cv2.INTER_LINEAR, borderValue=border)
    maps = [f(m, M, (W, H), flags=cv2.INTER_NEAREST, borderValue=0) for m in maps]
    return img, maps


PRODUCTION = {"clean": 0.62, "light": 0.3, "medium": 0.08}


def _mild(img, maps, rng, level):
    """What happens to a production PDF on its way to us: a render, sometimes printed and rescanned cleanly."""
    ops = [level]
    H, W = img.shape[:2]
    s = {"clean": 0.0, "light": 0.6, "medium": 1.0}[level]
    if rng.random() < 0.025:                                   # a CAD screen grab: light lines on black
        img = 255 - img
        ops.append("inverted")
    if rng.random() < 0.35 * s:
        tone = np.array([rng.uniform(238, 255), rng.uniform(240, 255), rng.uniform(242, 255)], np.float32)
        img = np.clip(img.astype(np.float32) / 255 * tone, 0, 255).astype(np.uint8)
        ops.append("paper")
    if rng.random() < 0.25 * s:
        a = float(rng.normal(0, 0.5))
        M = cv2.getRotationMatrix2D((W / 2, H / 2), a, 1.0)
        img, maps = _warp(img, maps, M, border=tuple(int(v) for v in img[2, 2]))
        ops.append(f"skew{a:.1f}")
    if rng.random() < 0.3 * s:
        sg = rng.uniform(0.3, 0.6)
        img = cv2.GaussianBlur(img, (0, 0), sg)
        ops.append(f"blur{sg:.1f}")
    if rng.random() < 0.2 * s:
        img = np.clip(img.astype(np.float32) + rng.normal(0, rng.uniform(2, 5), img.shape), 0, 255).astype(np.uint8)
        ops.append("noise")
    q = int(rng.integers(72, 96)) if s else int(rng.integers(88, 97))
    img = cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])[1], 1)
    ops.append(f"jpeg{q}")
    return img, maps, ops


def degrade(img, maps, rng, level=None, production=False):
    if production:
        names = list(PRODUCTION)
        level = level or names[int(rng.choice(len(names), p=list(PRODUCTION.values())))]
        return _mild(img, maps, rng, level)
    ops = []
    if level is None:
        names = list(LEVELS)
        level = names[int(rng.choice(len(names), p=list(LEVELS.values())))]
    ops.append(level)
    if level == "clean":
        if rng.random() < 0.3:
            q = int(rng.integers(80, 96))
            img = cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])[1], 1)
            ops.append(f"jpeg{q}")
        return img, maps, ops
    s = {"light": 0.5, "medium": 1.0, "heavy": 1.6}[level]
    H, W = img.shape[:2]
    g = img.astype(np.float32)
    ink = 255.0 - g.mean(2)                                    # 0 paper .. 255 black
    # -------- ink changes (before paper)
    if rng.random() < 0.25 * s:
        k = int(rng.choice([2, 3]))
        if rng.random() < 0.5:
            img = cv2.erode(img, np.ones((k, k), np.uint8))
            ops.append("ink_spread")
        else:
            img = cv2.dilate(img, np.ones((k, k), np.uint8))
            ops.append("ink_thin")
    if rng.random() < 0.2 * s:                                 # toner dropout: little white blotches over ink
        n = int(H * W / 4000 * s)
        m = np.zeros((H, W), np.uint8)
        xs, ys = rng.integers(0, W, n), rng.integers(0, H, n)
        for x, y, r in zip(xs, ys, rng.integers(1, 4, n)):
            cv2.circle(m, (int(x), int(y)), int(r), 255, -1)
        img[m > 0] = np.maximum(img[m > 0], 225)
        ops.append("dropout")
    if rng.random() < 0.25 * s:                                # Kanungo edge noise
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        b = (gray < 128).astype(np.uint8)
        d_in = cv2.distanceTransform(b, cv2.DIST_L2, 3)
        d_out = cv2.distanceTransform(1 - b, cv2.DIST_L2, 3)
        a = rng.uniform(1.0, 2.5)
        p_flip_fg = np.exp(-a * (d_in - 1) ** 2) * rng.uniform(0.15, 0.6) * (b > 0)
        p_flip_bg = np.exp(-a * (d_out - 1) ** 2) * rng.uniform(0.05, 0.4) * (b == 0)
        r = rng.random((H, W))
        to_white = r < p_flip_fg
        to_black = r < p_flip_bg
        img[to_white] = 255
        img[to_black] = 0
        if rng.random() < 0.5:
            img = cv2.morphologyEx(img, cv2.MORPH_CLOSE, np.ones((2, 2), np.uint8))
        ops.append("kanungo")
    if rng.random() < 0.06 * s:                                # halftone screen on greys
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
        p = rng.uniform(3, 6)
        yy, xx = np.mgrid[0:H, 0:W]
        a = math.radians(rng.choice([15, 45, 75]))
        u, v = xx * math.cos(a) + yy * math.sin(a), -xx * math.sin(a) + yy * math.cos(a)
        screen = (np.cos(2 * np.pi * u / p) * np.cos(2 * np.pi * v / p) + 1) / 2 * 255
        mid = (gray > 40) & (gray < 230)
        out = np.where(gray < screen, 0, 255).astype(np.uint8)
        img[mid] = out[mid][:, None]
        ops.append("halftone")
    # -------- paper, light, colour schemes
    q = rng.random()
    if q < 0.03:                                               # blueprint: white lines on blue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
        blue = np.array([140, 70, 20], np.float32)
        img = (blue * gray[..., None] + np.array([235, 225, 220]) * (1 - gray[..., None])).astype(np.uint8)
        ops.append("blueprint")
    elif q < 0.07:                                             # diazo: blue-violet lines on off-white
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
        line = np.array([150, 60, 60], np.float32)
        paper = np.array([235, 240, 242], np.float32)
        img = (paper * gray[..., None] + line * (1 - gray[..., None])).astype(np.uint8)
        ops.append("diazo")
    elif q < 0.10:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
        img = (np.array([200, 225, 240]) * gray[..., None] + np.array([30, 50, 90]) * (1 - gray[..., None])).astype(np.uint8)
        ops.append("sepia")
    if rng.random() < 0.45 * s:                                # paper tone + uneven light
        tone = np.array([rng.uniform(215, 255), rng.uniform(220, 255), rng.uniform(225, 255)], np.float32)
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        cx, cy = rng.uniform(0, W), rng.uniform(0, H)
        light = 1 - rng.uniform(0.0, 0.18 * s) * (((xx - cx) / W) ** 2 + ((yy - cy) / H) ** 2)
        f = img.astype(np.float32) / 255
        img = np.clip(f * tone * light[..., None], 0, 255).astype(np.uint8)
        ops.append("paper")
    if rng.random() < 0.05 * s:                                # show-through of the back side
        back = cv2.flip(img, 1)
        a = rng.uniform(0.05, 0.12)
        img = np.minimum(img, (255 - (255 - back.astype(np.float32)) * a).astype(np.uint8))
        ops.append("show_through")
    if rng.random() < 0.06 * s:                                # fold crease
        x = int(rng.uniform(0.2, 0.8) * W)
        w = int(rng.integers(3, 12))
        prof = (1 - 0.18 * np.exp(-((np.arange(W) - x) / w) ** 2)).astype(np.float32)
        img = (img.astype(np.float32) * prof[None, :, None]).astype(np.uint8)
        cv2.line(img, (x, 0), (x, H), (150, 150, 150), 1)
        ops.append("fold")
    if rng.random() < 0.03 * s:                                # punch holes
        x = int(rng.integers(15, 40))
        for y in (H * 0.3, H * 0.7):
            cv2.circle(img, (x, int(y)), int(rng.integers(8, 14)), (60, 60, 60), -1)
        ops.append("holes")
    if rng.random() < 0.04 * s:                                # stamp
        c = (int(rng.uniform(0.1, 0.9) * W), int(rng.uniform(0.1, 0.9) * H))
        r = int(rng.integers(30, 70))
        col = (40, 40, 190) if rng.random() < 0.6 else (160, 70, 30)
        over = img.copy()
        cv2.circle(over, c, r, col, 3)
        cv2.circle(over, c, int(r * 0.78), col, 1)
        cv2.putText(over, str(rng.choice(["APPROVED", "COPY", "HYVAKSYTTY", "RECEIVED"])), (c[0] - r + 6, c[1] + 5), cv2.FONT_HERSHEY_SIMPLEX, r / 75, col, 2)
        img = cv2.addWeighted(over, 0.75, img, 0.25, 0)
        ops.append("stamp")
    if rng.random() < 0.06 * s:                                # dark scanner bands
        side = rng.choice(["l", "r", "t", "b"])
        w = int(rng.integers(10, max(12, int(0.08 * min(H, W)))))
        g = int(rng.integers(90, 170))
        if side == "l":
            img[:, :w] = g
        elif side == "r":
            img[:, -w:] = g
        elif side == "t":
            img[:w] = g
        else:
            img[-w:] = g
        ops.append("band")
    # -------- geometry
    if rng.random() < 0.3 * s:                                 # skew
        a = float(rng.normal(0, 1.2)) if rng.random() < 0.8 else float(rng.uniform(-3, 3))
        M = cv2.getRotationMatrix2D((W / 2, H / 2), a, 1.0)
        img, maps = _warp(img, maps, M, border=tuple(int(v) for v in img[2, 2]))
        ops.append(f"skew{a:.1f}")
    if rng.random() < 0.05 * s:                                # phone photo
        d = min(H, W) * rng.uniform(0.02, 0.07)
        src = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
        dst = src + rng.uniform(-d, d, (4, 2)).astype(np.float32)
        M = cv2.getPerspectiveTransform(src, dst)
        img, maps = _warp(img, maps, M, persp=True, border=(120, 120, 120))
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        sh = 1 - rng.uniform(0.1, 0.3) * (xx / W if rng.random() < 0.5 else yy / H)
        img = np.clip(img.astype(np.float32) * sh[..., None], 0, 255).astype(np.uint8)
        ops.append("photo")
    # -------- capture
    if rng.random() < 0.12 * s:                                # 1-bit scan
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        thr = int(rng.integers(120, 200))
        b = np.where(gray < thr, 0, 255).astype(np.uint8)
        img = cv2.cvtColor(b, cv2.COLOR_GRAY2BGR)
        ops.append("binary")
    if rng.random() < 0.35 * s:
        sg = rng.uniform(0.4, 1.3)
        img = cv2.GaussianBlur(img, (0, 0), sg)
        ops.append(f"blur{sg:.1f}")
    if rng.random() < 0.3 * s:                                 # lost resolution
        f = rng.uniform(0.35, 0.8)
        small = cv2.resize(img, (max(8, int(W * f)), max(8, int(H * f))), interpolation=cv2.INTER_AREA)
        img = cv2.resize(small, (W, H), interpolation=cv2.INTER_LINEAR)
        ops.append(f"lowres{f:.2f}")
    if rng.random() < 0.3 * s:
        sd = rng.uniform(3, 12)
        img = np.clip(img.astype(np.float32) + rng.normal(0, sd, img.shape), 0, 255).astype(np.uint8)
        ops.append("noise")
    if rng.random() < 0.08 * s:                                # speckle
        n = int(H * W * rng.uniform(1e-4, 8e-4))
        img[rng.integers(0, H, n), rng.integers(0, W, n)] = 0
        ops.append("speckle")
    if rng.random() < 0.6:
        qj = int(rng.integers(25, 92))
        img = cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, qj])[1], 1)
        ops.append(f"jpeg{qj}")
    return img, maps, ops
