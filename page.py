"""One synthetic sheet: 1-3 plans in one office's look, with everything that sits around walls, then print/scan damage.

    make_page(rng, look=None, kind=None, level=None) -> img (BGR), lab (classes, render.CLASSES), kind (clutter.KIND), meta

Order of drawing inside a plan (back to front): floor fills, site objects, furniture/casework/stairs, walls and
openings, then annotation (dimensions, grid, text, tags, section cuts, overhead dashed). Page level: border, title
block, schedules, notes, north arrow, scale bar, hand marks. Then a plan may be turned (any angle) or the sheet
cropped so a plan runs off the edge, and the sheet is degraded. Label maps follow every geometric step.
Scale: pixels per metre drawn log-uniformly in 20-170 (a 300 dpi scan at 1:200 is 59 px/m, at 1:100 118 px/m),
capped so the sheet's long side stays under MAX_SIDE.

Ablations (pre-registered, `ablate=` a list of ABLATIONS names; none = generator v4 exactly, byte for byte):
    no-clutter  nothing from clutter.py reaches the sheet (floors, furniture, stairs, dimensions, grids, text, tags,
                layers, services, title blocks, schedules, hand marks...): clutter is drawn on a shadow canvas that
                shares the real label map and is thrown away. Walls, openings, columns, railings stay; kind map all 0.
    one-look    walls and openings drawn in render.one_look (solid black poche) on every sheet kind; the page's own
                look is still picked and its walls drawn on a throw-away canvas, so the random stream does not move.
    no-damage   degrade.py is skipped: the sheet is the clean render (meta degrade = ["clean"]).
    plan-only   every sheet is a "plan" sheet (the sheet draw is still made, then overridden).
Each switch keeps the random draws of v4 where it can, so the other ingredients stay as close as possible:
no-clutter and one-look leave the label map identical to v4's for the same seed; plan-only changes everything after
the sheet draw (a plan sheet draws different things).
"""
import copy
import math

import cv2
import numpy as np
from shapely.ops import unary_union

import clutter
import degrade
import building
import plan as planmod
import render

MAX_SIDE = 3400
MIN_SIDE = 900
ABLATIONS = ("no-clutter", "one-look", "no-damage", "plan-only")


def _shadow(cv):
    """no-clutter: a canvas for clutter that never reaches the sheet. Its own picture and lookalike map; the label map
    is the real one (shared), so clutter's placement tests see the walls and draw the same random numbers as in v4."""
    sh = render.Canvas(cv.H, cv.W)
    sh.lab = cv.lab
    return sh


def _walls(cv, sh, pl, st, t, rng, ablate):
    """Walls and openings into cv; sh is the canvas clutter draws on (cv itself unless no-clutter)."""
    if "one-look" in ablate:
        side = copy.deepcopy(rng)                        # the one look draws from a copy: the main stream moves as in v4
        render.draw_walls(render.Canvas(cv.H, cv.W), pl, st, t, rng)    # the page's own look, thrown away
        render.draw_walls(cv, pl, render.one_look(st), t, side)
    else:
        render.draw_walls(cv, pl, st, t, rng)
    if sh is not cv:                                     # what draw_walls does to the lookalike map, on the shadow
        sh.kind[np.isin(cv.lab, (1, 2, 3, 4, 5))] = 0


def _extent(pl, margin):
    parts = [pl.P] + pl.balconies + pl.railings + [g for _, g in pl.low_walls]
    if getattr(pl, "porch", None) is not None:
        parts.append(pl.porch)
    return unary_union(parts).buffer(margin).bounds


def _rotate(cv, ang):
    H, W = cv.H, cv.W
    M = cv2.getRotationMatrix2D((W / 2, H / 2), ang, 1.0)
    co, si = abs(M[0, 0]), abs(M[0, 1])
    nW, nH = int(H * si + W * co) + 2, int(H * co + W * si) + 2
    M[0, 2] += nW / 2 - W / 2
    M[1, 2] += nH / 2 - H / 2
    out = render.Canvas(nH, nW)
    out.img = cv2.warpAffine(cv.img, M, (nW, nH), flags=cv2.INTER_LINEAR, borderValue=(255, 255, 255))
    out.lab = cv2.warpAffine(cv.lab, M, (nW, nH), flags=cv2.INTER_NEAREST, borderValue=0)
    out.kind = cv2.warpAffine(cv.kind, M, (nW, nH), flags=cv2.INTER_NEAREST, borderValue=0)
    return out


# How much is piled on a sheet: more variety and complexity on some sheets, simplicity kept on others.
# cx scales every optional layer: bare = walls and openings only; extreme = several disciplines on one sheet.
LEVELS = {"bare": (0.07, (0.0, 0.0)), "simple": (0.20, (0.2, 0.45)), "medium": (0.33, (0.6, 1.0)), "dense": (0.27, (1.1, 1.6)), "extreme": (0.13, (1.8, 2.6))}


def _draw_plan(pl, st, ppm, margin, rng, hand, mode="plan", cx=1.0, ablate=()):
    """-> (cv, sh): the plan's canvas and the canvas its clutter went on (the same one unless no-clutter)."""
    x0, y0, x1, y1 = _extent(pl, margin)
    W, H = int(math.ceil((x1 - x0) * ppm)), int(math.ceil((y1 - y0) * ppm))
    cv = render.Canvas(H, W)
    sh = _shadow(cv) if "no-clutter" in ablate else cv
    t = render.T(ppm, -x0 * ppm, -y0 * ppm)
    ctx = clutter.Ctx(sh, pl, st, t, rng, hand)
    ctx.cx = cx
    lk = st["look"]
    clutter.floors(ctx)                                  # ceilings / tints always; hatches scale with cx inside
    if cx > 0 and rng.random() < 0.3 * cx:
        clutter.site(ctx)
    if rng.random() < min(1.0, cx * 1.6):
        clutter.furnish(ctx)
    clutter.parking(ctx)
    _walls(cv, sh, pl, st, t, rng, ablate)
    if cx <= 0:                                          # a bare sheet: at most a grid or a few room names
        q = rng.random()
        if q < 0.3:
            clutter.grid(ctx, both=rng.random() < 0.5)
        elif q < 0.5:
            clutter.room_text(ctx)
        return cv, sh
    if mode == "plan":
        if rng.random() < min(1.0, cx * 1.5):
            clutter.annotate(ctx)
        if rng.random() < 0.6 * min(1.0, cx):
            clutter.layers(ctx, density=float(rng.uniform(0.3, 0.8)) * cx)
        return cv, sh
    if rng.random() < 0.85 * min(1.0, cx * 2):
        clutter.grid(ctx, both=rng.random() < 0.7)
    if rng.random() < 0.6 * min(1.0, cx * 1.5):
        clutter.dimensions(ctx)
    if getattr(pl, "room_kinds", None):
        clutter.building_text(ctx)
    else:
        if rng.random() < 0.9:
            clutter.room_text(ctx)
        if rng.random() < 0.7 * min(1.0, cx):
            clutter.tags(ctx)
    if cx > 0.5:
        clutter.overhead(ctx)
    if cx >= 0.25:
        clutter.layers(ctx, density=cx * float(rng.uniform(0.75, 1.25)) * (0.45 if lk in ("prod_rcp", "prod_fire") else 1.0))
    if lk == "prod_rcp":
        clutter.rcp_layer(ctx)
    if mode == "services":
        clutter.services(ctx)
    elif cx >= 1.8 and rng.random() < 0.6:               # extreme: another discipline's runs over the full-strength plan
        clutter.services(ctx, fade=False)
    return cv, sh


# v2: aimed at production construction sheets rather than marketing plans: production sheets first, crisp renders at real print scales, an apartment building as the main subject.
SHEETS = {"plan": 0.15, "cd": 0.55, "services": 0.30}
CD_LOOKS = ["outline", "outline_hatch", "cad_layered", "mixed", "poche_grey", "ladder", "renovation", "outfill", "poche_black", "thin_single"]
CD_LOOK_P = [14, 18, 10, 14, 8, 4, 5, 20, 5, 2]
PLAN_LOOKS = ["poche_black", "poche_grey", "outline", "outline_hatch", "cad_layered", "mixed", "outfill", "jis_single", "ladder", "thin_single"]
CD_KINDS = (["building", "multiunit", "apartment", "office", "carpark", "house"], [0.5, 0.12, 0.06, 0.12, 0.13, 0.07])
CD_MAX = (4600, 3260)


def make_page(rng, look=None, kind=None, level=None, sheet=None, ablate=()):
    ablate = tuple(sorted(set(ablate or ())))
    bad = [a for a in ablate if a not in ABLATIONS]
    if bad:
        raise ValueError(f"unknown ablation {bad}, known: {ABLATIONS}")
    meta = {}
    names = list(SHEETS)
    mode = sheet or names[int(rng.choice(len(names), p=list(SHEETS.values())))]
    if "plan-only" in ablate:
        mode = "plan"                                    # the draw above is still made
    meta["sheet"] = mode
    lv = list(LEVELS)
    level_name = lv[int(rng.choice(len(lv), p=[LEVELS[k][0] for k in lv]))]
    cx = float(rng.uniform(*LEVELS[level_name][1]))
    meta["complexity"] = level_name
    if mode != "plan":
        kind = kind or CD_KINDS[0][int(rng.choice(len(CD_KINDS[0]), p=CD_KINDS[1]))]
        lp = np.array(CD_LOOK_P, float)
        if kind == "building":
            lp[CD_LOOKS.index("thin_single")] = 0
        if look is None:
            q = rng.random()                     # v3: the looks read off production GA, ceiling and fire sheets come first
            if kind == "carpark":
                look = "prod_ga" if q < 0.6 else CD_LOOKS[int(rng.choice(len(CD_LOOKS), p=lp / lp.sum()))]
            elif q < 0.5:
                look = "prod_ga"
            elif q < 0.64 and mode == "cd":
                look = "prod_rcp"
            elif q < 0.76 and mode == "cd":
                look = "prod_fire"
            else:
                look = CD_LOOKS[int(rng.choice(len(CD_LOOKS), p=lp / lp.sum()))]
    else:
        look = look or PLAN_LOOKS[int(rng.choice(len(PLAN_LOOKS)))]
    st = render.pick_look(rng, look)
    meta["look"] = st["look"]
    if "one-look" in ablate:
        meta["look"], meta["look_v4"] = render.ONE_LOOK, st["look"]
    # real print scales: 1:50 / 1:100 / 1:200 at 100-200 dpi -> px per metre = dpi / 0.0254 / scale
    dpi = float(rng.uniform(100, 200))
    scale = float(rng.choice([50, 100, 100, 100, 200, 200])) if mode != "plan" else float(rng.choice([50, 100, 100]))
    ppm = dpi / 0.0254 / scale
    meta["print"] = f"1:{int(scale)} at {int(dpi)} dpi"
    paper = None
    if mode != "plan":                                   # a real sheet: A0-A3 landscape at that dpi
        pname = str(rng.choice(["A1", "A1", "A1", "A0", "A2", "A3"]))
        pw, ph = {"A0": (1189, 841), "A1": (841, 594), "A2": (594, 420), "A3": (420, 297)}[pname]
        pw, ph = pw / 25.4 * dpi, ph / 25.4 * dpi
        f = min(1.0, CD_MAX[0] / pw)
        ppm *= f
        paper = (int(pw * f), int(ph * f))
        meta["print"] += f", {pname}"
    n = int(rng.choice([1, 2, 3], p=[0.8, 0.16, 0.04]))
    thin = render.THIN_LOOKS.get(st["look"])
    first = building.make_building(rng) if kind == "building" else planmod.make_plan(rng, kind)
    if kind == "building":
        n = 1
        if st["look"] == "prod_fire" and rng.random() < 0.4:     # fire plans often show several levels on one sheet
            n = int(rng.integers(2, 4))
    plans = [first]
    sts = [st]
    if mode == "cd" and kind in ("apartment", "house", "multiunit") and rng.random() < 0.3:
        # a fit-out sheet: the same plan twice, once as the general arrangement and once as the ceiling plan
        n = 2
        other = "prod_rcp" if st["look"] != "prod_rcp" else "prod_ga"
        sts = [st, render.pick_look(rng, other)]
        meta["pair"] = other
    for _ in range(n - 1):
        if kind == "building" or len(sts) > 1:
            plans.append(first)
            continue
        if first.kind == "house" and rng.random() < 0.7 or rng.random() < 0.3:
            plans.append(planmod.same_footprint(rng, first))
        else:
            plans.append(planmod.make_plan(rng, first.kind))
    margin = rng.uniform(1.5, 4.0)
    exts = [_extent(p, margin) for p in plans]
    row = rng.random() < 0.65
    ws = [e[2] - e[0] for e in exts]
    hs = [e[3] - e[1] for e in exts]
    tot_w = sum(ws) if row else max(ws)
    tot_h = max(hs) if row else sum(hs)
    if mode == "plan":
        ppm = min(ppm, MAX_SIDE / max(tot_w, tot_h))
    else:
        ppm = min(ppm, paper[0] * 0.78 / tot_w, paper[1] * 0.9 / tot_h)
    ppm = max(ppm, MIN_SIDE / max(tot_w, tot_h))
    if thin:
        (i0, i1), (e0, e1) = thin
        ti, te = rng.uniform(i0, i1) / ppm, rng.uniform(e0, e1) / ppm
        plans = [planmod.make_plan(rng, p.kind, footprint=p.footprint_src, t_ext=te, t_int=ti) for p in plans]
    meta.update(kind=first.kind, ppm=round(ppm, 2), plans=n, shapes=[list(map(str, p.notes)) for p in plans],
                t_ext_px=round(first.t_ext * ppm, 1), t_int_px=round(first.t_int * ppm, 1))
    hand = clutter.Hand(rng, ppm, cad=mode != "plan")
    canv = []
    shads = []
    rots = []
    for p in plans:
        cv, sh = _draw_plan(p, sts[len(canv) % len(sts)], ppm, margin, rng, hand, mode, cx, ablate)
        if rng.random() < 0.12:
            ang = float(rng.choice([90, 180, 270])) if rng.random() < 0.35 else float(rng.uniform(-50, 50))
            if sh is cv:
                cv = sh = _rotate(cv, ang)
            else:
                cv, sh = _rotate(cv, ang), _rotate(sh, ang)
                sh.lab = cv.lab                          # same values; share the array again
            rots.append(round(ang, 1))
        canv.append(cv)
        shads.append(sh)
    meta["rotations"] = rots
    gap = int(rng.integers(0, 60))
    if row:
        W = sum(c.W for c in canv) + gap * (n - 1)
        H = max(c.H for c in canv)
    else:
        W = max(c.W for c in canv)
        H = sum(c.H for c in canv) + gap * (n - 1)
    pad = int(rng.integers(8, 80))
    if mode == "plan":
        page = render.Canvas(H + 2 * pad, W + 2 * pad)
        x = y = pad
        px0, py0 = pad, pad
    else:                                            # an A-series sheet with the title strip on the right
        m = 40
        strip = int(rng.uniform(0.13, 0.19) * max(W / 0.76, (H + 2 * m) * 1.414))
        strip = int(rng.uniform(0.1, 0.16) * paper[0])
        SW = int(max(W + strip + 3 * m, paper[0]))
        SH = int(max(H + 2 * m, paper[1]))
        page = render.Canvas(SH, SW)
        px0 = int(m + rng.uniform(0, max(SW - strip - 2 * m - W, 0)))
        py0 = int(m + rng.uniform(0, max(SH - 2 * m - H, 0)))
        x, y = px0, py0
        pad = 0
    psh = _shadow(page) if "no-clutter" in ablate else page          # the sheet clutter goes on
    for c, sh in zip(canv, shads):
        ox, oy = (x, py0 + int(rng.integers(0, H - c.H + 1))) if row else (px0 + int(rng.integers(0, W - c.W + 1)), y)
        page.img[oy:oy + c.H, ox:ox + c.W] = c.img
        page.lab[oy:oy + c.H, ox:ox + c.W] = c.lab
        page.kind[oy:oy + c.H, ox:ox + c.W] = c.kind
        if psh is not page:
            psh.img[oy:oy + c.H, ox:ox + c.W] = sh.img
            psh.kind[oy:oy + c.H, ox:ox + c.W] = sh.kind
        if row:
            x += c.W + gap
        else:
            y += c.H + gap
    if mode == "plan":
        if cx > 0 or rng.random() < 0.3:
            clutter.sheet(psh, rng, hand, (px0, py0, px0 + W, py0 + H))
    else:
        clutter.cd_sheet(psh, rng, hand, (px0, py0, px0 + W, py0 + H), first, strip, cx)
    if rng.random() < (0.12 if mode == "plan" else 0.04) * min(1.0, cx):
        clutter.hand_marks(psh, rng, hand)
        if psh is page:
            meta["hand_marks"] = True
    img, lab, kind = page.img, page.lab, page.kind
    if rng.random() < 0.07:                                  # a plan running off the sheet
        Hh, Ww = lab.shape
        fx, fy = rng.uniform(0.55, 0.85), rng.uniform(0.55, 0.85)
        cx, cy = int(rng.integers(0, int(Ww * (1 - fx)) + 1)), int(rng.integers(0, int(Hh * (1 - fy)) + 1))
        sl = (slice(cy, cy + int(Hh * fy)), slice(cx, cx + int(Ww * fx)))
        img, lab, kind = img[sl].copy(), lab[sl].copy(), kind[sl].copy()
        meta["cropped"] = True
    if "no-damage" in ablate:                                # the clean render: no paper, skew, blur, noise or JPEG pass
        ops = ["clean"]
    else:
        img, (lab, kind), ops = degrade.degrade(img, [lab, kind], rng, level, production=True)
    meta["degrade"] = ops
    meta["size"] = [int(img.shape[1]), int(img.shape[0])]
    cnt = np.bincount(lab.ravel(), minlength=9)
    meta["class_px"] = {render.CLASSES[i]: int(cnt[i]) for i in range(9) if cnt[i]}
    meta["wall_share"] = round(float(np.isin(lab, (1, 2, 3, 4, 5)).mean()), 4)
    kc = np.bincount(kind.ravel(), minlength=21)
    meta["lookalikes"] = {clutter.KIND[i]: int(kc[i]) for i in range(1, 21) if kc[i]}
    if ablate:                                               # v4 pages carry no such key
        meta["ablate"] = list(ablate)
    return img, lab, kind, meta
