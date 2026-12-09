"""Drawing a plan's walls in one of many real-world styles, and writing the exact label map at the same time.

Label map classes (uint8), kept apart so any benchmark's convention can be derived later (convention()):
    0  paper / anything that is not a wall
    1  wall body (exterior, interior, party, bearing, shafts and chimneys built into walls)
    2  window opening inside a wall
    3  door opening inside a wall (swing, double, sliding, doorless passage)
    4  column / pilaster
    5  curtain wall / glazed wall run
    6  railing / balustrade
    7  low wall / garden or site wall (ambiguous: counted as wall by some, not by others)
    8  wall to be demolished (drawn dashed: not a wall any more)
Lookalikes get their own map (KIND ids, clutter.py) so the review can show what sits next to the walls.

A page has one LOOK (how the office that drew it draws walls). A look picks a style for each wall class:
    fill        solid poche: black, dark grey, mid grey, or a colour (marketing plans)
    outline     two thin lines, empty inside (clean junctions, or every wall outlined on its own = raw junctions)
    outfill     outline in black around a grey or colour fill
    hatch       outline + material hatch inside (brick 45 deg, blockwork crosshatch, concrete stipple, insulation)
    layered     exterior only: outer leaf, insulation band with a zig-zag, inner leaf, each with its own lines
Openings: windows as 1-3 glass lines, a grey or light box, or a line with sills; doors as leaf + arc (full, ajar,
dashed arc, no arc), double, sliding, doorless passage.
"""
import math

import cv2
import numpy as np
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

from plan import _lines, _polys

CLASSES = {0: "paper", 1: "wall", 2: "window", 3: "door", 4: "column", 5: "curtain wall", 6: "railing", 7: "low/site wall", 8: "demolished"}
F = 16          # cv2 shift=4


class T:
    """metres -> pixels."""

    def __init__(self, s, ox, oy):
        self.s, self.ox, self.oy = s, ox, oy

    def __call__(self, c):
        a = np.asarray(c, float)[..., :2]
        return a * self.s + (self.ox, self.oy)


def _ip(a):
    return np.round(np.asarray(a) * F).astype(np.int32)


class Canvas:
    """The plan's picture (BGR), its label map and its lookalike map, drawn together."""

    def __init__(self, H, W, paper=(255, 255, 255)):
        self.img = np.empty((H, W, 3), np.uint8)
        self.img[:] = paper
        self.lab = np.zeros((H, W), np.uint8)
        self.kind = np.zeros((H, W), np.uint8)
        self.H, self.W = H, W

    # ---- primitives, coordinates in px
    def fill(self, rings, col, k=0, lab=None):
        rings = [_ip(r) for r in rings if len(r) >= 3]
        if not rings:
            return
        cv2.fillPoly(self.img, rings, col, cv2.LINE_AA, shift=4)
        if k:
            cv2.fillPoly(self.kind, rings, int(k), cv2.LINE_8, shift=4)
        if lab is not None:
            cv2.fillPoly(self.lab, rings, int(lab), cv2.LINE_8, shift=4)

    def poly(self, pts, col, lw, k=0, closed=False, dash=None):
        pts = np.asarray(pts, float)
        if len(pts) < 2:
            return
        if dash:
            for seg in dashed(pts, dash, closed):
                self.poly(seg, col, lw, k)
            return
        lw = max(1, int(round(lw)))
        cv2.polylines(self.img, [_ip(pts)], closed, col, lw, cv2.LINE_AA, shift=4)
        if k:
            cv2.polylines(self.kind, [_ip(pts)], closed, int(k), lw + 1, cv2.LINE_8, shift=4)

    def line(self, a, b, col, lw, k=0, dash=None):
        self.poly([a, b], col, lw, k, dash=dash)

    def circle(self, c, r, col, lw, k=0, filled=False):
        if filled:
            cv2.circle(self.img, tuple(_ip(c)), int(r * F), col, -1, cv2.LINE_AA, shift=4)
            if k:
                cv2.circle(self.kind, tuple(_ip(c)), int(r * F), int(k), -1, cv2.LINE_8, shift=4)
        else:
            self.poly(arc_pts(c, r, 0, 360), col, lw, k, closed=True)

    def arc(self, c, r, a0, a1, col, lw, k=0, dash=None):
        self.poly(arc_pts(c, r, a0, a1), col, lw, k, dash=dash)

    # ---- shapely geometry in metres
    def gfill(self, g, col, t, k=0, lab=None):
        for p in _polys(g):
            self.fill([t(p.exterior.coords)] + [t(h.coords) for h in p.interiors], col, k, lab)

    def glab(self, g, t, lab):
        for p in _polys(g):
            rings = [_ip(t(p.exterior.coords))] + [_ip(t(h.coords)) for h in p.interiors]
            cv2.fillPoly(self.lab, rings, int(lab), cv2.LINE_8, shift=4)

    def gstroke(self, g, col, lw, t, k=0, dash=None):
        for p in _polys(g):
            for r in [p.exterior] + list(p.interiors):
                self.poly(t(r.coords), col, lw, k, closed=True, dash=dash)
        for ln in _lines(g):
            self.poly(t(ln.coords), col, lw, k, dash=dash)

    def gpattern(self, g, pat, t, k=0):
        """Fill geometry g (metres) with a pattern image function pat(h, w, x0, y0) -> uint8 gray tile (255 paper)."""
        for p in _polys(g):
            ext = t(p.exterior.coords)
            x0, y0 = np.floor(ext.min(0)).astype(int) - 1
            x1, y1 = np.ceil(ext.max(0)).astype(int) + 2
            x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, self.W), min(y1, self.H)
            if x1 - x0 < 2 or y1 - y0 < 2:
                continue
            m = np.zeros((y1 - y0, x1 - x0), np.uint8)
            rings = [_ip(t(p.exterior.coords) - (x0, y0))] + [_ip(t(h.coords) - (x0, y0)) for h in p.interiors]
            cv2.fillPoly(m, rings, 255, cv2.LINE_8, shift=4)
            tile = pat(y1 - y0, x1 - x0, x0, y0)
            ink = (tile < 250) & (m > 0)
            sub = self.img[y0:y1, x0:x1]
            a = (255 - tile.astype(np.int16))[..., None] / 255.0
            mixed = (sub * (1 - a) + pat.colour * a).astype(np.uint8) if hasattr(pat, "colour") else np.minimum(sub, tile[..., None])
            sub[ink] = mixed[ink]
            if k:
                self.kind[y0:y1, x0:x1][ink] = k


def arc_pts(c, r, a0, a1, step=None):
    n = max(8, int(abs(a1 - a0) / 360 * max(24, r * 1.2)))
    a = np.radians(np.linspace(a0, a1, n))
    return np.stack([c[0] + r * np.cos(a), c[1] + r * np.sin(a)], 1)


def dashed(pts, pattern, closed=False):
    """Split a polyline into dashes. pattern = (on, off, on, off, ...) in px."""
    pts = np.asarray(pts, float)
    if closed:
        pts = np.vstack([pts, pts[:1]])
    seg = np.diff(pts, axis=0)
    L = np.hypot(seg[:, 0], seg[:, 1])
    cum = np.concatenate([[0], np.cumsum(L)])
    total = cum[-1]
    out, s, i, on = [], 0.0, 0, True
    pat = list(pattern)
    while s < total:
        e = min(s + pat[i % len(pat)], total)
        if on and e > s:
            ts = np.concatenate([[s], cum[(cum > s) & (cum < e)], [e]])
            out.append(np.stack([np.interp(ts, cum, pts[:, 0]), np.interp(ts, cum, pts[:, 1])], 1))
        s, i, on = e, i + 1, not on
    return out


# ------------------------------------------------------------------ patterns (gray tiles)
class Pat:
    def __init__(self, kind, sp, lw, g, ang=45.0, rng=None, colour=None):
        self.kind, self.sp, self.lw, self.g, self.ang = kind, max(sp, 2.0), max(1, int(lw)), g, ang
        self.seed = int(rng.integers(1 << 30)) if rng is not None else 0
        if colour is not None:
            self.colour = colour

    def __call__(self, h, w, x0, y0):
        tile = np.full((h, w), 255, np.uint8)
        if self.kind in ("lines", "cross", "brick", "block"):
            angs = [self.ang] + ([self.ang + 90] if self.kind in ("cross", "block") else [])
            for a in angs:
                _lines_on(tile, a, self.sp, self.lw, self.g, x0, y0)
        elif self.kind == "grid":
            _lines_on(tile, 0, self.sp, self.lw, self.g, x0, y0)
            _lines_on(tile, 90, self.sp, self.lw, self.g, x0, y0)
        elif self.kind in ("dots", "concrete"):
            r = np.random.default_rng(self.seed + x0 * 7919 + y0)
            n = int(h * w / (self.sp * self.sp) * 1.3)
            xs, ys = r.uniform(0, w, n), r.uniform(0, h, n)
            for x, y in zip(xs, ys):
                cv2.circle(tile, (int(x), int(y)), 0 if self.lw <= 1 else 1, self.g, -1)
            if self.kind == "concrete":
                for _ in range(max(1, n // 12)):
                    cx, cy, s = r.uniform(0, w), r.uniform(0, h), r.uniform(self.sp * 0.4, self.sp * 0.9)
                    a = r.uniform(0, 2 * np.pi)
                    tri = np.array([[cx + s * np.cos(a + k * 2.094), cy + s * np.sin(a + k * 2.094)] for k in range(3)])
                    cv2.polylines(tile, [tri.astype(np.int32)], True, self.g, 1, cv2.LINE_AA)
        elif self.kind == "solid":
            tile[:] = self.g
        return tile


def _lines_on(tile, ang, sp, lw, g, x0, y0):
    h, w = tile.shape
    a = math.radians(ang)
    d = np.array([math.cos(a), math.sin(a)])
    n = np.array([-d[1], d[0]])
    R = math.hypot(h, w) + sp
    c0 = np.array([w / 2, h / 2])
    off = ((x0 + w / 2) * n[0] + (y0 + h / 2) * n[1]) % sp           # keep the hatch phase global
    for k in np.arange(-R, R, sp):
        p = c0 + n * (k - off)
        cv2.line(tile, tuple(np.int32(p - d * R)), tuple(np.int32(p + d * R)), g, lw, cv2.LINE_AA)


# ------------------------------------------------------------------ looks
LOOKS = {      # share
    "poche_black": 0.16, "poche_grey": 0.11, "colour": 0.08, "outline": 0.12, "outline_hatch": 0.11,
    "cad_layered": 0.10, "mixed": 0.13, "thin_single": 0.06, "sketch": 0.06, "outfill": 0.07,
    "jis_single": 0.04, "ladder": 0.04, "renovation": 0.05,
    "prod_ga": 0.0, "prod_rcp": 0.0, "prod_fire": 0.0,          # production sheet looks, chosen by page.py
}
THIN_LOOKS = {"thin_single": ((2, 4), (3, 7)), "jis_single": ((2, 3), (2, 4))}     # drawn line widths in px: interior, exterior
COLOURS = [(40, 40, 200), (60, 150, 60), (40, 200, 220), (180, 110, 40), (60, 90, 150), (150, 60, 150), (90, 90, 90), (120, 160, 200), (30, 120, 230), (110, 80, 60)]


class WS:
    def __init__(self, mode, fill=(0, 0, 0), line=(0, 0, 0), lw=1, pat=None, raw=False):
        self.mode, self.fill, self.line, self.lw, self.pat, self.raw = mode, fill, line, lw, pat, raw


def pick_look(rng, look=None):
    names = list(LOOKS)
    look = look or names[int(rng.choice(len(names), p=np.array([LOOKS[n] for n in names]) / sum(LOOKS.values())))]
    ink = tuple(int(v) for v in [rng.integers(0, 40)] * 3)
    lw = int(rng.choice([1, 1, 1, 2, 2, 3]))
    if look in ("prod_ga", "outline", "outline_hatch", "outfill") and rng.random() < 0.15:      # a sheet plotted in pale grey ink
        g = int(rng.integers(90, 150))
        ink, lw = (g, g, g), 1
    if look in ("prod_ga", "outline", "outline_hatch", "cad_layered") and rng.random() < 0.06:  # a colour plot: pens left in CAD colours
        ink = [(160, 30, 20), (20, 20, 170), (130, 0, 130), (30, 110, 30), (150, 90, 0)][int(rng.integers(5))]
    if rng.random() < 0.1 and ink[0] == ink[1] == ink[2]:      # a heavy-pen office (black plots only)
        lw = int(rng.choice([3, 4]))
    raw = rng.random() < 0.25
    st = {}
    if look == "poche_black":
        g = int(rng.integers(0, 35))
        st = {c: WS("fill", (g, g, g)) for c in ("ext", "party", "bearing", "int")}
        if rng.random() < 0.3:
            gi = int(rng.integers(60, 150))
            st["int"] = WS("fill", (gi, gi, gi))
    elif look == "poche_grey":
        g = int(rng.integers(60, 190))
        mode = "outfill" if rng.random() < 0.4 else "fill"
        st = {c: WS(mode, (g, g, g), ink, lw) for c in ("ext", "party", "bearing", "int")}
    elif look == "colour":
        c = COLOURS[int(rng.integers(len(COLOURS)))]
        mode = "outfill" if rng.random() < 0.35 else "fill"
        st = {k: WS(mode, c, ink, lw) for k in ("ext", "party", "bearing", "int")}
        if rng.random() < 0.3:
            st["int"] = WS("fill", COLOURS[int(rng.integers(len(COLOURS)))])
    elif look == "outline":
        st = {c: WS("outline", line=ink, lw=lw, raw=raw) for c in ("ext", "party", "bearing", "int")}
    elif look in ("outline_hatch", "mixed", "cad_layered"):
        def hatch():
            k = rng.choice(["lines", "cross", "brick", "block", "dots", "concrete", "solid"], p=[0.3, 0.12, 0.12, 0.1, 0.1, 0.12, 0.14])
            sp = float(rng.uniform(3, 9)) if k in ("lines", "cross", "brick", "block") else float(rng.uniform(3, 7))
            if k == "brick":
                sp = float(rng.uniform(2.5, 4.5))
            gg = int(rng.integers(0, 90)) if k != "solid" else int(rng.integers(90, 210))
            return Pat(k, sp, 1, gg, ang=float(rng.choice([45, 135, 45, 135, 30, 60, 0, 90])), rng=rng)
        st = {c: WS("hatch", line=ink, lw=lw, pat=hatch(), raw=raw) for c in ("ext", "party", "bearing", "int")}
        if rng.random() < 0.5:
            st["int"] = WS("outline", line=ink, lw=max(1, lw - 1), raw=raw)
        if look == "mixed":
            g = int(rng.integers(0, 60))
            for c in ("ext", "party", "bearing", "int"):
                q = rng.random()
                if q < 0.3:
                    st[c] = WS("fill", (g, g, g))
                elif q < 0.5:
                    gg = int(rng.integers(90, 200))
                    st[c] = WS("outfill", (gg, gg, gg), ink, lw)
        if look == "cad_layered":
            st["ext"] = WS("layered", line=ink, lw=lw, pat=hatch())
    elif look == "outfill":
        g = int(rng.integers(150, 225))
        st = {c: WS("outfill", (g, g, g), ink, lw) for c in ("ext", "party", "bearing", "int")}
    elif look == "thin_single":
        g = int(rng.integers(0, 50))
        st = {c: WS("fill", (g, g, g)) for c in ("ext", "party", "bearing", "int")}
    elif look == "jis_single":
        g = int(rng.integers(0, 40))
        st = {c: WS("fill", (g, g, g)) for c in ("ext", "party", "bearing", "int")}
    elif look == "ladder":
        st = {c: WS("ladder", line=ink, lw=lw, raw=raw) for c in ("ext", "party", "bearing", "int")}
        if rng.random() < 0.5:
            st["ext"] = WS("fill", (20, 20, 20))
    elif look == "renovation":
        st = {c: WS("outline", line=ink, lw=lw) for c in ("ext", "party", "bearing", "int")}
    elif look == "prod_ga":                    # GA plan: each wall type has its own drawing
        def hp(kinds):
            k = str(rng.choice(kinds))
            if k == "grey":
                g = int(rng.integers(150, 215))
                return WS("outfill", (g, g, g), ink, lw + 1)
            if k == "black":
                g = int(rng.integers(0, 50))
                return WS("fill", (g, g, g))
            kind = {"conc": "concrete", "diag": "lines", "cross": "cross", "dots": "dots"}[k]
            return WS("hatch", line=ink, lw=lw + 1, pat=Pat(kind, float(rng.uniform(3, 6)), 1, int(rng.integers(60, 150)), ang=float(rng.choice([45, 135])), rng=rng))
        st = {"int": WS("outline", line=ink, lw=lw), "party": hp(["conc", "diag", "grey", "dots", "cross"]), "bearing": hp(["conc", "grey", "black", "diag"])}
        st["ext"] = hp(["black", "grey", "conc", "diag"]) if rng.random() < 0.8 else WS("layered", line=ink, lw=lw, pat=Pat("lines", 4, 1, 80, 45, rng))
        lin = float(rng.uniform(1.5, 2.6)) if rng.random() < 0.4 else 0.0
        for c in ("int", "party", "bearing"):
            st[c].lining = lin
    elif look == "prod_rcp":                   # reflected ceiling plan: every wall solid black or dark grey
        g = int(rng.integers(0, 40)) if rng.random() < 0.6 else int(rng.integers(60, 110))
        st = {c: WS("fill", (g, g, g)) for c in ("ext", "party", "bearing", "int")}
    elif look == "prod_fire":                  # fire plan: walls colour-coded by rating, thin grey partitions
        pal = [(40, 120, 240), (150, 30, 120), (60, 170, 60), (40, 40, 220), (200, 120, 30), (0, 190, 230)]
        ix = rng.permutation(len(pal))
        gl = int(rng.integers(100, 170))
        st = {"int": WS("outline", line=(gl, gl, gl), lw=1), "party": WS("fill", pal[ix[0]]), "bearing": WS("fill", pal[ix[1]])}
        st["ext"] = WS("fill", pal[ix[2]]) if rng.random() < 0.6 else WS("outfill", (205, 205, 205), ink, lw)
    elif look == "sketch":
        st = {c: WS(rng.choice(["outline", "fill"]), (20, 20, 20), ink, int(rng.choice([1, 2, 2, 3])), raw=True) for c in ("ext", "party", "bearing", "int")}
    st["look"] = look
    st["ink"] = ink
    st["win"] = rng.choice(["two", "three", "one", "box", "grey", "sill", "colour", "faces"], p=[0.22, 0.15, 0.1, 0.12, 0.13, 0.13, 0.05, 0.1])
    st["arc"] = rng.choice(["full", "full", "dashed", "ajar", "none", "leaf_only"], p=[0.45, 0.1, 0.12, 0.13, 0.1, 0.1])
    st["leaf"] = rng.choice(["line", "rect"], p=[0.7, 0.3])
    st["col"] = rng.choice(["fill", "x", "outline", "hatch"], p=[0.5, 0.2, 0.15, 0.15])
    st["sketch"] = look == "sketch"
    st["posts"] = look == "jis_single"
    st["reno"] = rng.choice(["de", "us", "archicad"]) if look == "renovation" else None
    st["ceiling"] = None
    st["room_tint"] = None
    st["door_col"] = None
    if look == "prod_rcp":
        g = int(rng.integers(225, 246)) if rng.random() < 0.6 else int(rng.integers(185, 210))
        st["ceiling"] = ((g, g, g), rng.random() < 0.5)
    if look == "prod_fire":
        st["room_tint"] = [(215, 235, 250), (225, 240, 225), (235, 235, 235), None][int(rng.integers(4))]
        st["door_col"] = (220, 90, 30) if rng.random() < 0.6 else None
    st["furn_dash"] = look.startswith("prod") and rng.random() < 0.6
    st["blade"] = str(rng.choice(["black", "black", "conc", "grey"]))
    st["misreg"] = float(rng.uniform(1, 3)) if look in ("outline", "outline_hatch", "ladder") and rng.random() < 0.12 else 0.0
    return st


ONE_LOOK = "poche_black"


def one_look(st):
    """The `one-look` ablation (page.ABLATIONS): the plainest solid look, poche_black at its darkest. Every wall class
    is filled pure black (no outline, hatch, layers, ladder ticks, posts, renovation colours, sketch wobble or
    misregistration); openings, columns and blade walls get one fixed drawing (two-line windows, full-arc line doors,
    black columns). Draws nothing from the random stream. Keys that only clutter reads (ceiling, room tint, dashed
    furniture) are kept from the page's own look, so the lookalikes stay as they were."""
    k = (0, 0, 0)
    one = dict(st)
    one.update({c: WS("fill", k) for c in ("ext", "party", "bearing", "int")})
    one.update(look=ONE_LOOK, ink=k, win="two", arc="full", leaf="line", col="fill", sketch=False, posts=False, reno=None,
               door_col=None, blade="black", misreg=0.0)
    return one


def wobble(pts, rng, amp):
    """A hand-drawn line: resample and push each point sideways by smooth noise."""
    pts = np.asarray(pts, float)
    if len(pts) < 2 or amp <= 0:
        return pts
    seg = np.diff(pts, axis=0)
    L = np.hypot(seg[:, 0], seg[:, 1]).sum()
    n = max(2, int(L / 6))
    cum = np.concatenate([[0], np.cumsum(np.hypot(seg[:, 0], seg[:, 1]))])
    ts = np.linspace(0, cum[-1], n)
    xy = np.stack([np.interp(ts, cum, pts[:, 0]), np.interp(ts, cum, pts[:, 1])], 1)
    noise = np.cumsum(rng.normal(0, amp * 0.35, (n, 2)), 0)
    noise -= np.linspace(noise[0], noise[-1], n)
    return xy + np.clip(noise, -amp * 2, amp * 2)


# ------------------------------------------------------------------ the walls
def _draw_class(cv, geom, ws, t, rng, sketch, singles=None):
    """One wall class's bodies (already minus openings)."""
    if geom.is_empty:
        return
    if ws.mode == "fill":
        cv.gfill(geom, ws.fill, t)
        return
    if ws.mode in ("outline", "hatch", "ladder"):
        cv.gfill(geom, (255, 255, 255), t)                 # walls mask what lies under them (CAD wipeout)
    if ws.mode == "outfill":
        cv.gfill(geom, ws.fill, t)
    elif ws.mode == "hatch" and ws.pat is not None:
        if ws.pat.kind == "solid":
            g = ws.pat.g
            cv.gfill(geom, (g, g, g), t)
        else:
            cv.gpattern(geom, ws.pat, t)
    lw = ws.lw
    targets = singles if (ws.raw and singles) else [geom]
    for g in targets:
        if sketch:
            for p in _polys(g):
                for r in [p.exterior] + list(p.interiors):
                    cv.poly(wobble(t(r.coords), rng, 1.5), ws.line, lw, closed=False)
        else:
            cv.gstroke(g, ws.line, lw, t)
            lin = getattr(ws, "lining", 0.0)
            if lin and ws.mode != "fill":                     # plasterboard lining drawn as a second line inside the face
                cv.gstroke(g.buffer(-lin / t.s, join_style="mitre"), ws.line, 1, t)


def draw_walls(cv, pl, st, t, rng):
    """Walls, shafts, columns, curtain walls, railings, low walls, demolished walls and every opening."""
    holes = unary_union([o.poly for o in pl.openings]) if pl.openings else Polygon()
    by = {"ext": [], "party": [], "bearing": [], "int": []}
    singles = {"ext": [], "party": [], "bearing": [], "int": []}
    for w in pl.walls:
        if w.demolished:
            continue
        b = w.line.buffer(w.t / 2, cap_style="flat", join_style="mitre").intersection(pl.inner)
        c = w.cls if w.cls in by else "int"
        by[c].append(b)
        singles[c].append(b.difference(holes))
    curtain = pl.curtain
    ext = pl.ext_band.difference(curtain).difference(holes)
    ext_wall_extra = [g for k, g in pl.low_walls if k == "wall"]
    if ext_wall_extra:
        ext = unary_union([ext] + ext_wall_extra).difference(holes)
    bodies = {c: unary_union(v).difference(holes) if v else Polygon() for c, v in by.items()}
    if not pl.shafts.is_empty:
        bodies["int"] = unary_union([bodies["int"], pl.shafts])
    # ---- labels
    cv.glab(unary_union([pl.ext_band, pl.int_body, pl.shafts] + ext_wall_extra), t, 1)
    blades = getattr(pl, "blades", None)
    if blades is not None and not blades.is_empty:
        cv.glab(blades, t, 1)
    cv.glab(curtain, t, 5)
    for o in pl.openings:
        cv.glab(o.poly, t, 2 if o.kind == "window" else 3)
    cv.glab(pl.columns, t, 4)
    for r in pl.railings:
        cv.glab(r, t, 6)
    for k, g in pl.low_walls:
        if k == "garden":
            cv.glab(g, t, 7)
    cv.glab(pl.demolished, t, 8)
    cv.kind[np.isin(cv.lab, (1, 2, 3, 4, 5))] = 0          # floors and furniture drawn so far sit under the walls
    # ---- pictures
    sketch = st["sketch"]
    tw = t
    if st.get("misreg"):                     # the print's outlines sit 1-3 px off the true wall (misregistration)
        a = rng.uniform(0, 2 * np.pi)
        tw = T(t.s, t.ox + st["misreg"] * math.cos(a), t.oy + st["misreg"] * math.sin(a))
    same = all(st[c].mode == st["ext"].mode and st[c].fill == st["ext"].fill for c in ("party", "bearing", "int"))
    if same and st["ext"].mode in ("outline", "outfill", "hatch") and not st["ext"].raw:
        allb = unary_union([ext] + list(bodies.values()))
        _draw_class(cv, allb, st["ext"], tw, rng, sketch)
    else:
        for c in ("int", "bearing", "party"):
            _draw_class(cv, bodies[c], st[c], tw, rng, sketch, singles[c])
        if st["ext"].mode == "layered":
            _layered(cv, pl, ext, st["ext"], t, rng)
        else:
            _draw_class(cv, ext, st["ext"], tw, rng, sketch, [ext])
    ink = st["ink"]
    px = t.s
    thin = 1 if px < 60 else int(rng.choice([1, 1, 2]))
    if blades is not None and not blades.is_empty:            # structural blade walls at the facade: heavy
        if st["blade"] == "black":
            cv.gfill(blades, (15, 15, 15), t)
        elif st["blade"] == "grey":
            cv.gfill(blades, (120, 120, 120), t)
            cv.gstroke(blades, (0, 0, 0), 2, t)
        else:
            cv.gfill(blades, (255, 255, 255), t)
            cv.gpattern(blades, Pat("concrete", 4, 1, 90, 45, rng), t)
            cv.gstroke(blades, (0, 0, 0), 2, t)
    _ladder_posts_reno(cv, pl, st, t, rng, holes)
    # demolished: dashed outline
    if not pl.demolished.is_empty:
        d = max(3, px * 0.12)
        cv.gstroke(pl.demolished, ink, thin, t, k=0, dash=(d, d * 0.7))
    # curtain wall: two thin lines + mullions
    for p in _polys(curtain):
        cv.gstroke(p, ink, thin, t)
        r = p.minimum_rotated_rectangle
        c = np.asarray(r.exterior.coords)[:4]
        e = [(c[i], c[(i + 1) % 4]) for i in range(4)]
        e.sort(key=lambda ab: -np.hypot(*(ab[1] - ab[0])))
        (a, b), (a2, b2) = e[0], e[1]
        if np.dot(b - a, b2 - a2) < 0:
            a2, b2 = b2, a2
        m0, m1 = (a + a2) / 2, (b + b2) / 2
        cv.line(t(m0), t(m1), ink, thin)
        L = np.hypot(*(m1 - m0))
        stp = rng.uniform(0.9, 1.6)
        for s in np.arange(stp, L - 0.2, stp):
            q0, q1 = a + (b - a) * s / L, a2 + (b2 - a2) * s / L
            cv.line(t(q0), t(q1), ink, thin)
    # columns
    for p in _polys(pl.columns):
        mode = st["col"]
        if mode == "fill":
            cv.gfill(p, ink, t)
        else:
            cv.gstroke(p, ink, thin, t)
            if mode == "x":
                c = t(np.asarray(p.minimum_rotated_rectangle.exterior.coords)[:4])
                cv.line(c[0], c[2], ink, 1)
                cv.line(c[1], c[3], ink, 1)
            elif mode == "hatch":
                cv.gpattern(p, Pat("lines", 3, 1, ink[0], 45, rng), t)
    # railings: thin double line (or single)
    for r in pl.railings:
        if rng.random() < 0.6:
            cv.gstroke(r, ink, 1, t)
        else:
            cv.gfill(r, (110, 110, 110) if rng.random() < 0.5 else ink, t)
    for k, g in pl.low_walls:
        if k == "garden":
            if rng.random() < 0.5:
                cv.gstroke(g, ink, thin, t)
            else:
                cv.gfill(g, tuple(int(v) for v in st["ext"].fill), t)
    for o in pl.openings:
        _opening(cv, o, st, t, rng, thin)


def _along(line, step):
    L = line.length
    for s in np.arange(step / 2, L, step):
        a = line.interpolate(s)
        b = line.interpolate(min(s + 0.01, L))
        d = np.array([b.x - a.x, b.y - a.y])
        d /= max(np.hypot(*d), 1e-9)
        yield np.array([a.x, a.y]), d


def _ladder_posts_reno(cv, pl, st, t, rng, holes):
    """Blockwork ladder ticks, timber posts on single-line walls, renovation colours (existing / new / demolished)."""
    ink = st["ink"]
    lines = [(w.line, w.t, w.cls) for w in pl.walls if not w.demolished]
    ring = pl.P.buffer(-pl.t_ext / 2, join_style="mitre", mitre_limit=6)
    for p in _polys(ring):
        lines.append((LineString(p.exterior.coords), pl.t_ext, "ext"))
    if any(st[c].mode == "ladder" for c in ("ext", "party", "bearing", "int")):
        step = rng.uniform(0.15, 0.4)
        for ln, tt, c in lines:
            if st[c if c in st else "int"].mode != "ladder":
                continue
            for p, d in _along(ln, step):
                if holes.contains(Point(*p)) or not pl.curtain.is_empty and pl.curtain.contains(Point(*p)):
                    continue
                n = np.array([-d[1], d[0]])
                cv.line(t(p - n * tt / 2), t(p + n * tt / 2), ink, 1)
    if st.get("posts"):
        r = max(2.0, t.s * rng.uniform(0.06, 0.1))
        sq = rng.random() < 0.4
        step = rng.uniform(0.9, 1.9)
        for ln, tt, c in lines:
            pts = [np.array(ln.coords[0]), np.array(ln.coords[-1])] + [p for p, _ in _along(ln, step)]
            for p in pts:
                if holes.buffer(0.1).contains(Point(*p)):
                    continue
                q = t(p)
                if sq:
                    cv.fill([np.array([q + (-r, -r), q + (r, -r), q + (r, r), q + (-r, r)])], (255, 255, 255))
                    cv.poly(np.array([q + (-r, -r), q + (r, -r), q + (r, r), q + (-r, r)]), ink, 1, closed=True)
                    cv.line(q + (-r, -r), q + (r, r), ink, 1)
                else:
                    cv.circle(q, r, (255, 255, 255), 1, filled=True)
                    cv.circle(q, r, ink, 1)
                cv.glab(Point(*p).buffer(r / t.s, quad_segs=6), t, 4)
    if st.get("reno"):
        scheme = st["reno"]
        new_col = {"de": (40, 40, 210), "us": (20, 20, 20), "archicad": (30, 30, 30)}[scheme]
        old_col = {"de": (150, 150, 150), "us": (255, 255, 255), "archicad": (200, 200, 200)}[scheme]
        for w in pl.walls:
            if w.demolished:
                continue
            b = w.line.buffer(w.t / 2, cap_style="flat", join_style="mitre").intersection(pl.inner).difference(holes)
            if rng.random() < 0.4:
                cv.gfill(b, new_col, t)
                if scheme == "us":
                    cv.gpattern(b, Pat("cross", 4, 1, 60, 45, rng), t)
            else:
                cv.gfill(b, old_col, t)
            cv.gstroke(b, ink, 1, t)
        if not pl.demolished.is_empty:
            if scheme == "de":
                cv.gfill(pl.demolished, (60, 220, 240), t)
            elif scheme == "archicad":
                cv.gstroke(pl.demolished, (40, 40, 220), 1, t, dash=(5, 4))


def _layered(cv, pl, ext, ws, t, rng):
    """An exterior wall drawn with its layers: outer leaf, insulation (zig-zag), inner leaf."""
    P, tt = pl.P, pl.t_ext
    f1, f2 = rng.uniform(0.25, 0.4), rng.uniform(0.55, 0.75)
    o1 = P.buffer(-tt * f1, join_style="mitre", mitre_limit=6)
    o2 = P.buffer(-tt * f2, join_style="mitre", mitre_limit=6)
    cv.gfill(ext, (255, 255, 255), t)
    outer = ext.difference(o1)
    mid = ext.intersection(o1).difference(o2)
    inner = ext.intersection(o2)
    if ws.pat is not None and ws.pat.kind != "solid":
        cv.gpattern(outer, ws.pat, t)
    elif ws.pat is not None:
        g = ws.pat.g
        cv.gfill(outer, (g, g, g), t)
    q = rng.random()
    if q < 0.4:
        cv.gpattern(inner, Pat("cross", rng.uniform(4, 8), 1, 40, 45, rng), t)
    elif q < 0.6:
        g = int(rng.integers(120, 200))
        cv.gfill(inner, (g, g, g), t)
    # zig-zag along the middle of the insulation band
    zl = P.buffer(-tt * (f1 + f2) / 2, join_style="mitre", mitre_limit=6)
    amp = tt * (f2 - f1) * 0.4
    for p in _polys(zl):
        ring = LineString(p.exterior.coords)
        n = max(4, int(ring.length / max(amp * 1.2, 0.02)))
        pts = []
        for i in range(n + 1):
            s = ring.length * i / n
            a = ring.interpolate(s)
            b = ring.interpolate(min(s + 0.01, ring.length))
            d = np.array([b.x - a.x, b.y - a.y])
            d /= max(np.hypot(*d), 1e-9)
            nn = np.array([-d[1], d[0]])
            pts.append(np.array([a.x, a.y]) + nn * amp * (1 if i % 2 else -1))
        zz = LineString(pts).intersection(mid.buffer(0.005))
        cv.gstroke(zz, ws.line, 1, t)
    for g in (outer, mid, inner):
        cv.gstroke(g, ws.line, ws.lw if g is not mid else 1, t)


def _opening(cv, o, st, t, rng, thin):
    ink = st["ink"]
    c = np.asarray(o.piece.coords)
    A, B = c[0], c[-1]
    L = float(np.hypot(*(B - A)))
    if L < 1e-6:
        return
    u = (B - A) / L
    n = np.array([-u[1], u[0]])
    h = o.t / 2
    if o.kind == "window":
        style = st["win"]
        off = {"two": [-h / 3, h / 3], "three": [-h, 0, h], "one": [0], "box": [-h, h], "grey": [-h, h], "sill": [-h, h], "colour": [0], "faces": [-h, -h / 4, h / 4, h]}[style]
        if style == "grey":
            cv.gfill(o.poly, (235, 235, 235) if rng.random() < 0.6 else (200, 200, 200), t)
        if style == "box" and rng.random() < 0.5:
            cv.gfill(o.poly.buffer(-o.t * 0.25), (255, 255, 255), t)
        col = (220, 140, 60) if style == "colour" else ink
        for d in off:
            ln = o.piece.offset_curve(d) if abs(d) > 1e-6 else o.piece
            for g in _lines(ln):
                cv.poly(t(g.coords), col, thin, 0)
        if style == "sill":
            ln = o.piece.offset_curve(-h - rng.uniform(0.03, 0.08))
            for g in _lines(ln):
                cv.poly(t(g.coords), ink, 1, 0)
        if style in ("box", "faces", "sill", "three"):
            cv.line(t(A - n * h), t(A + n * h), ink, thin)
            cv.line(t(B - n * h), t(B + n * h), ink, thin)
        return
    if o.kind == "passage":
        if rng.random() < 0.3:
            cv.line(t(A), t(B), ink, 1, dash=(4, 3))
        return
    if o.kind == "sliding":
        for k, d in ((0, -h / 3), (1, h / 3)):
            p0 = A + u * (0 if k == 0 else L * 0.45)
            p1 = p0 + u * L * 0.55
            q = [p0 + n * (d - 0.02), p1 + n * (d - 0.02), p1 + n * (d + 0.02), p0 + n * (d + 0.02)]
            cv.poly(t(np.array(q)), ink, 1, closed=True)
        return
    ink = st.get("door_col") or ink
    leaves = [(A, u, L)] if o.kind == "door" else [(A, u, L / 2), (B, -u, L / 2)]
    if o.kind == "door" and o.flip:
        leaves = [(B, -u, L)]
    side = o.side
    arc_kind = st["arc"]
    for H0, uu, w in leaves:
        nn = n * side
        H = H0 + nn * h
        if arc_kind == "ajar":
            ang = math.radians(rng.uniform(30, 70))
        else:
            ang = math.pi / 2
        leaf_dir = uu * math.cos(ang) + nn * math.sin(ang)
        tip = H + leaf_dir * w
        if arc_kind != "none":
            if st["leaf"] == "rect":
                th = 0.04
                q = [H, tip, tip - uu * th * np.sign(np.dot(uu, uu)), H - uu * th]
                cv.poly(t(np.array(q)), ink, 1, closed=True)
            else:
                cv.line(t(H), t(tip), ink, max(1, thin))
        if arc_kind in ("full", "dashed", "ajar"):
            a0 = math.degrees(math.atan2(uu[1], uu[0]))
            a1 = math.degrees(math.atan2(leaf_dir[1], leaf_dir[0]))
            d = (a1 - a0 + 540) % 360 - 180
            pts = arc_pts(t(H), w * t.s, a0, a0 + d)
            if arc_kind == "dashed":
                cv.poly(pts, ink, 1, dash=(4, 3))
            else:
                cv.poly(pts, ink, 1)
    if o.entry and rng.random() < 0.5:
        cv.line(t(A - n * h), t(B - n * h), ink, 1)


def convention(lab, name="cubicasa"):
    """Binary wall mask (1 wall, 0 not, 255 not scored) under a benchmark's convention.
    cubicasa: wall polygons run through doors and windows; columns and railings are not wall (House never parses
              columns); CubiCasa has no curtain-wall class, so curtain walls are not scored.
    cvc:      CVC-FP keeps doors, windows and room separations out of the wall label; columns are not wall.
    solid:    only what is drawn as wall body.
    Low/site walls (7) and walls to be demolished (8) are never scored."""
    m = np.zeros_like(lab)
    if name == "cubicasa":
        m[np.isin(lab, (1, 2, 3))] = 1
        m[lab == 5] = 255
    elif name in ("cvc", "solid"):
        m[lab == 1] = 1
        m[lab == 5] = 255
    m[np.isin(lab, (7, 8))] = 255
    return m
