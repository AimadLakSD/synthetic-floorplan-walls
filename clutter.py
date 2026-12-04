"""Everything on a plan that is not a wall but can look like one, and the annotation that rides on walls.

Each object is drawn into the picture and into the lookalike map with its KIND id, never into the label map, so a
model trained on these pages is told plainly that these strokes are not walls. The hard cases (research, Dec 2026):
stair treads and stringers, counters and wardrobes (double lines 600 mm deep), handrails (40-100 mm double lines),
overhead beams (a dashed pair the width of a wall), radiators (a thin strip along the wall), dimension and grid lines
(long, thin, crossing walls), sheet borders and schedule grids (long straight lines), scale bars (black/white blocks),
heavy section-cut lines, thick lettering.

    furnish(ctx)          fixtures, furniture, casework, stairs, radiators, inside the rooms
    floors(ctx)           floor fills under the walls: marketing colours, wood, tiles, balcony grey, terrace planks
    annotate(ctx)         dimensions, grid, room names and areas, tags, section cuts, overhead dashed, fire-rating lines
    site(ctx)             property line, fences, hedges, trees, paving edges, parking, around the building
    sheet(cv, rng, hand)  page-level: border, title block, schedules, notes, north arrow, scale bar, logo, watermark
    hand_marks(cv, rng)   pen strokes, handwritten notes, revision clouds, circles, highlighter
"""
import math
from pathlib import Path

import cv2
import numpy as np
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon, box

from plan import _lines, _polys

try:
    from PIL import Image, ImageDraw, ImageFont
except Exception:
    Image = None

KIND = {1: "dimension", 2: "grid line", 3: "stair", 4: "casework", 5: "fixture/furniture", 6: "text", 7: "balcony/terrace floor",
        8: "overhead dashed", 9: "site object", 10: "frame/table/title", 11: "floor fill/pattern", 12: "hand mark",
        13: "symbol/tag/section", 14: "radiator/strip", 15: "scale bar", 16: "fire-rating line", 17: "services line",
        18: "services symbol", 19: "parking", 20: "key plan"}
K = {v: k for k, v in KIND.items()}

# ------------------------------------------------------------------ lettering
FONT_DIR = Path("/System/Library/Fonts/Supplemental")
MAC_FONTS = ["Arial.ttf", "Arial Narrow.ttf", "Arial Bold.ttf", "Courier New.ttf", "Times New Roman.ttf", "Tahoma.ttf", "Trebuchet MS.ttf",
             "Verdana.ttf", "Georgia.ttf", "Arial Rounded Bold.ttf", "Andale Mono.ttf", "Comic Sans MS.ttf", "Bradley Hand Bold.ttf"]


def _fonts():
    out = [str(FONT_DIR / f) for f in MAC_FONTS if (FONT_DIR / f).exists()]
    if out:
        return out
    dirs = [Path("/usr/share/fonts/truetype") / d for d in ("liberation", "liberation2", "dejavu", "freefont", "noto")]
    try:
        import matplotlib
        dirs.append(Path(matplotlib.get_data_path()) / "fonts" / "ttf")
    except Exception:
        pass
    for d in dirs:
        if d.exists():
            out += [str(p) for p in sorted(d.glob("*.ttf")) if "Math" not in p.name and "Emoji" not in p.name][:12]
    return out


FONTS = _fonts()


class Hand:
    """One drawing's lettering and ink."""

    def __init__(self, rng, ppm, cad=False):
        pool = FONTS
        if cad:                                  # production sheets: plain sans lettering, rarely a typewriter face
            plain = [f for f in FONTS if any(n in f for n in ("Arial", "Tahoma", "Verdana", "Trebuchet", "DejaVuSans", "LiberationSans", "FreeSans")) and "Mono" not in f]
            mono = [f for f in FONTS if "Courier" in f or "Mono" in f]
            pool = (mono if mono and rng.random() < 0.08 else plain) or FONTS
        self.font = pool[int(rng.integers(len(pool)))] if pool and Image is not None else None
        self.cap = float(np.clip(ppm * rng.uniform(0.18, 0.32), 7, 34))     # room-name letter height, px
        self.ink = (int(rng.integers(0, 45)),) * 3
        self.lang = rng.choice(list(ROOMS), p=[0.26, 0.26, 0.08, 0.08, 0.06, 0.05, 0.05, 0.16])
        self.lower = rng.random() < 0.3
        self.units = rng.choice(["mm", "m", "ftin", "cm"], p=[0.45, 0.2, 0.25, 0.1])
        self._cache = {}

    def f(self, px):
        px = max(int(px), 6)
        if px not in self._cache:
            self._cache[px] = ImageFont.truetype(self.font, px)
        return self._cache[px]


def text(cv, s, at, cap, hand, col=None, angle=0.0, k=6, bold=False, script=False):
    """Letters with cap height ~cap px centred at `at`. Drawn into the picture and the lookalike map."""
    col = hand.ink if col is None else col
    if hand.font and not script:
        f = hand.f(cap / 0.72)
        l, t, r, b = f.getbbox(s, stroke_width=1 if bold else 0)
        pad = 3
        im = Image.new("L", (max(r - l + 2 * pad, 1), max(b - t + 2 * pad, 1)), 255)
        ImageDraw.Draw(im).text((pad - l, pad - t), s, font=f, fill=0, stroke_width=1 if bold else 0, stroke_fill=0)
        if angle:
            im = im.rotate(angle, expand=True, fillcolor=255, resample=Image.BICUBIC)
        tile = np.asarray(im)
    else:
        font = cv2.FONT_HERSHEY_SCRIPT_SIMPLEX if script else cv2.FONT_HERSHEY_SIMPLEX
        th = max(1, int(round(cap * 0.08))) + (1 if bold else 0)
        (tw, tht), base = cv2.getTextSize(s, font, 1.0, th)
        sc = cap / max(tht, 1)
        (tw, tht), base = cv2.getTextSize(s, font, sc, th)
        tile = np.full((tht + base + 6, tw + 6), 255, np.uint8)
        cv2.putText(tile, s, (3, 3 + tht), font, sc, 0, th, cv2.LINE_AA)
        if angle:
            c = (tile.shape[1] / 2, tile.shape[0] / 2)
            M = cv2.getRotationMatrix2D(c, angle, 1.0)
            co, si = abs(M[0, 0]), abs(M[0, 1])
            nw, nh = int(tile.shape[0] * si + tile.shape[1] * co) + 2, int(tile.shape[0] * co + tile.shape[1] * si) + 2
            M[0, 2] += nw / 2 - c[0]
            M[1, 2] += nh / 2 - c[1]
            tile = cv2.warpAffine(tile, M, (nw, nh), flags=cv2.INTER_LINEAR, borderValue=255)
    x0, y0 = int(round(at[0] - tile.shape[1] / 2)), int(round(at[1] - tile.shape[0] / 2))
    a0, b0, a1, b1 = max(x0, 0), max(y0, 0), min(x0 + tile.shape[1], cv.W), min(y0 + tile.shape[0], cv.H)
    if a1 <= a0 or b1 <= b0:
        return None
    tl = tile[b0 - y0:b1 - y0, a0 - x0:a1 - x0]
    a = (255 - tl.astype(np.float32))[..., None] / 255.0
    sub = cv.img[b0:b1, a0:a1]
    sub[:] = (sub * (1 - a) + np.array(col, np.float32) * a).astype(np.uint8)
    if k:
        cv.kind[b0:b1, a0:a1][tl < 160] = k
    return (x0, y0, x0 + tile.shape[1], y0 + tile.shape[0])


ROOMS = {
    "en": ["BEDROOM", "LIVING", "KITCHEN", "BATH", "WC", "HALL", "STORAGE", "CLOSET", "DINING", "OFFICE", "LAUNDRY", "ENTRY", "STUDY", "UTILITY", "MEETING", "CORRIDOR", "LOBBY", "MECH."],
    "fi": ["MH", "OH", "K", "KH", "ET", "VH", "WC", "S", "PH", "TK", "KPH", "AK", "VAR", "TEKN", "LH", "RT", "KHH", "SAUNA"],
    "fr": ["CHAMBRE", "SEJOUR", "CUISINE", "SDB", "WC", "ENTREE", "DGT", "RANGT", "BUREAU", "CELLIER"],
    "de": ["WOHNEN", "SCHLAFEN", "KUCHE", "BAD", "WC", "FLUR", "ABST.", "ARBEIT", "DIELE", "ESSEN"],
    "es": ["DORMITORIO", "SALON", "COCINA", "BANO", "ASEO", "HALL", "TRASTERO", "ESTUDIO"],
    "ru": ["КУХНЯ", "СПАЛЬНЯ", "ГОСТИНАЯ", "С/У", "ВАННАЯ", "КОРИДОР", "КЛАДОВАЯ", "ПРИХОЖАЯ"],
    "num": ["101", "102", "103", "104", "105", "106", "107", "108", "201", "202", "B1", "B2", "1.01", "1.02", "1.03", "A12"],
    "au": ["bed 1", "bed 2", "bed 3", "living", "dining", "kitchen", "bath", "ens", "wir", "l'dry", "balcony", "study", "store", "pwdr", "wc", "linen", "lobby", "plant", "comms", "riser", "bin store"],
}
FINISH = ["carpet", "tile", "timber", "pavers", "CPT", "vinyl", "conc."]


def _len_txt(m, hand, rng):
    if hand.units == "mm":
        return f"{int(round(m * 1000 / 5) * 5)}"
    if hand.units == "cm":
        return f"{int(round(m * 100))}"
    if hand.units == "m":
        return f"{m:.2f}".replace(".", "," if rng.random() < 0.3 else ".")
    ft = m / 0.3048
    f, i = int(ft), int(round((ft - int(ft)) * 12))
    if i == 12:
        f, i = f + 1, 0
    return f"{f}'-{i}\""


# ------------------------------------------------------------------ context
class Ctx:
    def __init__(self, cv, pl, st, t, rng, hand):
        self.cv, self.pl, self.st, self.t, self.rng, self.hand = cv, pl, st, t, rng, hand
        self.ink = st["ink"]
        self.thin = 1
        self.med = 1 if t.s < 70 else 2
        self.placed = []
        self.cx = 1.0                                        # the sheet's complexity (page.LEVELS)
        self.furn = False                                    # True while loose furniture is being drawn
        self.fdash = (5, 4) if st.get("furn_dash") else None
        g = int(rng.integers(110, 180)) if st.get("furn_dash") else None
        self.fcol = (g, g, g) if g else self.ink

    def P(self, a):
        return self.t(a)


def _frame(room):
    """Room's own frame: origin, unit axes u (long side), v, sizes."""
    r = room.minimum_rotated_rectangle
    c = np.asarray(r.exterior.coords)[:4]
    e0, e1 = c[1] - c[0], c[3] - c[0]
    if np.hypot(*e0) < np.hypot(*e1):
        e0, e1 = e1, e0
    a, b = np.hypot(*e0), np.hypot(*e1)
    return c[0], e0 / a, e1 / b, a, b


def _place(ctx, floor, w, d, anchor="wall", tries=12):
    """Find a w x d rectangle inside the room's floor, preferably against one side. -> (origin, u, v) or None."""
    rng = ctx.rng
    o, u, v, A, B = _frame(floor)
    for _ in range(tries):
        if rng.random() < 0.5:
            uu, vv, AA, BB, oo = u, v, A, B, o
        else:
            uu, vv, AA, BB, oo = v, u, B, A, o
        if rng.random() < 0.5:                                  # the other side of the room
            oo = oo + vv * BB
            vv = -vv
            oo = oo + uu * AA
            uu = -uu
        if w > AA - 0.05 or d > BB - 0.05:
            continue
        s = rng.uniform(0, AA - w)
        off = 0.0 if anchor == "wall" else rng.uniform(0.2, max(BB - d - 0.2, 0.21))
        org = oo + uu * s + vv * off
        rect = Polygon([org, org + uu * w, org + uu * w + vv * d, org + vv * d])
        if floor.buffer(0.01).contains(rect) and not any(rect.intersects(p) for p in ctx.placed):
            ctx.placed.append(rect.buffer(0.05))
            return org, uu, vv
    return None


def _rect(ctx, org, u, v, x0, y0, x1, y1, k, lw=None, fill=None, dash=None):
    pts = np.array([org + u * x0 + v * y0, org + u * x1 + v * y0, org + u * x1 + v * y1, org + u * x0 + v * y1])
    if fill is not None:
        ctx.cv.fill([ctx.t(pts)], fill, k)
    ctx.cv.poly(ctx.t(pts), ctx.fcol if ctx.furn else ctx.ink, lw or ctx.thin, k, closed=True, dash=dash or (ctx.fdash if ctx.furn else None))


def _ln(ctx, org, u, v, a, b, k, lw=None, dash=None):
    ctx.cv.line(ctx.t(org + u * a[0] + v * a[1]), ctx.t(org + u * b[0] + v * b[1]), ctx.fcol if ctx.furn else ctx.ink, lw or ctx.thin, k, dash=dash or (ctx.fdash if ctx.furn else None))


def _circ(ctx, org, u, v, c, r, k, filled=False):
    ctx.cv.circle(ctx.t(org + u * c[0] + v * c[1]), r * ctx.t.s, ctx.fcol if ctx.furn else ctx.ink, ctx.thin, k, filled=filled)


def _ell(ctx, org, u, v, c, rx, ry, k):
    a = np.linspace(0, 2 * np.pi, 40)
    pts = np.stack([c[0] + rx * np.cos(a), c[1] + ry * np.sin(a)], 1)
    ctx.cv.poly(ctx.t(org + np.outer(pts[:, 0], u) + np.outer(pts[:, 1], v)), ctx.fcol if ctx.furn else ctx.ink, ctx.thin, k, closed=True)


# ------------------------------------------------------------------ objects in rooms
def counter(ctx, floor):
    L = ctx.rng.uniform(1.6, 4.2)
    p = _place(ctx, floor, L, 0.6)
    if p is None:
        return
    o, u, v = p
    k = K["casework"]
    _rect(ctx, o, u, v, 0, 0, L, 0.6, k)
    s = ctx.rng.uniform(0.1, L - 1.0)
    _rect(ctx, o, u, v, s, 0.08, s + 0.38, 0.5, k)                                  # sink
    if ctx.rng.random() < 0.5:
        _rect(ctx, o, u, v, s + 0.42, 0.08, s + 0.8, 0.5, k)
    h = (s + 1.0) if s + 1.6 < L else max(0.05, s - 0.7)
    for dx, dy in ((0.15, 0.15), (0.45, 0.15), (0.15, 0.42), (0.45, 0.42)):     # hob
        _circ(ctx, o, u, v, (h + dx, dy), 0.08 + ctx.rng.uniform(0, 0.04), k)
    if ctx.rng.random() < 0.5:                                                    # upper cabinets, dashed
        _ln(ctx, o, u, v, (0, 0.35), (L, 0.35), k, dash=(5, 4))
    if ctx.rng.random() < 0.4:                                                    # fridge box with an X
        q = _place(ctx, floor, 0.6, 0.65)
        if q:
            o2, u2, v2 = q
            _rect(ctx, o2, u2, v2, 0, 0, 0.6, 0.65, k)
            _ln(ctx, o2, u2, v2, (0, 0), (0.6, 0.65), k)
            _ln(ctx, o2, u2, v2, (0.6, 0), (0, 0.65), k)


def wardrobe(ctx, floor):
    L = ctx.rng.uniform(0.9, 2.6)
    d = ctx.rng.uniform(0.55, 0.65)
    p = _place(ctx, floor, L, d)
    if p is None:
        return
    o, u, v = p
    k = K["casework"]
    _rect(ctx, o, u, v, 0, 0, L, d, k)
    q = ctx.rng.random()
    if q < 0.35:
        _ln(ctx, o, u, v, (0, 0), (L, d), k)
    elif q < 0.7:
        _ln(ctx, o, u, v, (0.05, d / 2), (L - 0.05, d / 2), k, dash=(4, 3))
        for x in np.arange(0.2, L - 0.1, 0.25):
            _ln(ctx, o, u, v, (x - 0.08, d / 2 - 0.15), (x + 0.08, d / 2 + 0.15), k)
    else:
        n = max(1, int(L / 0.6))
        for i in range(1, n):
            _ln(ctx, o, u, v, (L * i / n, 0), (L * i / n, d), k)


def bath_fixtures(ctx, floor):
    k = K["fixture/furniture"]
    rng = ctx.rng
    if rng.random() < 0.6:
        p = _place(ctx, floor, 1.7, 0.75)
        if p:
            o, u, v = p
            _rect(ctx, o, u, v, 0, 0, 1.7, 0.75, k)
            _ell(ctx, o, u, v, (0.85, 0.375), 0.72, 0.28, k)
            _circ(ctx, o, u, v, (0.25, 0.375), 0.03, k)
    else:
        s = rng.uniform(0.8, 1.0)
        p = _place(ctx, floor, s, s)
        if p:
            o, u, v = p
            _rect(ctx, o, u, v, 0, 0, s, s, k)
            _ln(ctx, o, u, v, (0, 0), (s, s), k)
            _ln(ctx, o, u, v, (s, 0), (0, s), k)
    p = _place(ctx, floor, 0.4, 0.65)
    if p:                                                                         # WC
        o, u, v = p
        _rect(ctx, o, u, v, 0, 0, 0.4, 0.18, k)
        _ell(ctx, o, u, v, (0.2, 0.42), 0.17, 0.22, k)
    p = _place(ctx, floor, 0.55, 0.45)
    if p:                                                                         # basin
        o, u, v = p
        _rect(ctx, o, u, v, 0, 0, 0.55, 0.45, k)
        _ell(ctx, o, u, v, (0.275, 0.24), 0.2, 0.15, k)
    if rng.random() < 0.3:
        p = _place(ctx, floor, 0.6, 0.6)
        if p:                                                                     # washing machine
            o, u, v = p
            _rect(ctx, o, u, v, 0, 0, 0.6, 0.6, k)
            _circ(ctx, o, u, v, (0.3, 0.3), 0.2, k)


def sauna_benches(ctx, floor):
    p = _place(ctx, floor, min(2.0, _frame(floor)[3] - 0.1), 1.2)
    if p is None:
        return
    o, u, v = p
    L = min(2.0, _frame(floor)[3] - 0.1)
    for y in (0.0, 0.6, 1.2):
        _ln(ctx, o, u, v, (0, y), (L, y), K["fixture/furniture"])
    for y in np.arange(0.1, 1.2, 0.1):
        _ln(ctx, o, u, v, (0, y), (L, y), K["fixture/furniture"])


def bedroom(ctx, floor):
    rng = ctx.rng
    k = K["fixture/furniture"]
    w = rng.choice([0.9, 1.2, 1.4, 1.6, 1.8])
    p = _place(ctx, floor, w, 2.0)
    if p:
        o, u, v = p
        _rect(ctx, o, u, v, 0, 0, w, 2.0, k)
        n = 1 if w < 1.3 else 2
        for i in range(n):
            x0 = 0.08 + i * (w - 0.16) / n
            _rect(ctx, o, u, v, x0, 0.08, x0 + (w - 0.16) / n - 0.05, 0.45, k)
        if rng.random() < 0.6:
            _ln(ctx, o, u, v, (0, 0.65), (w, 0.65), k)
            _ln(ctx, o, u, v, (0, 0.65), (w * 0.3, 0.55), k)
    if rng.random() < 0.6:
        wardrobe(ctx, floor)


def living(ctx, floor):
    rng = ctx.rng
    k = K["fixture/furniture"]
    p = _place(ctx, floor, rng.uniform(1.8, 2.6), 0.9)
    if p:                                                                         # sofa
        o, u, v = p
        L = np.hypot(*(ctx.t(o + u) - ctx.t(o))) / ctx.t.s
        L = 2.2
        _rect(ctx, o, u, v, 0, 0, L, 0.9, k)
        _rect(ctx, o, u, v, 0.2, 0.2, L - 0.2, 0.9, k)
        if rng.random() < 0.5:
            _rect(ctx, o, u, v, 0.5, 1.3, L - 0.5, 1.9, k)                       # coffee table
    if rng.random() < 0.7:
        r = rng.uniform(0.45, 0.7)
        p = _place(ctx, floor, 2 * r + 1.0, 2 * r + 1.0, anchor="free")
        if p:
            o, u, v = p
            c = (r + 0.5, r + 0.5)
            if rng.random() < 0.5:
                _circ(ctx, o, u, v, c, r, k)
            else:
                _rect(ctx, o, u, v, 0.5, 0.5, 0.5 + 2 * r, 0.5 + 2 * r, k)
            for a in np.linspace(0, 2 * np.pi, int(rng.integers(3, 7)), endpoint=False):
                cc = (c[0] + (r + 0.25) * math.cos(a), c[1] + (r + 0.25) * math.sin(a))
                _rect(ctx, o, u, v, cc[0] - 0.2, cc[1] - 0.2, cc[0] + 0.2, cc[1] + 0.2, k)


def office_desks(ctx, floor):
    rng = ctx.rng
    k = K["fixture/furniture"]
    for _ in range(int(rng.integers(2, 8))):
        p = _place(ctx, floor, 1.6, 0.8, anchor="free" if rng.random() < 0.5 else "wall")
        if p:
            o, u, v = p
            _rect(ctx, o, u, v, 0, 0, 1.6, 0.8, k)
            _circ(ctx, o, u, v, (0.8, 1.05), 0.23, k)


def stair(ctx, floor):
    """A straight, L or U flight: treads 250-300 mm, stringers, arrow, break line. The worst lookalike."""
    rng = ctx.rng
    k = K["stair"]
    w = rng.uniform(0.9, 1.3)
    kind = rng.choice(["straight", "U", "spiral"], p=[0.6, 0.28, 0.12])
    going = rng.uniform(0.25, 0.3)
    if kind == "spiral":
        r = rng.uniform(0.8, 1.2)
        p = _place(ctx, floor, 2 * r, 2 * r, anchor="free")
        if p is None:
            return
        o, u, v = p
        c = (r, r)
        _circ(ctx, o, u, v, c, r, k)
        _circ(ctx, o, u, v, c, 0.1, k)
        for a in np.linspace(0, 2 * np.pi, int(rng.integers(12, 18)), endpoint=False):
            _ln(ctx, o, u, v, (c[0] + 0.1 * math.cos(a), c[1] + 0.1 * math.sin(a)), (c[0] + r * math.cos(a), c[1] + r * math.sin(a)), k)
        return
    n = int(rng.integers(8, 16))
    L = n * going
    W = w if kind == "straight" else 2 * w + rng.uniform(0.05, 0.2)
    Lt = L + (0 if kind == "straight" else w)
    p = _place(ctx, floor, Lt, W, anchor="wall")
    if p is None:
        return
    o, u, v = p
    flights = [(0.0, w)] if kind == "straight" else [(0.0, w), (W - w, W)]
    lw = ctx.med if rng.random() < 0.5 else ctx.thin
    for (y0, y1) in flights:
        _ln(ctx, o, u, v, (0, y0), (L, y0), k, lw=lw)                              # stringers: the double lines
        _ln(ctx, o, u, v, (0, y1), (L, y1), k, lw=lw)
        for i in range(n + 1):
            _ln(ctx, o, u, v, (i * going, y0), (i * going, y1), k)
        if rng.random() < 0.6:                                                    # handrail
            _ln(ctx, o, u, v, (0, y0 + 0.05), (L, y0 + 0.05), k)
    if kind == "U":
        _rect(ctx, o, u, v, L, 0, L + w, W, k)
        if rng.random() < 0.7:
            _rect(ctx, o, u, v, 0, w, L, W - w, k)                                # the well / middle wall
    y = w / 2
    _ln(ctx, o, u, v, (going / 2, y), (L * 0.8, y), k)                            # walking line and arrow
    tip = o + u * L * 0.8 + v * y
    for s in (-1, 1):
        ctx.cv.line(ctx.t(tip), ctx.t(tip - u * 0.15 + v * 0.08 * s), ctx.ink, 1, k)
    if rng.random() < 0.7:                                                        # break line
        b0, b1 = L * 0.55, L * 0.7
        _ln(ctx, o, u, v, (b0, 0), (b1, w), k)
    if rng.random() < 0.5:
        text(ctx.cv, rng.choice(["UP", "DN", "YLÖS", "ALAS", "UP 16R", "MONTEE"]), ctx.t(o + u * L * 0.35 + v * (y + 0.18)), ctx.hand.cap * 0.6, ctx.hand, k=k)


def radiators(ctx, pl):
    """Thin strips along the inside of exterior walls, under windows: a lookalike of a thin wall."""
    rng = ctx.rng
    for o in pl.openings:
        if o.kind != "window" or o.host != "ext" or rng.random() > 0.6:
            continue
        c = np.asarray(o.piece.coords)
        A, B = c[0], c[-1]
        L = np.hypot(*(B - A))
        if L < 0.6 or len(c) > 2:
            continue
        u = (B - A) / L
        n = np.array([-u[1], u[0]])
        if not pl.inner.contains(Point(*((A + B) / 2 + n * (o.t / 2 + 0.2)))):
            n = -n
        d0 = o.t / 2 + 0.05
        d1 = d0 + rng.uniform(0.08, 0.16)
        pts = np.array([A + u * 0.1 + n * d0, B - u * 0.1 + n * d0, B - u * 0.1 + n * d1, A + u * 0.1 + n * d1])
        ctx.cv.poly(ctx.t(pts), ctx.ink, 1, K["radiator/strip"], closed=True)


def lift_symbol(ctx, floor):
    """A lift car: the shaft drawn with a cross."""
    q = ctx.t(np.asarray(floor.minimum_rotated_rectangle.exterior.coords)[:4])
    ctx.cv.line(q[0], q[2], ctx.ink, 1, K["fixture/furniture"])
    ctx.cv.line(q[1], q[3], ctx.ink, 1, K["fixture/furniture"])
    car = floor.buffer(-0.18, join_style="mitre")
    if not car.is_empty:
        ctx.cv.gstroke(car, ctx.ink, 1, ctx.t, K["fixture/furniture"])


def riser_symbol(ctx, floor):
    """A riser cupboard / store: one diagonal or a cross and its code."""
    q = ctx.t(np.asarray(floor.minimum_rotated_rectangle.exterior.coords)[:4])
    ctx.cv.line(q[0], q[2], ctx.ink, 1, K["fixture/furniture"])
    if ctx.rng.random() < 0.5:
        ctx.cv.line(q[1], q[3], ctx.ink, 1, K["fixture/furniture"])


def furnish_kinds(ctx):
    pl, rng = ctx.pl, ctx.rng
    for room, kd in zip(pl.rooms, pl.room_kinds):
        floor = room.buffer(-0.04, join_style="mitre")
        floor = max(_polys(floor), key=lambda p: p.area) if _polys(floor) else None
        if floor is None or floor.area < 0.8:
            continue
        if kd in ("bath", "ens"):
            bath_fixtures(ctx, floor)
        elif kd == "ldry":
            wardrobe(ctx, floor) if rng.random() < 0.3 else bath_fixtures(ctx, floor)
        elif kd == "bed":
            wardrobe(ctx, floor)
            ctx.furn = True
            bedroom(ctx, floor)
            ctx.furn = False
        elif kd == "living":
            counter(ctx, floor)
            if rng.random() < 0.5:
                counter(ctx, floor)                      # island or second run
            ctx.furn = True
            if rng.random() < 0.8:
                living(ctx, floor)
            ctx.furn = False
        elif kd in ("riser", "store"):
            riser_symbol(ctx, floor)
        elif kd == "hall" and rng.random() < 0.4:
            wardrobe(ctx, floor)
        elif kd == "wir":
            wardrobe(ctx, floor)
            wardrobe(ctx, floor)
        elif kd == "stair":
            stair(ctx, floor)
        elif kd == "lift":
            lift_symbol(ctx, floor)
    if rng.random() < 0.5:
        radiators(ctx, pl)


AU_NAMES = {"bed": ["bed 1", "bed 2", "bed 3", "BED", "BED 1", "bedroom"], "living": ["living", "living / dining", "LIVING", "kitchen / living", "DINING/LIVING"],
            "bath": ["bath", "BATH", "bathroom"], "ens": ["ens", "ENS", "ensuite"], "ldry": ["l'dry", "LDRY", "laundry", "S"], "wir": ["wir", "WIR", "robe"],
            "hall": ["entry", "hall", "ENTRY"], "corridor": ["corridor", "CORRIDOR", "common corridor"], "lift": ["LIFT", "LIFT A", "LIFT B"],
            "stair": ["STAIR", "FIRE STAIR", "stair 1"], "store": ["store", "STORE", "comms"], "riser": ["riser", "RISER", "S1"], "room": ["store", "plant"]}


def building_text(ctx):
    """Room names (with finish), unit boxes (number and area), door tags on (nearly) every door."""
    pl, rng, cv, t, hand = ctx.pl, ctx.rng, ctx.cv, ctx.t, ctx.hand
    k = K["text"]
    cap = hand.cap
    for room, kd in zip(pl.rooms, pl.room_kinds):
        if rng.random() < 0.08 or (ctx.cx < 0.5 and kd in ("hall", "wir", "ldry", "riser") and rng.random() < 0.7):
            continue
        p = t(np.array(room.representative_point().coords[0]))
        nm = str(rng.choice(AU_NAMES.get(kd, ["room"])))
        bb = text(cv, nm, p, cap * rng.uniform(0.8, 1.0), hand, k=k)
        if bb and kd not in ("lift", "stair", "corridor", "riser") and rng.random() < 0.7:
            text(cv, FINISH[int(rng.integers(len(FINISH)))], p + (0, cap * 1.25), cap * 0.55, hand, k=k)
    lvl = int(rng.integers(1, 20))
    boxes = getattr(pl, "unit_boxes", [])
    for i, ub in enumerate(boxes):
        if rng.random() < 0.15:
            continue
        c = t(np.array(ub.centroid.coords[0])) + (0, -cap * 2.5)
        s1 = f"{lvl:02d}{i + 1:02d}" if rng.random() < 0.5 else f"U{lvl}{i + 1:02d}"
        s2 = f"A: {ub.area * rng.uniform(0.85, 0.95):.2f} m²"
        bb = text(cv, s1, c, cap * 1.0, hand, k=K["symbol/tag/section"], bold=True)
        bb2 = text(cv, s2, c + (0, cap * 1.5), cap * 0.75, hand, k=K["symbol/tag/section"])
        if bb and bb2 and rng.random() < 0.8:
            x0, y0 = min(bb[0], bb2[0]) - 4, bb[1] - 3
            x1, y1 = max(bb[2], bb2[2]) + 4, bb2[3] + 3
            col = (40, 40, 210) if rng.random() < 0.4 else ctx.ink
            cv.poly(np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float), col, 1, K["symbol/tag/section"], closed=True)
    prod_tags(ctx)
    r = max(5, cap * 0.6)
    two_line = rng.random() < 0.6
    for i, o in enumerate([]):
        if rng.random() < (0.15 if o.kind != "window" else 0.55):
            continue
        c = o.piece.interpolate(0.5, normalized=True)
        q = np.asarray(o.piece.coords)
        d = q[-1] - q[0]
        d = d / max(np.hypot(*d), 1e-9)
        n = np.array([-d[1], d[0]]) * (1 if rng.random() < 0.5 else -1)
        p = t((c.x, c.y)) + n * (o.t * t.s / 2 + r * 1.8)
        if o.kind == "window":
            cv.poly(np.array([p + (-r * 1.2, -r * 0.7), p + (r * 1.2, -r * 0.7), p + (r * 1.2, r * 0.7), p + (-r * 1.2, r * 0.7)]), ctx.ink, 1, k, closed=True)
            text(cv, f"W{(i % 60) + 1:02d}", p, r * 0.6, hand, k=k)
        else:
            cv.circle(p, r, ctx.ink, 1, k)
            if two_line:
                cv.line(p + (-r, 0), p + (r, 0), ctx.ink, 1, k)
                text(cv, "D", p + (0, -r * 0.45), r * 0.5, hand, k=k)
                text(cv, f"{(i % 12) + 1:02d}", p + (0, r * 0.45), r * 0.5, hand, k=k)
            else:
                text(cv, f"D{(i % 40) + 1:02d}", p, r * 0.55, hand, k=k)
    # small service symbols in wet areas: floor wastes (FW) and downpipes (DP)
    for room, kd in zip(pl.rooms, pl.room_kinds):
        if kd in ("bath", "ens", "ldry") and rng.random() < 0.7:
            c = t(np.array(room.representative_point().coords[0])) + (cap * 1.5, cap * 1.5)
            cv.circle(c, max(2.5, r * 0.4), ctx.ink, 1, K["symbol/tag/section"])
            text(cv, "FW", c + (r * 1.2, 0), cap * 0.5, hand, k=K["symbol/tag/section"])


def furnish(ctx):
    pl, rng = ctx.pl, ctx.rng
    if getattr(pl, "room_kinds", None):
        furnish_kinds(ctx)
        return
    dense = rng.random()
    if dense < 0.12:
        return
    for room in pl.rooms:
        floor = room.buffer(-(pl.t_int / 2 + 0.03), join_style="mitre")
        floor = max(_polys(floor), key=lambda p: p.area) if _polys(floor) else None
        if floor is None or floor.area < 1.0:
            continue
        a = floor.area
        q = rng.random()
        if a < 3.0:
            if q < 0.5:
                bath_fixtures(ctx, floor)
            elif q < 0.75:
                wardrobe(ctx, floor)
        elif a < 7.5:
            if q < 0.35:
                bath_fixtures(ctx, floor)
            elif q < 0.55:
                counter(ctx, floor)
            elif q < 0.65:
                sauna_benches(ctx, floor)
            elif q < 0.8:
                stair(ctx, floor)
        else:
            if pl.kind == "office" and q < 0.55:
                office_desks(ctx, floor)
            elif q < 0.35:
                bedroom(ctx, floor)
            elif q < 0.6:
                living(ctx, floor)
            elif q < 0.8:
                counter(ctx, floor)
            elif q < 0.92:
                stair(ctx, floor)
    if rng.random() < 0.45:
        radiators(ctx, pl)


# ------------------------------------------------------------------ floors (under the walls)
PASTEL = [(200, 225, 245), (215, 240, 215), (240, 225, 200), (230, 215, 240), (205, 235, 240), (225, 225, 225), (180, 210, 235), (190, 220, 200)]


def floors(ctx):
    pl, rng, cv, t = ctx.pl, ctx.rng, ctx.cv, ctx.t
    look = ctx.st["look"]
    if not getattr(pl, "room_kinds", None) and ctx.st.get("ceiling") is not None:
        cv.gfill(pl.inner, ctx.st["ceiling"][0], t, K["floor fill/pattern"])
        return
    if not getattr(pl, "room_kinds", None) and ctx.cx <= 0:
        return
    if getattr(pl, "room_kinds", None):
        from render import Pat
        tiles = rng.random() < 0.75
        sp = rng.uniform(0.3, 0.6) * t.s
        g = int(rng.integers(150, 200))
        ceil, tint = ctx.st.get("ceiling"), ctx.st.get("room_tint")
        tiles = tiles and rng.random() < min(1.0, ctx.cx * 1.5)
        boards = ceil is None and rng.random() < 0.6 * min(1.0, ctx.cx * 1.3)
        bsp = max(4.0, rng.uniform(0.12, 0.22) * t.s)
        bg = int(rng.integers(165, 215))
        if ceil is not None:
            cv.gfill(pl.inner, ceil[0], t, K["floor fill/pattern"])
        elif tint is not None:
            cv.gfill(pl.inner, tint, t, K["floor fill/pattern"])
        for room, kd in zip(pl.rooms, pl.room_kinds):
            if ceil is not None:
                if kd in ("bath", "ens", "ldry", "corridor") and ceil[1]:
                    cv.gpattern(room, Pat("lines", rng.uniform(4, 7), 1, max(ceil[0][0] - 45, 60), 45, rng), t, K["floor fill/pattern"])
                continue
            if tiles and kd in ("bath", "ens", "ldry"):
                cv.gpattern(room, Pat("grid", sp, 1, g, 0, rng) if tint is None else Pat("lines", 5, 1, 150, 45, rng), t, K["floor fill/pattern"])
            elif boards and kd in ("living", "bed", "hall", "wir", "room"):
                _, u, _, _, _ = _frame(room)                     # floorboards run along the room
                ang = math.degrees(math.atan2(u[1], u[0])) + (90 if rng.random() < 0.2 else 0)
                cv.gpattern(room, Pat("lines", bsp, 1, bg, ang, rng), t, K["floor fill/pattern"])
            elif kd == "corridor" and rng.random() < 0.5:
                cv.gpattern(room, Pat("dots", 4, 1, 190, 0, rng) if rng.random() < 0.5 else Pat("lines", max(3.0, 0.08 * t.s), 1, 195, 0, rng), t, K["floor fill/pattern"])
        for b in pl.balconies:
            if rng.random() < 0.6:
                cv.gpattern(b, Pat("grid", rng.uniform(0.4, 0.6) * t.s, 1, 170, 0, rng), t, K["balcony/terrace floor"])
            cv.gstroke(b, ctx.ink, 1, t, K["balcony/terrace floor"])
        return
    marketing = look == "colour" or (look in ("poche_black", "poche_grey") and rng.random() < 0.3)
    k = K["floor fill/pattern"]
    from render import Pat
    for room in pl.rooms:
        q = rng.random()
        if marketing and q < 0.75:
            col = PASTEL[int(rng.integers(len(PASTEL)))] if rng.random() < 0.7 else (int(rng.integers(150, 200)), int(rng.integers(180, 215)), int(rng.integers(210, 235)))
            cv.gfill(room, col, t, k)
            if rng.random() < 0.3:
                cv.gpattern(room, Pat("lines", rng.uniform(5, 12), 1, 170, rng.choice([0, 90]), rng), t, k)
        elif room.area < 7 and q < 0.25:
            cv.gpattern(room, Pat("grid", rng.uniform(0.3, 0.6) * t.s, 1, 175, 0, rng), t, k)
        elif q < 0.04:
            cv.gpattern(room, Pat("lines", rng.uniform(4, 10), 1, 180, rng.choice([0, 90, 45]), rng), t, k)
    for b in pl.balconies:
        if rng.random() < 0.6:
            g = int(rng.integers(205, 235))
            cv.gfill(b, (g, g, g), t, K["balcony/terrace floor"])
        elif rng.random() < 0.5:
            cv.gpattern(b, Pat("lines", rng.uniform(0.12, 0.2) * t.s, 1, 120, rng.choice([0, 90]), rng), t, K["balcony/terrace floor"])
        if rng.random() < 0.5:
            cv.gstroke(b, ctx.ink, 1, t, K["balcony/terrace floor"])
    if getattr(pl, "porch", None) is not None and rng.random() < 0.7:
        cv.gpattern(pl.porch, Pat("lines", rng.uniform(0.12, 0.18) * t.s, 1, 110, rng.choice([0, 90]), rng), t, K["balcony/terrace floor"])
        cv.gstroke(pl.porch, ctx.ink, 1, t, K["balcony/terrace floor"])


# ------------------------------------------------------------------ annotation
def _tick(cv, p, d, size, style, ink, k):
    n = np.array([-d[1], d[0]])
    if style == "slash":
        e = (d + n) / math.sqrt(2) * size
        cv.line(p - e, p + e, ink, 2, k)
    elif style == "arrow":                                     # two filled heads, back to back at the mark
        for s in (-1, 1):
            cv.fill([np.array([p, p + d * size * 1.6 * s + n * size * 0.4, p + d * size * 1.6 * s - n * size * 0.4])], ink, k)
    elif style == "dot":
        cv.circle(p, max(1.5, size * 0.35), ink, 1, k, filled=True)
    elif style == "circle":
        cv.circle(p, max(2, size * 0.5), ink, 1, k)


def dimensions(ctx):
    """Chains of dimensions outside the plan on 1-4 sides, 1-3 tiers, ticks at corners and openings."""
    pl, rng, cv, t, hand = ctx.pl, ctx.rng, ctx.cv, ctx.t, ctx.hand
    k = K["dimension"]
    x0, y0, x1, y1 = pl.P.bounds
    style = rng.choice(["slash", "arrow", "dot", "circle"], p=[0.5, 0.25, 0.15, 0.1])
    ink = ctx.ink
    size = max(3.0, hand.cap * 0.35)
    sides = [s for s in ("top", "bottom", "left", "right") if rng.random() < 0.65]
    cs = np.asarray(pl.P.exterior.coords)
    edges = []
    for o in pl.openings:
        if o.host == "ext":
            c = np.asarray(o.piece.coords)
            edges += [c[0], c[-1]]
    for side in sides:
        horiz = side in ("top", "bottom")
        sign = -1 if side in ("top", "left") else 1
        base = (y0 if side == "top" else y1) if horiz else (x0 if side == "left" else x1)
        gap = rng.uniform(0.8, 2.0)
        tiers = int(rng.integers(1, 4))
        pts_all = sorted(set([round(p[0 if horiz else 1], 2) for p in cs] + [round(p[0 if horiz else 1], 2) for p in edges]))
        pts_c = sorted(set(round(p[0 if horiz else 1], 2) for p in cs))
        lo, hi = (x0, x1) if horiz else (y0, y1)
        for ti in range(tiers):
            off = base + sign * (gap + ti * rng.uniform(0.45, 0.8))
            marks = [pts_all, pts_c, [lo, hi]][ti if tiers == 3 else (0 if ti == 0 else 2)]
            marks = [m for m in marks if lo - 0.01 <= m <= hi + 0.01]
            if len(marks) < 2:
                continue
            def P(m):
                return t((m, off) if horiz else (off, m))
            a, b = P(marks[0]), P(marks[-1])
            cv.line(a - (b - a) / max(np.hypot(*(b - a)), 1) * size, b + (b - a) / max(np.hypot(*(b - a)), 1) * size, ink, 1, k)
            d = (b - a) / max(np.hypot(*(b - a)), 1e-9)
            for m in marks:
                p = P(m)
                foot = t((m, base + sign * 0.15) if horiz else (base + sign * 0.15, m))
                if ti == 0 or rng.random() < 0.5:
                    cv.line(foot, p + (p - foot) / max(np.hypot(*(p - foot)), 1) * size, ink, 1, k)
                _tick(cv, p, d, size, style, ink, k)
            for m0, m1 in zip(marks[:-1], marks[1:]):
                if (m1 - m0) * t.s < hand.cap * 2.2:
                    continue
                mid = (P(m0) + P(m1)) / 2
                nn = np.array([-d[1], d[0]]) * (hand.cap * 0.7) * (-1 if horiz else 1)
                text(cv, _len_txt(m1 - m0, hand, rng), mid + nn, hand.cap * 0.62, hand, angle=0 if horiz else 90, k=k)


def grid(ctx, both=None):
    pl, rng, cv, t, hand = ctx.pl, ctx.rng, ctx.cv, ctx.t, ctx.hand
    both = rng.random() < 0.3 if both is None else both
    col = ctx.ink if rng.random() < 0.7 else ((0, 140, 230) if rng.random() < 0.5 else (90, 90, 90))
    k = K["grid line"]
    x0, y0, x1, y1 = pl.P.bounds
    sp = rng.uniform(3.0, 8.0)
    ext = rng.uniform(1.5, 3.0)
    r = max(6, hand.cap * rng.uniform(0.6, 1.0))
    dash = (r * 2.2, r * 0.4, r * 0.3, r * 0.4)
    labels = "ABCDEFGHJKLMN"
    for i, x in enumerate(np.arange(x0 + rng.uniform(0, sp), x1, sp)):
        a, b = t((x, y0 - ext)), t((x, y1 + (ext if both else ext * 0.4)))
        cv.line(a, b, col, 1, k, dash=dash)
        for c in ([a - np.array([0, r])] + ([b + np.array([0, r])] if both else [])):
            cv.circle(c, r, ctx.ink, 1, k)
            text(cv, str(i + 1), c, r * 0.8, hand, k=k)
    for j, y in enumerate(np.arange(y0 + rng.uniform(0, sp), y1, sp)):
        a, b = t((x0 - ext, y)), t((x1 + (ext if both else ext * 0.4), y))
        cv.line(a, b, col, 1, k, dash=dash)
        for c in ([a - np.array([r, 0])] + ([b + np.array([r, 0])] if both else [])):
            cv.circle(c, r, ctx.ink, 1, k)
            text(cv, labels[j % len(labels)], c, r * 0.8, hand, k=k)


def room_text(ctx):
    pl, rng, cv, t, hand = ctx.pl, ctx.rng, ctx.cv, ctx.t, ctx.hand
    k = K["text"]
    names = ROOMS[hand.lang]
    boxed = rng.random() < 0.15
    for room in pl.rooms:
        if rng.random() < 0.15:
            continue
        c = room.representative_point()
        p = t((c.x, c.y))
        nm = names[int(rng.integers(len(names)))]
        nm = nm.lower() if hand.lower else nm
        cap = hand.cap * rng.uniform(0.9, 1.2)
        bb = text(cv, nm, p, cap, hand, k=k, bold=rng.random() < 0.2)
        if bb and hand.lang == "au" and rng.random() < 0.6:
            text(cv, FINISH[int(rng.integers(len(FINISH)))], p + (0, cap * 1.3), cap * 0.6, hand, k=k)
            continue
        if bb and rng.random() < 0.6:
            ar = room.area
            s = f"{ar:.1f} m²" if rng.random() < 0.6 else (f"{ar:.1f}".replace(".", ",") + " m2" if rng.random() < 0.5 else f"{ar * 10.764:.0f} SF")
            text(cv, s, p + (0, cap * 1.5), cap * 0.7, hand, k=k)
        if bb and boxed:
            x0, y0, x1, y1 = bb
            cv.poly(np.array([[x0 - 3, y0 - 3], [x1 + 3, y0 - 3], [x1 + 3, y1 + cap * 1.8], [x0 - 3, y1 + cap * 1.8]]), ctx.ink, 1, k, closed=True)


def tags(ctx):
    """Wall type hexagons, door numbers in circles, window tags, fire-rating line types along walls."""
    pl, rng, cv, t, hand = ctx.pl, ctx.rng, ctx.cv, ctx.t, ctx.hand
    k = K["symbol/tag/section"]
    r = max(5, hand.cap * 0.55)
    if rng.random() < 0.4:
        codes = rng.choice(["A", "B", "C", "D", "B-1", "P1", "P2", "W3", "1A", "2"], size=3)
        for w in pl.walls:
            if w.demolished or rng.random() < 0.5:
                continue
            c = w.line.interpolate(0.5, normalized=True)
            q = np.asarray(w.line.coords)
            d = q[-1] - q[0]
            d = d / max(np.hypot(*d), 1e-9)
            n = np.array([-d[1], d[0]])
            p = t((c.x, c.y)) + n * (w.t * t.s / 2 + r * 2.2)
            ang = np.linspace(0, 2 * np.pi, 7) + (np.pi / 6 if rng.random() < 0.5 else 0)
            cv.poly(np.stack([p[0] + r * np.cos(ang), p[1] + r * np.sin(ang)], 1), ctx.ink, 1, k, closed=True)
            text(cv, str(codes[int(rng.integers(3))]), p, r * 0.75, hand, k=k)
            if rng.random() < 0.4:
                cv.line(p - n * r, t((c.x, c.y)), ctx.ink, 1, k)
    if rng.random() < 0.35:
        for i, o in enumerate(pl.openings):
            if rng.random() < 0.5:
                continue
            c = o.piece.interpolate(0.5, normalized=True)
            q = np.asarray(o.piece.coords)
            d = q[-1] - q[0]
            d = d / max(np.hypot(*d), 1e-9)
            n = np.array([-d[1], d[0]]) * (1 if rng.random() < 0.5 else -1)
            p = t((c.x, c.y)) + n * (o.t * t.s / 2 + r * 2)
            if o.kind == "window":
                cv.poly(np.array([p + (-r, -r * 0.7), p + (r, -r * 0.7), p + (r, r * 0.7), p + (-r, r * 0.7)]), ctx.ink, 1, k, closed=True)
                text(cv, f"W{i % 9 + 1}", p, r * 0.65, hand, k=k)
            else:
                cv.circle(p, r, ctx.ink, 1, k)
                text(cv, f"{100 + i}", p, r * 0.6, hand, k=k)
    if rng.random() < 0.12:                                                        # fire-rated walls: dashed coloured line with text
        col = [(0, 160, 0), (0, 0, 220), (200, 100, 0), (180, 0, 180)][int(rng.integers(4))]
        for w in pl.walls:
            if w.demolished or rng.random() < 0.6:
                continue
            pts = t(np.asarray(w.line.coords))
            if len(pts) < 2:
                continue
            for seg in __import__("render").dashed(pts, (14, 6, 3, 6)):
                cv.poly(seg, col, 2, K["fire-rating line"])
            c = (pts[0] + pts[-1]) / 2
            text(cv, rng.choice(["FB1", "FW2", "1HR", "2HR", "EI60", "REI90", "SP"]), c, max(6, r * 0.7), hand, col=col, k=K["fire-rating line"])


def overhead(ctx):
    """Eaves outline, beams (a dashed pair as wide as a wall), skylights: dashed things that are not walls."""
    pl, rng, cv, t = ctx.pl, ctx.rng, ctx.cv, ctx.t
    k = K["overhead dashed"]
    d = max(4, t.s * 0.12)
    if rng.random() < 0.35:
        eav = pl.P.buffer(rng.uniform(0.3, 0.9), join_style="mitre")
        cv.gstroke(eav, ctx.ink, 1, t, k, dash=(d, d * 0.6))
    if rng.random() < 0.3:
        x0, y0, x1, y1 = pl.inner.bounds
        for _ in range(int(rng.integers(1, 4))):
            w = rng.uniform(0.2, 0.45)
            if rng.random() < 0.5:
                y = rng.uniform(y0 + 1, y1 - 1)
                ln = LineString([(x0, y), (x1, y)]).intersection(pl.inner)
            else:
                x = rng.uniform(x0 + 1, x1 - 1)
                ln = LineString([(x, y0), (x, y1)]).intersection(pl.inner)
            for g in _lines(ln):
                for off in (-w / 2, w / 2):
                    for h in _lines(g.offset_curve(off)):
                        cv.poly(t(np.asarray(h.coords)), ctx.ink, 1, k, dash=(d, d * 0.5, d * 0.25, d * 0.5) if rng.random() < 0.5 else (d, d * 0.6))
    if rng.random() < 0.15 and pl.rooms:
        room = pl.rooms[int(rng.integers(len(pl.rooms)))]
        c = room.representative_point()
        s = rng.uniform(0.6, 1.2)
        sk = box(c.x - s / 2, c.y - s / 2, c.x + s / 2, c.y + s / 2)
        cv.gstroke(sk, ctx.ink, 1, t, k, dash=(d, d * 0.6))
        q = t(np.asarray(sk.exterior.coords))
        cv.line(q[0], q[2], ctx.ink, 1, k, dash=(d, d * 0.6))
        cv.line(q[1], q[3], ctx.ink, 1, k, dash=(d, d * 0.6))


def section_cuts(ctx):
    pl, rng, cv, t, hand = ctx.pl, ctx.rng, ctx.cv, ctx.t, ctx.hand
    k = K["symbol/tag/section"]
    x0, y0, x1, y1 = pl.P.bounds
    for _ in range(int(rng.integers(1, 3))):
        r = max(7, hand.cap * 0.8)
        if rng.random() < 0.5:
            y = rng.uniform(y0 + 0.5, y1 - 0.5)
            a, b = t((x0 - 1.5, y)), t((x1 + 1.5, y))
        else:
            x = rng.uniform(x0 + 0.5, x1 - 0.5)
            a, b = t((x, y0 - 1.5)), t((x, y1 + 1.5))
        lw = int(rng.choice([1, 2, 3, 4]))
        whole = rng.random() < 0.4
        d = (b - a) / max(np.hypot(*(b - a)), 1e-9)
        if whole:
            cv.line(a, b, ctx.ink, lw, k, dash=(r * 3, r * 0.6, r * 0.5, r * 0.6))
        else:
            cv.line(a, a + d * r * 3, ctx.ink, lw + 1, k)
            cv.line(b, b - d * r * 3, ctx.ink, lw + 1, k)
        lab = rng.choice(["A", "B", "1", "2", "C"])
        n = np.array([-d[1], d[0]])
        look = n * (1 if rng.random() < 0.5 else -1)                             # the direction of view
        for p, s in ((a, 1), (b, -1)):
            c = p - d * r * s
            cv.circle(c, r, ctx.ink, 1, k)
            cv.fill([np.array([c + look * r * 1.9, c + d * r * 0.9, c - d * r * 0.9])], ctx.ink, k)
            text(cv, lab, c, r * 0.8, hand, k=k)


def annotate(ctx):
    rng = ctx.rng
    look = ctx.st["look"]
    cad = look in ("outline_hatch", "cad_layered", "mixed", "outline")
    if rng.random() < (0.75 if cad else 0.5):
        dimensions(ctx)
    if rng.random() < (0.35 if cad or ctx.pl.kind == "office" else 0.08):
        grid(ctx)
    if rng.random() < 0.85:
        room_text(ctx)
    if rng.random() < (0.5 if cad else 0.2):
        tags(ctx)
    overhead(ctx)
    if rng.random() < (0.3 if cad else 0.08):
        section_cuts(ctx)


# ------------------------------------------------------------------ site
def site(ctx):
    pl, rng, cv, t = ctx.pl, ctx.rng, ctx.cv, ctx.t
    if rng.random() > (0.45 if pl.kind == "house" else 0.15):
        return
    k = K["site object"]
    x0, y0, x1, y1 = pl.P.bounds
    pad = rng.uniform(2.0, 5.0)
    lot = box(x0 - pad, y0 - pad, x1 + pad * rng.uniform(0.8, 1.6), y1 + pad * rng.uniform(0.8, 1.6))
    d = max(5, t.s * 0.4)
    q = rng.random()
    if q < 0.5:
        cv.gstroke(lot, ctx.ink, int(rng.choice([1, 2, 3])), t, k, dash=(d * 2, d * 0.4, d * 0.3, d * 0.4, d * 0.3, d * 0.4))
    else:                                                                         # fence: line with x's
        cv.gstroke(lot, ctx.ink, 1, t, k)
        ring = LineString(lot.exterior.coords)
        for s in np.arange(0, ring.length, rng.uniform(1.5, 3.0)):
            p = t(np.array(ring.interpolate(s).coords[0]))
            e = max(2.5, t.s * 0.08)
            cv.line(p - e, p + e, ctx.ink, 1, k)
            cv.line(p + (-e, e), p + (e, -e), ctx.ink, 1, k)
    for _ in range(int(rng.integers(0, 6))):                                     # trees
        c = (rng.uniform(lot.bounds[0], lot.bounds[2]), rng.uniform(lot.bounds[1], lot.bounds[3]))
        if pl.P.buffer(1.0).contains(Point(c)):
            continue
        r = rng.uniform(0.8, 2.5) * t.s
        p = t(np.array(c))
        cv.circle(p, r, ctx.ink, 1, k)
        if rng.random() < 0.5:
            cv.line(p - (r * 0.3, 0), p + (r * 0.3, 0), ctx.ink, 1, k)
            cv.line(p - (0, r * 0.3), p + (0, r * 0.3), ctx.ink, 1, k)
    if rng.random() < 0.6:                                                        # a path / driveway: kerb double lines
        ed = np.asarray(pl.P.exterior.coords)
        a = ed[int(rng.integers(len(ed) - 1))]
        w = rng.uniform(1.0, 3.5)
        far = np.array([a[0], lot.bounds[3]]) if rng.random() < 0.5 else np.array([lot.bounds[0], a[1]])
        path = LineString([a, far])
        for off in (-w / 2, w / 2):
            for g in _lines(path.offset_curve(off)):
                cv.poly(t(np.asarray(g.coords)), ctx.ink, int(rng.choice([1, 2])), k)
    if rng.random() < 0.3:                                                        # hedge: scalloped band
        ring = LineString(lot.buffer(-0.6).exterior.coords)
        pts = []
        for s in np.arange(0, ring.length, 0.35):
            pts.append(ring.interpolate(s).coords[0])
        pts = np.array(pts)
        for i in range(0, len(pts) - 1, 1):
            c = t((pts[i] + pts[i + 1]) / 2)
            cv.arc(c, 0.2 * t.s, 0, 180, ctx.ink, 1, k)


# ------------------------------------------------------------------ the sheet
TITLES = ["FLOOR PLAN", "GROUND FLOOR", "1. KERROS", "2. KERROS", "POHJAPIIRUSTUS", "PLAN DU REZ-DE-CHAUSSEE", "GRUNDRISS EG", "PLANTA BAJA",
          "LEVEL 01", "LEVEL 02", "UNIT A", "TYPICAL FLOOR", "EXISTING PLAN", "PROPOSED PLAN", "DEMOLITION PLAN", "ПЛАН 1-ГО ЭТАЖА"]
COMPANY = ["NORDIC PLANS OY", "STUDIO ARC", "ATELIER 4", "ARK-TEAM", "BUILD DESIGN LTD", "HOME SKETCH", "PLANWORKS", "ARCHI+", "M&R ARKKITEHDIT", "BLUELINE"]


def sheet(cv, rng, hand, content):
    """Page furniture around the drawing(s). content = (x0, y0, x1, y1) of the plans in px."""
    H, W = cv.H, cv.W
    k = K["frame/table/title"]
    ink = hand.ink
    if rng.random() < 0.25:                                                       # border
        m = int(rng.integers(6, 30))
        cv.poly(np.array([[m, m], [W - m, m], [W - m, H - m], [m, H - m]], float), ink, int(rng.integers(2, 6)), k, closed=True)
        if rng.random() < 0.5:
            m2 = m + int(rng.integers(4, 10))
            cv.poly(np.array([[m2, m2], [W - m2, m2], [W - m2, H - m2], [m2, H - m2]], float), ink, 1, k, closed=True)
    if rng.random() < 0.25:                                                       # title block / schedule table
        tw, th = int(W * rng.uniform(0.2, 0.38)), int(H * rng.uniform(0.08, 0.2))
        x0 = W - tw - 12 if rng.random() < 0.7 else 12
        y0 = H - th - 12
        cv.poly(np.array([[x0, y0], [x0 + tw, y0], [x0 + tw, y0 + th], [x0, y0 + th]], float), ink, 2, k, closed=True)
        rows = int(rng.integers(3, 8))
        cols = int(rng.integers(2, 5))
        for i in range(1, rows):
            y = y0 + th * i / rows
            cv.line((x0, y), (x0 + tw, y), ink, 1, k)
        for j in range(1, cols):
            x = x0 + tw * j / cols
            cv.line((x, y0 + th / rows), (x, y0 + th), ink, 1, k)
        text(cv, COMPANY[int(rng.integers(len(COMPANY)))], (x0 + tw / 2, y0 + th / rows / 2), max(7, th / rows * 0.45), hand, k=k, bold=True)
        for i in range(1, rows):
            for j in range(cols):
                if rng.random() < 0.7:
                    s = rng.choice(["SCALE 1:100", "1:50", "DATE", "12.03.2019", "DRAWN", "AB", "REV", "A", "SHEET", "A-101", "PROJECT", "2019-114", "CHECKED", "KL"])
                    text(cv, s, (x0 + tw * (j + 0.5) / cols, y0 + th * (i + 0.5) / rows), max(6, th / rows * 0.38), hand, k=k)
    if rng.random() < 0.5:                                                        # drawing title
        cx0, cy0, cx1, cy1 = content
        s = TITLES[int(rng.integers(len(TITLES)))] + ("  1:100" if rng.random() < 0.4 else "")
        y = min(H - 10, cy1 + hand.cap * 2.2)
        bb = text(cv, s, ((cx0 + cx1) / 2 if rng.random() < 0.5 else cx0 + hand.cap * 6, y), hand.cap * rng.uniform(1.0, 1.8), hand, k=k, bold=rng.random() < 0.5)
        if bb and rng.random() < 0.4:
            cv.line((bb[0], bb[3] + 2), (bb[2], bb[3] + 2), ink, 2, k)
    if rng.random() < 0.3:                                                        # north arrow
        c = np.array([rng.uniform(30, W - 30), rng.uniform(30, H - 30)])
        r = rng.uniform(12, 35)
        cv.circle(c, r, ink, 1, K["symbol/tag/section"])
        cv.fill([np.array([c + (0, -r * 1.2), c + (r * 0.35, r * 0.4), c, c + (-r * 0.35, r * 0.4)])], ink, K["symbol/tag/section"])
        text(cv, "N", c + (0, -r * 1.6), r * 0.5, hand, k=K["symbol/tag/section"])
    if rng.random() < 0.25:                                                       # scale bar: black/white blocks (lookalike of a wall)
        x, y = rng.uniform(20, W * 0.6), rng.uniform(H * 0.75, H - 25)
        seg = rng.uniform(15, 50)
        hh = rng.uniform(4, 10)
        for i in range(int(rng.integers(3, 6))):
            q = np.array([[x + i * seg, y], [x + (i + 1) * seg, y], [x + (i + 1) * seg, y + hh], [x + i * seg, y + hh]])
            if i % 2 == 0:
                cv.fill([q], ink, K["scale bar"])
            cv.poly(q, ink, 1, K["scale bar"], closed=True)
            text(cv, str(i * int(rng.choice([1, 2, 5]))), (x + i * seg, y - hh * 1.3), max(6, hh * 1.1), hand, k=K["scale bar"])
    if rng.random() < 0.25:                                                       # notes paragraph
        x, y = rng.uniform(15, W * 0.5), rng.uniform(15, H * 0.4)
        cap = max(6, hand.cap * rng.uniform(0.45, 0.7))
        for i in range(int(rng.integers(2, 8))):
            s = " ".join(rng.choice(["ALL", "DIMENSIONS", "IN", "MM", "VERIFY", "ON", "SITE", "WALLS", "TO", "BE", "100", "THICK", "UNLESS", "NOTED", "SEE", "DETAIL", "3/A-501", "ei", "mittakaavassa", "Ohjeellinen"], size=int(rng.integers(3, 8))))
            text(cv, s, (x + len(s) * cap * 0.3, y + i * cap * 1.6), cap, hand, k=K["text"])
    if rng.random() < 0.1:                                                        # logo box
        x, y = rng.uniform(15, W - 160), rng.uniform(15, 60)
        col = [(30, 30, 200), (180, 90, 20), (40, 140, 40)][int(rng.integers(3))]
        cv.fill([np.array([[x, y], [x + 40, y], [x + 40, y + 40], [x, y + 40]], float)], col, k)
        text(cv, COMPANY[int(rng.integers(len(COMPANY)))], (x + 110, y + 20), 13, hand, col=col, k=k, bold=True)
    if rng.random() < 0.06:                                                       # watermark
        g = int(rng.integers(200, 235))
        text(cv, rng.choice(["PRELIMINARY", "NOT FOR CONSTRUCTION", "SAMPLE", "DRAFT", "LUONNOS"]), (W / 2, H / 2), min(W, H) * 0.08, hand, col=(g, g, g), angle=float(rng.uniform(20, 40)), k=0)


def hand_marks(cv, rng, hand):
    """Pen strokes, handwritten notes, revision clouds, circles, highlighter: added by a person on the print."""
    from render import wobble
    H, W = cv.H, cv.W
    k = K["hand mark"]
    col = [(170, 60, 20), (30, 30, 200), (40, 130, 40), (60, 60, 60), (0, 0, 0)][int(rng.integers(5))]
    for _ in range(int(rng.integers(1, 6))):
        q = rng.random()
        c = np.array([rng.uniform(0.05, 0.95) * W, rng.uniform(0.05, 0.95) * H])
        if q < 0.3:                                                               # handwriting
            s = rng.choice(["check", "kaksi metria", "?", "OK", "remove", "move door", "new wall?", "yläkerta", "keep", "2400", "see note", "x2"])
            text(cv, str(s), c, rng.uniform(10, 26), hand, col=col, angle=float(rng.uniform(-15, 15)), k=k, script=True)
        elif q < 0.5:                                                             # revision cloud
            r = rng.uniform(30, 120)
            n = int(rng.integers(10, 20))
            for i in range(n):
                a0 = 2 * np.pi * i / n
                p = c + r * np.array([np.cos(a0), np.sin(a0)]) * np.array([1.4, 1.0])
                cv.arc(p, r * 0.35, math.degrees(a0) - 90, math.degrees(a0) + 90, col, 1, k)
        elif q < 0.7:                                                             # stroke / arrow
            pts = np.cumsum(rng.normal(0, 25, (int(rng.integers(3, 8)), 2)), 0) + c
            cv.poly(wobble(pts, rng, 1.2), col, int(rng.integers(1, 4)), k)
        elif q < 0.85:                                                            # circle around something
            r = rng.uniform(15, 60)
            pts = np.array([c + r * np.array([np.cos(a), np.sin(a) * 0.8]) for a in np.linspace(0, 2.2 * np.pi, 50)])
            cv.poly(wobble(pts, rng, 1.5), col, 2, k)
        else:                                                                     # highlighter
            a = c
            b = c + np.array([rng.uniform(60, 250), rng.uniform(-10, 10)])
            over = cv.img.copy()
            cv2.line(over, tuple(np.int32(a)), tuple(np.int32(b)), (80, 240, 250), int(rng.integers(10, 20)))
            cv.img[:] = cv2.addWeighted(over, 0.4, cv.img, 0.6, 0)


# ------------------------------------------------------------------ construction sheets (production look)
def parking(ctx):
    """Basement car park: rows of stalls (2.4-2.6 m by 5.4 m) either side of 6-6.5 m aisles, numbers, arrows."""
    pl, rng, cv, t, hand = ctx.pl, ctx.rng, ctx.cv, ctx.t, ctx.hand
    if not getattr(pl, "carpark", False):
        return
    from shapely.ops import unary_union
    k = K["parking"]
    free = pl.inner.buffer(-0.2)
    if pl.cores:
        free = free.difference(unary_union(pl.cores).buffer(1.0))
    if not pl.columns.is_empty:
        free = free.difference(pl.columns.buffer(0.15))
    x0, y0, x1, y1 = pl.inner.bounds
    sw, sd, aw = rng.uniform(2.4, 2.6), 5.4, rng.uniform(5.8, 6.6)
    vertical = rng.random() < 0.5
    mod = 2 * sd + aw
    n = 1
    off = rng.uniform(0, 3)
    lo, hi = (y0, y1) if not vertical else (x0, x1)
    a0, a1 = (x0, x1) if not vertical else (y0, y1)
    r = lo + off
    while r + sd < hi:
        for band in ((r, r + sd), (r + sd + aw, r + 2 * sd + aw)):
            for v in np.arange(a0 + rng.uniform(0, sw), a1, sw):
                seg = LineString([(v, band[0]), (v, band[1])]) if not vertical else LineString([(band[0], v), (band[1], v)])
                for g in _lines(seg.intersection(free)):
                    if g.length > 2.0:
                        cv.poly(t(np.asarray(g.coords)), ctx.ink, 1, k)
                        if rng.random() < 0.5:
                            c = np.array(g.interpolate(0.5, normalized=True).coords[0]) + ((sw / 2, 0) if not vertical else (0, sw / 2))
                            if free.contains(Point(*c)):
                                text(cv, str(n), t(c), max(6, hand.cap * 0.55), hand, k=k)
                                n += 1
            back = LineString([(a0, band[1] if band[0] == r else band[0]), (a1, band[1] if band[0] == r else band[0])]) if not vertical else None
            if back is not None:
                for g in _lines(back.intersection(free)):
                    cv.poly(t(np.asarray(g.coords)), ctx.ink, 1, k)
        mid = r + sd + aw / 2
        for v in np.arange(a0 + 6, a1 - 6, rng.uniform(12, 25)):
            c = (v, mid) if not vertical else (mid, v)
            if free.contains(Point(*c)):
                d = np.array((1.0, 0.0) if not vertical else (0.0, 1.0)) * rng.choice([-1, 1])
                p0, p1 = t(np.array(c) - d * 1.2), t(np.array(c) + d * 1.2)
                cv.line(p0, p1, ctx.ink, 1, k)
                nn = np.array([-d[1], d[0]])
                cv.fill([np.array([p1 + d * 6, p1 + nn * 4, p1 - nn * 4])], ctx.ink, k)
        r += mod + rng.uniform(0, 0.6)


def faces(ctx):
    """Fire / acoustic walls marked by a thick coloured line along one face (as on many construction sheets)."""
    pl, rng, cv, t = ctx.pl, ctx.rng, ctx.cv, ctx.t
    col = [(200, 120, 20), (200, 140, 0), (40, 40, 210), (40, 160, 40)][int(rng.integers(4))]
    lw = int(rng.choice([2, 3, 4]))
    for w in pl.walls:
        if w.demolished or (w.cls not in ("party", "bearing") and rng.random() > 0.15):
            continue
        side = w.t / 2 * (1 if rng.random() < 0.5 else -1)
        for g in _lines(w.line.offset_curve(side)):
            cv.poly(t(np.asarray(g.coords)), col, lw, K["fire-rating line"])
    if rng.random() < 0.5:
        ring = pl.P.buffer(-pl.t_ext / 2 + pl.t_ext / 2 * rng.choice([-1, 1]), join_style="mitre")
        for p in _polys(ring):
            cv.poly(t(np.asarray(p.exterior.coords)), col, lw, K["fire-rating line"], closed=True)


def compartments(ctx):
    """Red dashed fire-compartment / unit boundary lines running along and across the plan."""
    pl, rng, cv, t = ctx.pl, ctx.rng, ctx.cv, ctx.t
    col = (40, 40, 220) if rng.random() < 0.8 else (200, 60, 200)
    d = max(5, t.s * 0.3)
    for _ in range(int(rng.integers(1, 4))):
        if pl.walls and rng.random() < 0.6:
            w = pl.walls[int(rng.integers(len(pl.walls)))]
            g = w.line.offset_curve(rng.uniform(-0.4, 0.4))
            lines = _lines(g)
        else:
            x0, y0, x1, y1 = pl.P.bounds
            y = rng.uniform(y0, y1)
            lines = _lines(LineString([(x0 - 2, y), (x1 + 2, y)]))
        for g in lines:
            cv.poly(t(np.asarray(g.coords)), col, int(rng.choice([1, 2, 3])), K["fire-rating line"], dash=(d * 1.5, d * 0.6))


def services(ctx, fade=True):
    """A services sheet: the architecture is faded to an underlay, pipes / ducts / cable trays, sprinklers or light
    fittings in a grid, and callouts with leaders. The walls are still walls (faint)."""
    pl, rng, cv, t, hand = ctx.pl, ctx.rng, ctx.cv, ctx.t, ctx.hand
    if fade:
        a = rng.uniform(0.35, 0.7) if rng.random() < 0.8 else rng.uniform(0.75, 1.0)
        g = cv.img.astype(np.float32)
        if rng.random() < 0.6:
            g = np.repeat(g.mean(2, keepdims=True), 3, 2)
        cv.img[:] = (255 - (255 - g) * a).astype(np.uint8)
    cols = [(200, 0, 200), (40, 170, 40), (210, 120, 0), (30, 30, 220), (0, 140, 255), (60, 60, 60)]
    inner = pl.inner
    x0, y0, x1, y1 = inner.bounds
    for i in range(max(1, int(rng.integers(5, 16) * max(0.25, min(ctx.cx, 2.0))))):
        col = cols[int(rng.integers(len(cols)))]
        lw = int(rng.choice([1, 2, 2, 3, 4]))
        dash = (8, 4) if rng.random() < 0.25 else None
        p = np.array([rng.uniform(x0, x1), rng.uniform(y0, y1)])
        pts = [p.copy()]
        ax = getattr(pl, "axes", None)
        for _ in range(int(rng.integers(4, 14))):
            d = np.array([(1, 0), (-1, 0), (0, 1), (0, -1)][int(rng.integers(4))], float)
            q = p + d * rng.uniform(2, 18)
            if not inner.buffer(-0.3).contains(LineString([p, q])):
                continue
            p = q
            pts.append(p.copy())
        if len(pts) < 2:
            continue
        pts = np.array(pts)
        cv.poly(t(pts), col, lw, K["services line"], dash=dash)
        main = LineString(pts)
        for _ in range(int(rng.integers(2, 14))):                        # branches ending in a symbol
            b = np.array(main.interpolate(rng.uniform(0, main.length)).coords[0])
            d = np.array([(1, 0), (-1, 0), (0, 1), (0, -1)][int(rng.integers(4))], float)
            e = b + d * rng.uniform(0.8, 4)
            if inner.contains(Point(*e)):
                cv.line(t(b), t(e), col, max(1, lw - 1), K["services line"])
                cv.circle(t(e), max(2.5, t.s * 0.12), col, 1, K["services symbol"])
        if rng.random() < 0.7:                                          # a callout with a leader to the margin
            b = t(np.array(main.interpolate(rng.uniform(0, main.length)).coords[0]))
            m = np.array([rng.choice([8.0, cv.W - 8.0]), rng.uniform(20, cv.H - 20)])
            tip = m + (np.sign(b[0] - m[0]) * 140, 0)
            cv.line(b, tip, ctx.ink, 1, K["services line"])
            s = rng.choice(["Ø80 SRM", "100 SW @1%", "DN50 CW", "RHU 1200x400", "FHR TYP.", "IL: 61.72", "300 WIDE GRATED DRAIN", "SA 600x300", "EXHAUST RISER"])
            text(cv, str(s), tip + (np.sign(m[0] - tip[0]) * 60, 0), max(7, hand.cap * 0.55), hand, k=K["services line"])
    if rng.random() < 0.6:                                              # sprinkler heads / light fittings in a grid
        sp = rng.uniform(2.8, 4.2)
        col = cols[int(rng.integers(len(cols)))]
        sq = rng.random() < 0.35
        r = max(2.0, t.s * 0.1)
        for xx in np.arange(x0 + sp / 2, x1, sp):
            for yy in np.arange(y0 + sp / 2, y1, sp):
                if inner.buffer(-0.4).contains(Point(xx, yy)) and not pl.int_body.buffer(0.3).contains(Point(xx, yy)):
                    q = t((xx, yy))
                    if sq:
                        cv.poly(np.array([q + (-r * 2, -r), q + (r * 2, -r), q + (r * 2, r), q + (-r * 2, r)]), col, 1, K["services symbol"], closed=True)
                    else:
                        cv.circle(q, r, col, 1, K["services symbol"])


def key_plan(cv, pl, rng, box_):
    """A small outline of the building in the title strip: a tiny wall-like drawing that is not a wall."""
    x0, y0, x1, y1 = box_
    P = pl.P
    bx0, by0, bx1, by1 = P.bounds
    s = min((x1 - x0) / (bx1 - bx0), (y1 - y0) / (by1 - by0)) * 0.85
    ox, oy = x0 + ((x1 - x0) - (bx1 - bx0) * s) / 2 - bx0 * s, y0 + ((y1 - y0) - (by1 - by0) * s) / 2 - by0 * s
    ring = np.asarray(P.exterior.coords) * s + (ox, oy)
    ink = (20, 20, 20)
    if rng.random() < 0.5:
        cv.fill([ring], (200, 200, 200), K["key plan"])
    cv.poly(ring, ink, int(rng.choice([1, 2, 3])), K["key plan"], closed=True)
    if rng.random() < 0.6:
        q = ring[int(rng.integers(len(ring) - 1))]
        cv.fill([np.array([q, q + (12, 0), q + (12, 12), q + (0, 12)])], (40, 40, 220), K["key plan"])


def cd_sheet(cv, rng, hand, content, pl, strip, cx=1.0):
    """Construction-document sheet furniture: the tall title strip on the right (logos, revisions, notes, project and
    drawing number), a key plan, a heavy border, notes columns."""
    H, W = cv.H, cv.W
    k = K["frame/table/title"]
    ink = hand.ink
    m = int(rng.integers(10, 30))
    cv.poly(np.array([[m, m], [W - m, m], [W - m, H - m], [m, H - m]], float), ink, int(rng.integers(1, 4)), k, closed=True)
    sx0, sx1 = W - m - strip, W - m
    cv.line((sx0, m), (sx0, H - m), ink, 2, k)
    y = m + 10
    cap = max(7, strip * 0.045)
    # logos (generic blocks and words)
    for _ in range(int(rng.integers(1, 4))):
        hh = int(rng.uniform(0.04, 0.09) * H)
        col = [(30, 30, 200), (180, 90, 20), (40, 140, 40), (20, 20, 20), (0, 120, 230)][int(rng.integers(5))]
        if rng.random() < 0.5:
            cv.fill([np.array([[sx0 + 10, y], [sx0 + 10 + hh * 0.8, y], [sx0 + 10 + hh * 0.8, y + hh * 0.8], [sx0 + 10, y + hh * 0.8]], float)], col, k)
        name = COMPANY[int(rng.integers(len(COMPANY)))]
        text(cv, name, ((sx0 + sx1) / 2 + strip * 0.1, y + hh * 0.4), max(7, min(hh * 0.3, strip * 0.55 / max(len(name), 1) * 1.6)), hand, col=col, k=k, bold=True)
        y += hh + 8
    # revision table
    rows = int(rng.integers(4, 12))
    rh = cap * 1.6
    for i in range(rows + 1):
        cv.line((sx0, y + i * rh), (sx1, y + i * rh), ink, 1, k)
    for f in (0.15, 0.4, 0.85):
        cv.line((sx0 + strip * f, y), (sx0 + strip * f, y + rows * rh), ink, 1, k)
    for i in range(rows):
        if rng.random() < 0.8:
            text(cv, str(rng.choice(["A", "B", "C", "D", "P1", "P2", "01", "02"])), (sx0 + strip * 0.075, y + (i + 0.5) * rh), cap * 0.8, hand, k=k)
            text(cv, str(rng.choice(["ISSUED FOR CONSTRUCTION", "FOR APPROVAL", "COORDINATION", "TENDER", "AMENDED PER RFI"])), (sx0 + strip * 0.62, y + (i + 0.5) * rh), cap * 0.7, hand, k=k)
    y += rows * rh + 12
    # notes column
    for i in range(int(rng.integers(5, 25))):
        if y > H * 0.7:
            break
        wds = " ".join(rng.choice(["ALL", "WORKS", "TO", "COMPLY", "WITH", "AS", "3500", "NCC", "VERIFY", "DIMENSIONS", "ON", "SITE", "DO", "NOT", "SCALE", "REFER", "TO", "STRUCTURAL", "DRAWINGS"], size=int(rng.integers(3, 7))))
        text(cv, wds, (sx0 + strip * 0.5, y), cap * 0.6, hand, k=K["text"])
        y += cap * 1.1
    # key plan, project, drawing number
    kb = (sx0 + 10, H * 0.72, sx1 - 10, H * 0.84)
    if rng.random() < 0.7:
        key_plan(cv, pl, rng, kb)
    cv.line((sx0, H * 0.86), (sx1, H * 0.86), ink, 2, k)
    text(cv, str(rng.choice(["MIXED USE DEVELOPMENT", "RESIDENTIAL TOWER", "APARTMENTS", "HOTEL", "STAGE 2"])), ((sx0 + sx1) / 2, H * 0.885), cap, hand, k=k, bold=True)
    text(cv, str(rng.choice(TITLES)), ((sx0 + sx1) / 2, H * 0.915), cap * 0.9, hand, k=k)
    text(cv, f"{rng.choice(['A', 'H', 'M', 'E', 'F', 'WD.'])}-{int(rng.integers(100, 9000)):04d}", ((sx0 + sx1) / 2, H * 0.955), cap * 1.8, hand, k=k, bold=True)
    if rng.random() < min(1.0, cx * 1.2):
        sheet_extras(cv, rng, hand, content, sx0)
    if rng.random() < 0.6:
        c = np.array([sx0 - 60, H - m - 60])
        r = 25
        cv.circle(c, r, ink, 1, K["symbol/tag/section"])
        cv.fill([np.array([c + (0, -r * 1.2), c + (r * 0.35, r * 0.4), c, c + (-r * 0.35, r * 0.4)])], ink, K["symbol/tag/section"])


# ------------------------------------------------------------------ layers over the walls (production sheets)
NOTES = ["FIRE RATED WALL FRL 90/90/90", "ACOUSTIC WALL TYPE W3", "PLASTERBOARD LINING TO CEILING", "CONCRETE BLADE WALL", "PRECAST PANEL",
         "EDGE OF SLAB SHOWN DOTTED", "SET DOWN 50mm", "SLAB STEP", "BULKHEAD OVER", "CEILING DROP SHOWN DASHED", "FLOOR WASTE", "HYD. RISER",
         "MECH. DUCT ABOVE", "SKYLIGHT ABOVE", "PRIVACY SCREEN TO DETAIL", "BALUSTRADE 1000 HIGH", "PLANTER BOX", "AC CONDENSER ON BRACKET",
         "LINE OF ROOF OVER", "TITLE BOUNDARY", "WATERPROOF MEMBRANE", "TILED SHOWER RECESS", "STEP-FREE THRESHOLD", "SEE DETAIL 4/A-501",
         "REFER STRUCTURAL", "FRAMELESS GLASS SCREEN", "CAVITY SLIDER", "FIRE HOSE REEL", "EXTERNAL LIFT CONTROL PANEL TO BE MIN 500mm AWAY",
         "FEATURE FACEBRICK WALL", "MOTORISED EXTERNAL SCREEN", "BAR OVER WINE FRIDGES", "CONCRETE COLUMN REFER STR.", "SHAFT 1-HR FRL",
         "EXISTING WALL TO BE REMOVED", "NEW OPENING IN EXISTING WALL", "INFILL WALL TO MATCH", "RAKED CEILING", "STORAGE CAGES",
         "MAILBOXES", "BIN STORE", "PRAM STORE", "LOUVRES", "PAINTED STEEL FRAME", "CONC. UPSTAND", "FIRE DOOR -/60/30 SM"]
LEVELS = ["FFL +{:.3f}", "SSL +{:.3f}", "TW+{:.3f}", "RL {:.2f}", "FFL {:.3f}", "TOS {:.3f}", "U/S SLAB {:.3f}"]


def _rand_wall_point(pl, rng, face=True):
    ws = [w for w in pl.walls if not w.demolished]
    if not ws or rng.random() < 0.3:
        ring = pl.P.exterior
        p = np.array(ring.interpolate(rng.uniform(0, ring.length)).coords[0])
        return p
    w = ws[int(rng.integers(len(ws)))]
    p = np.array(w.line.interpolate(rng.uniform(0.1, 0.9), normalized=True).coords[0])
    if face:
        c = np.asarray(w.line.coords)
        d = c[-1] - c[0]
        d = d / max(np.hypot(*d), 1e-9)
        p = p + np.array([-d[1], d[0]]) * (w.t / 2) * rng.choice([-1, 1])
    return p


def _rand_room_point(pl, rng):
    if not pl.rooms:
        return np.array(pl.P.representative_point().coords[0])
    r = pl.rooms[int(rng.integers(len(pl.rooms)))]
    x0, y0, x1, y1 = r.bounds
    for _ in range(10):
        p = Point(rng.uniform(x0, x1), rng.uniform(y0, y1))
        if r.contains(p):
            return np.array(p.coords[0])
    return np.array(r.representative_point().coords[0])


def _head(cv, tip, frm, size, col, k, kind):
    d = tip - frm
    d = d / max(np.hypot(*d), 1e-9)
    n = np.array([-d[1], d[0]])
    if kind == "arrow":
        cv.fill([np.array([tip, tip - d * size * 1.8 + n * size * 0.55, tip - d * size * 1.8 - n * size * 0.55])], col, k)
    elif kind == "dot":
        cv.circle(tip, max(1.5, size * 0.45), col, 1, k, filled=True)
    elif kind == "open":
        cv.line(tip, tip - d * size * 1.8 + n * size * 0.6, col, 1, k)
        cv.line(tip, tip - d * size * 1.8 - n * size * 0.6, col, 1, k)


def keynotes(ctx, n):
    """Notes of 1-3 lines with leaders that land on walls or in rooms; some masked (text wipeout hides what is below)."""
    pl, rng, cv, t, hand = ctx.pl, ctx.rng, ctx.cv, ctx.t, ctx.hand
    k = K["text"]
    cap = max(6, hand.cap * rng.uniform(0.45, 0.65))
    col = ctx.ink
    head = rng.choice(["arrow", "dot", "open", "none"], p=[0.5, 0.25, 0.15, 0.1])
    mask = rng.random() < 0.35
    x0, y0, x1, y1 = pl.P.bounds
    for _ in range(n):
        tgt = _rand_wall_point(pl, rng) if rng.random() < 0.65 else _rand_room_point(pl, rng)
        T = t(tgt)
        if rng.random() < 0.55:                                          # note out in the margin
            dd = {"l": tgt[0] - x0, "r": x1 - tgt[0], "t": tgt[1] - y0, "b": y1 - tgt[1]}
            side = min(dd, key=dd.get) if rng.random() < 0.85 else str(rng.choice(["l", "r", "t", "b"]))
            q = {"l": (x0 - rng.uniform(1, 4), tgt[1] + rng.uniform(-3, 3)), "r": (x1 + rng.uniform(1, 4), tgt[1] + rng.uniform(-3, 3)),
                 "t": (tgt[0] + rng.uniform(-3, 3), y0 - rng.uniform(1, 4)), "b": (tgt[0] + rng.uniform(-3, 3), y1 + rng.uniform(1, 4))}[side]
            Q = t(np.array(q))
        else:                                                            # note inside the plan, over rooms and walls
            Q = T + rng.normal(0, 1, 2) * t.s * rng.uniform(1.0, 3.5)
        words = str(rng.choice(NOTES)).split()
        lines, cur = [], ""
        for wd in words:
            if len(cur) + len(wd) > rng.integers(14, 30):
                lines.append(cur)
                cur = wd
            else:
                cur = (cur + " " + wd).strip()
        lines.append(cur)
        lines = lines[:3]
        wmax = max(len(s) for s in lines) * cap * 0.62
        hgt = len(lines) * cap * 1.45
        if mask:
            box_ = np.array([Q + (-wmax / 2 - 3, -hgt / 2 - 2), Q + (wmax / 2 + 3, -hgt / 2 - 2), Q + (wmax / 2 + 3, hgt / 2 + 2), Q + (-wmax / 2 - 3, hgt / 2 + 2)])
            cv.fill([box_], (255, 255, 255), 0)
        for i, s in enumerate(lines):
            text(cv, s, Q + (0, (i - (len(lines) - 1) / 2) * cap * 1.45), cap, hand, col=col, k=k)
        start = Q + (np.sign(T[0] - Q[0]) * wmax / 2, 0) if abs(T[0] - Q[0]) > wmax / 2 else Q + (0, np.sign(T[1] - Q[1]) * hgt / 2)
        if rng.random() < 0.4:
            elbow = np.array([start[0] + np.sign(T[0] - start[0]) * cap * 1.5, start[1]])
            cv.poly(np.array([start, elbow, T]), col, 1, K["symbol/tag/section"])
            _head(cv, T, elbow, cap * 0.5, col, K["symbol/tag/section"], head)
        else:
            cv.line(start, T, col, 1, K["symbol/tag/section"])
            _head(cv, T, start, cap * 0.5, col, K["symbol/tag/section"], head)


def level_marks(ctx, n):
    pl, rng, cv, t, hand = ctx.pl, ctx.rng, ctx.cv, ctx.t, ctx.hand
    k = K["symbol/tag/section"]
    base = rng.uniform(10, 100)
    cap = max(6, hand.cap * 0.5)
    sym = rng.choice(["quarter", "triangle", "cross"])
    for _ in range(n):
        p = t(_rand_room_point(pl, rng) if rng.random() < 0.7 else _rand_wall_point(pl, rng))
        r = cap * 0.7
        if sym == "quarter":
            cv.circle(p, r, ctx.ink, 1, k)
            cv.fill([np.array([p, p + (r, 0), *[p + r * np.array([math.cos(a), -math.sin(a)]) for a in np.linspace(0, math.pi / 2, 6)]])], ctx.ink, k)
        elif sym == "triangle":
            cv.fill([np.array([p, p + (-r, -r * 1.2), p + (r, -r * 1.2)])], ctx.ink, k)
        else:
            cv.line(p - (r, 0), p + (r, 0), ctx.ink, 1, k)
            cv.line(p - (0, r), p + (0, r), ctx.ink, 1, k)
        s = str(rng.choice(LEVELS)).format(base + rng.uniform(-0.5, 0.5))
        text(cv, s, p + (len(s) * cap * 0.33 + r, -r), cap, hand, k=k)


def zone_tints(ctx):
    """Translucent area colours over rooms AND walls (fire compartments, sale areas, scope zones)."""
    pl, rng, cv, t = ctx.pl, ctx.rng, ctx.cv, ctx.t
    cols = [(80, 220, 250), (90, 90, 235), (120, 210, 120), (230, 170, 90), (60, 170, 250), (200, 140, 220)]
    groups = list(getattr(pl, "unit_boxes", [])) or pl.rooms
    if not groups:
        return
    for _ in range(int(rng.integers(1, 5))):
        g = groups[int(rng.integers(len(groups)))]
        if rng.random() < 0.3 and len(groups) > 2:
            g = unary_union_safe([g, groups[int(rng.integers(len(groups)))]])
        col = cols[int(rng.integers(len(cols)))]
        a = rng.uniform(0.15, 0.4)
        over = cv.img.copy()
        for p in _polys(g):
            cv2.fillPoly(over, [np.round(t(np.asarray(p.exterior.coords)) * 16).astype(np.int32)], col, cv2.LINE_AA, shift=4)
        m = np.any(over != cv.img, axis=2)
        cv.img[m] = (cv.img[m] * (1 - a) + over[m] * a).astype(np.uint8)
        if rng.random() < 0.6:
            d = max(5, t.s * 0.25)
            cv.gstroke(g, tuple(int(c * 0.6) for c in col), int(rng.choice([2, 3])), t, K["fire-rating line"], dash=(d * 2, d * 0.6) if rng.random() < 0.6 else None)


def unary_union_safe(gs):
    from shapely.ops import unary_union
    return unary_union(gs)


def wall_symbols(ctx, n):
    """Electrical / fire symbols sitting on wall faces: power points, switches, data, fire hose reels."""
    pl, rng, cv, t, hand = ctx.pl, ctx.rng, ctx.cv, ctx.t, ctx.hand
    k = K["services symbol"]
    col = ctx.ink if rng.random() < 0.6 else [(200, 0, 200), (30, 30, 220), (0, 140, 255)][int(rng.integers(3))]
    r = max(2.5, t.s * 0.09)
    for _ in range(n):
        p = t(_rand_wall_point(pl, rng, face=True))
        kd = rng.integers(5)
        if kd == 0:                                   # double power point
            cv.circle(p, r, col, 1, k)
            cv.line(p + (-r * 0.4, -r * 1.8), p + (-r * 0.4, -r), col, 1, k)
            cv.line(p + (r * 0.4, -r * 1.8), p + (r * 0.4, -r), col, 1, k)
        elif kd == 1:                                 # switch
            cv.circle(p, r * 0.7, col, 1, k, filled=True)
            cv.line(p, p + (r * 1.8, -r * 1.8), col, 1, k)
        elif kd == 2:                                 # data
            cv.poly(np.array([p + (0, -r * 1.3), p + (r * 1.2, r * 0.8), p + (-r * 1.2, r * 0.8)]), col, 1, k, closed=True)
        elif kd == 3:                                 # fire hose reel / extinguisher
            cv.circle(p, r * 1.6, (30, 30, 220), 1, k)
            text(cv, str(rng.choice(["FHR", "FE", "FB"])), p, r * 1.1, hand, col=(30, 30, 220), k=k)
        else:                                         # light on the wall
            cv.circle(p, r * 1.2, col, 1, k)
            cv.line(p + (-r * 0.85, -r * 0.85), p + (r * 0.85, r * 0.85), col, 1, k)
            cv.line(p + (-r * 0.85, r * 0.85), p + (r * 0.85, -r * 0.85), col, 1, k)
    for room in pl.rooms:                             # ceiling lights / smoke detectors in rooms
        if rng.random() < 0.5:
            p = t(np.array(room.representative_point().coords[0])) + rng.normal(0, r * 4, 2)
            cv.circle(p, r * 1.3, col, 1, k)
            if rng.random() < 0.5:
                text(cv, "SD", p, r * 1.0, hand, col=col, k=k)


def inner_dims(ctx, n):
    """Dimension strings across the building: ticks at every wall face they cross."""
    pl, rng, cv, t, hand = ctx.pl, ctx.rng, ctx.cv, ctx.t, ctx.hand
    k = K["dimension"]
    from shapely.ops import unary_union
    walls = unary_union([pl.ext_band, pl.int_body])
    x0, y0, x1, y1 = pl.P.bounds
    size = max(3.0, hand.cap * 0.3)
    for _ in range(n):
        if rng.random() < 0.5:
            y = rng.uniform(y0, y1)
            ln = LineString([(x0 - 0.5, y), (x1 + 0.5, y)])
        else:
            x = rng.uniform(x0, x1)
            ln = LineString([(x, y0 - 0.5), (x, y1 + 0.5)])
        hit = ln.intersection(walls)
        marks = []
        for g in _lines(hit):
            c = np.asarray(g.coords)
            marks += [ln.project(Point(*c[0])), ln.project(Point(*c[-1]))]
        marks = sorted(set(round(m, 3) for m in marks))
        if len(marks) < 3:
            continue
        a, b = t(np.array(ln.interpolate(marks[0]).coords[0])), t(np.array(ln.interpolate(marks[-1]).coords[0]))
        cv.line(a, b, ctx.ink, 1, k)
        d = (b - a) / max(np.hypot(*(b - a)), 1e-9)
        nrm = np.array([-d[1], d[0]])
        for m in marks:
            p = t(np.array(ln.interpolate(m).coords[0]))
            e = (d + nrm) / math.sqrt(2) * size
            cv.line(p - e, p + e, ctx.ink, 2, k)
        for m0, m1 in zip(marks[:-1], marks[1:]):
            if (m1 - m0) * t.s < hand.cap * 1.8:
                continue
            mid = t(np.array(ln.interpolate((m0 + m1) / 2).coords[0])) + nrm * hand.cap * 0.5
            text(cv, _len_txt(m1 - m0, hand, rng), mid, hand.cap * 0.5, hand, angle=0 if abs(d[0]) > abs(d[1]) else 90, k=k)


def clouds(ctx, n):
    pl, rng, cv, t, hand = ctx.pl, ctx.rng, ctx.cv, ctx.t, ctx.hand
    col = (40, 40, 220) if rng.random() < 0.6 else ctx.ink
    k = K["hand mark"]
    for _ in range(n):
        c = t(_rand_room_point(pl, rng))
        rx, ry = t.s * rng.uniform(1.5, 5), t.s * rng.uniform(1.2, 4)
        m = int(max(10, (rx + ry) / max(t.s * 0.3, 4)))
        for i in range(m):
            a0 = 2 * np.pi * i / m
            p = c + np.array([rx * np.cos(a0), ry * np.sin(a0)])
            cv.arc(p, (rx + ry) / m * 1.6, math.degrees(a0) - 100, math.degrees(a0) + 100, col, 1, k)
        tp = c + np.array([rx, -ry]) * 0.85
        s = hand.cap * 0.6
        cv.poly(np.array([tp + (0, -s), tp + (s, s * 0.7), tp + (-s, s * 0.7)]), col, 1, k, closed=True)
        text(cv, str(int(rng.integers(1, 9))), tp + (0, s * 0.1), s * 0.7, hand, col=col, k=k)


def detail_callouts(ctx, n):
    pl, rng, cv, t, hand = ctx.pl, ctx.rng, ctx.cv, ctx.t, ctx.hand
    k = K["symbol/tag/section"]
    for _ in range(n):
        c = t(_rand_wall_point(pl, rng, face=False))
        R = t.s * rng.uniform(1.0, 3.0)
        cv.poly(np.stack([c[0] + R * np.cos(np.linspace(0, 2 * np.pi, 60)), c[1] + R * np.sin(np.linspace(0, 2 * np.pi, 60))], 1), ctx.ink, 1, k, closed=True, dash=(6, 4))
        b = c + np.array([R * 1.3, -R * 1.1])
        r = max(8, hand.cap * 0.9)
        cv.line(c + (R * 0.7, -R * 0.7), b - (r * 0.7, -r * 0.7), ctx.ink, 1, k)
        cv.circle(b, r, ctx.ink, 1, k)
        cv.line(b - (r, 0), b + (r, 0), ctx.ink, 1, k)
        text(cv, str(int(rng.integers(1, 12))), b + (0, -r * 0.45), r * 0.55, hand, k=k)
        text(cv, f"A-{int(rng.integers(300, 700))}", b + (0, r * 0.45), r * 0.4, hand, k=k)


def slab_edge(ctx):
    pl, rng, cv, t = ctx.pl, ctx.rng, ctx.cv, ctx.t
    k = K["overhead dashed"]
    d = max(3, t.s * 0.08)
    g = pl.P.buffer(rng.uniform(0.15, 0.6), join_style="mitre")
    cv.gstroke(g, ctx.ink, 1, t, k, dash=(d * 0.4, d * 0.6) if rng.random() < 0.6 else (d * 2, d))
    for room in pl.rooms:                             # bulkheads
        if rng.random() < 0.15:
            b = room.buffer(-rng.uniform(0.3, 0.8), join_style="mitre")
            if not b.is_empty:
                cv.gstroke(b, ctx.ink, 1, t, k, dash=(d * 2, d))


def layers(ctx, density=1.0):
    """Everything a production sheet piles on top of the walls. density ~1 for construction sheets."""
    pl, rng = ctx.pl, ctx.rng
    area = max(pl.P.area, 50)
    per = area / 100.0
    if rng.random() < 0.45 * density and ctx.st.get("ceiling") is None and ctx.st.get("room_tint") is None:
        zone_tints(ctx)
    if rng.random() < 0.8:
        slab_edge(ctx)
    keynotes(ctx, int(rng.uniform(0.6, 2.2) * per * density) + 3)
    level_marks(ctx, int(rng.uniform(0.3, 1.2) * per * density) + 1)
    if rng.random() < 0.7 * density:
        wall_symbols(ctx, int(rng.uniform(1, 4) * per * density) + 4)
    if rng.random() < 0.6 * density:
        inner_dims(ctx, int(rng.integers(1, 5)))
    if rng.random() < 0.5 * density:
        clouds(ctx, int(rng.integers(1, 4)))
    if rng.random() < 0.6 * density:
        detail_callouts(ctx, int(rng.integers(1, 5)))
    if rng.random() < 0.5 * density:
        section_cuts(ctx)
    if rng.random() < 0.5 * density:
        faces(ctx)
    if rng.random() < 0.5 * density:
        compartments(ctx)
    if rng.random() < 0.4 * density:
        tags(ctx)
    if rng.random() < 0.6 * density:
        clearances(ctx)
    if rng.random() < 0.5:
        site_boundary(ctx)
    if rng.random() < 0.6 * density:
        penetrations(ctx, int(rng.uniform(0.5, 2.0) * per) + 2)


def _solid(fn):
    """Joinery is drawn solid even when the loose furniture around it is dashed."""
    def w(ctx, floor):
        was = ctx.furn
        ctx.furn = False
        try:
            return fn(ctx, floor)
        finally:
            ctx.furn = was
    return w


wardrobe = _solid(wardrobe)
counter = _solid(counter)
bath_fixtures = _solid(bath_fixtures)


# ------------------------------------------------------------------ v3: read off production GA / RCP / fire sheets
def _tag(cv, p, rows, style, r, hand, col, k):
    """A tag at p: 'circle' (1-2 rows, divider), 'rrect' (rounded box, 2 rows), 'box2' (small number over a code),
    'capsule' (one row in a stadium)."""
    rows = [str(x) for x in rows]
    w = max(len(x) for x in rows) * r * 0.62 + r * 0.8
    if style == "circle":
        R = min(max(r, w * 0.5), r * 1.7) if len(rows) > 1 else r
        cv.circle(p, R, col, 1, k)
        if len(rows) > 1:
            cv.line(p - (R, 0), p + (R, 0), col, 1, k)
            text(cv, rows[0], p - (0, R * 0.42), r * 0.42, hand, col=col, k=k)
            text(cv, rows[1], p + (0, R * 0.42), r * 0.42, hand, col=col, k=k)
        else:
            text(cv, rows[0], p, r * 0.6, hand, col=col, k=k)
        return
    h = r * (2.0 if len(rows) > 1 else 1.2)
    if style == "capsule":
        a = np.linspace(-np.pi / 2, np.pi / 2, 10)
        right = np.stack([p[0] + w / 2 - h / 2 + h / 2 * np.cos(a), p[1] + h / 2 * np.sin(a)], 1)
        left = np.stack([p[0] - w / 2 + h / 2 - h / 2 * np.cos(a), p[1] - h / 2 * np.sin(a)], 1)
        cv.fill([np.vstack([right, left])], (255, 255, 255), 0)
        cv.poly(np.vstack([right, left]), col, 1, k, closed=True)
        text(cv, rows[0], p, r * 0.6, hand, col=col, k=k)
        return
    box_ = np.array([p + (-w / 2, -h / 2), p + (w / 2, -h / 2), p + (w / 2, h / 2), p + (-w / 2, h / 2)])
    if style == "rrect":
        c = h * 0.2
        box_ = np.array([p + (-w / 2 + c, -h / 2), p + (w / 2 - c, -h / 2), p + (w / 2, -h / 2 + c), p + (w / 2, h / 2 - c),
                         p + (w / 2 - c, h / 2), p + (-w / 2 + c, h / 2), p + (-w / 2, h / 2 - c), p + (-w / 2, -h / 2 + c)])
    cv.fill([box_], (255, 255, 255), 0)
    cv.poly(box_, col, 1, k, closed=True)
    if len(rows) > 1:
        cv.line(p + (-w / 2, 0), p + (w / 2, 0), col, 1, k)
        text(cv, rows[0], p - (0, h * 0.25), r * (0.42 if style == "box2" else 0.5), hand, col=col, k=k)
        text(cv, rows[1], p + (0, h * 0.25), r * 0.5, hand, col=col, k=k)
    else:
        text(cv, rows[0], p, r * 0.6, hand, col=col, k=k)


def prod_tags(ctx):
    """Door, window and floor-finish tags in the styles production sheets use (one style per sheet)."""
    pl, rng, cv, t, hand = ctx.pl, ctx.rng, ctx.cv, ctx.t, ctx.hand
    k = K["symbol/tag/section"]
    r = max(6, hand.cap * 0.7)
    dstyle = str(rng.choice(["circle1", "circle2", "rrect", "rrect"]))
    wstyle = str(rng.choice(["box1", "box2"]))
    lvl = int(rng.integers(1, 20))
    keep = min(1.0, ctx.cx * 1.2)
    for i, o in enumerate(pl.openings):
        if rng.random() < (0.12 if o.kind != "window" else 0.45) or rng.random() > keep:
            continue
        c = o.piece.interpolate(0.5, normalized=True)
        q = np.asarray(o.piece.coords)
        d = q[-1] - q[0]
        d = d / max(np.hypot(*d), 1e-9)
        n = np.array([-d[1], d[0]]) * (1 if rng.random() < 0.5 else -1)
        p = t((c.x, c.y)) + n * (o.t * t.s / 2 + r * rng.uniform(1.6, 2.8))
        if o.kind == "window":
            rows = [f"W{(i % 40) + 1:02d}"] if wstyle == "box1" else [str(int(rng.integers(1, 9))), str(rng.choice(["SD", "AW", "FW"])) + f"{(i % 20) + 1:02d}"]
            _tag(cv, p, rows, "box2" if wstyle == "box2" else "rect", r * 0.9, hand, ctx.ink, k)
            if wstyle == "box2":
                cv.line(p - n * r, t((c.x, c.y)), ctx.ink, 1, k)
        elif dstyle == "circle1":
            _tag(cv, p, [f"D{(i % 40) + 1:02d}"], "circle", r, hand, ctx.ink, k)
        elif dstyle == "circle2":
            _tag(cv, p, [f"DR-{100 + i % 12}", f"A{lvl}{i % 9:02d}.{i % 7:02d}"], "circle", r, hand, ctx.ink, k)
        else:
            _tag(cv, p, [f"D{(i % 9) + 1:02d}", f"{lvl:02d}{(i // 6) % 30:02d}"], "rrect", r, hand, ctx.ink, k)
    if rng.random() < 0.6 * min(1.0, ctx.cx):                  # floor finish capsules
        for room, kd in zip(pl.rooms, getattr(pl, "room_kinds", [])):
            if rng.random() < 0.5:
                p = t(np.array(room.representative_point().coords[0])) + (0, hand.cap * 2.2)
                _tag(cv, p, [str(rng.choice(["FL-101", "FL-102", "FLT1", "CPT1", "TL-01", "VF-02"]))], "capsule", r, hand, ctx.ink, k)
        for b in pl.balconies:
            p = t(np.array(b.centroid.coords[0]))
            text(cv, str(rng.choice(["BALC.", "BALCONY", "balcony", "POS"])), p - (0, hand.cap), hand.cap * 0.8, hand, k=K["text"])
            _tag(cv, p + (0, hand.cap * 0.8), [str(rng.choice(["FLT1", "PAV-01", "TL-02"]))], "capsule", r, hand, ctx.ink, k)


def clearances(ctx):
    """Accessibility clearances: red or orange dashed 1540 x 2070 boxes with a diagonal or a cross, and CLEAR dims."""
    pl, rng, cv, t, hand = ctx.pl, ctx.rng, ctx.cv, ctx.t, ctx.hand
    col = (40, 40, 220) if rng.random() < 0.7 else (0, 140, 240)
    k = K["dimension"]
    doors = [o for o in pl.openings if o.kind == "door"]
    rng.shuffle(doors)
    d6 = max(4, t.s * 0.1)
    for o in doors[: int(rng.integers(2, max(4, len(doors) // 6 + 3)))]:
        q = np.asarray(o.piece.coords)
        d = q[-1] - q[0]
        L = np.hypot(*d)
        d = d / max(L, 1e-9)
        n = np.array([-d[1], d[0]]) * (1 if rng.random() < 0.5 else -1)
        c = (q[0] + q[-1]) / 2 + n * (o.t / 2 + 1.035 + 0.05)
        a, b = (0.77, 1.035) if rng.random() < 0.7 else (0.75, 0.75)
        box_ = np.array([c - d * a - n * b, c + d * a - n * b, c + d * a + n * b, c - d * a + n * b])
        cv.poly(t(box_), col, 1, k, closed=True, dash=(d6 * 1.5, d6))
        cv.line(t(box_[0]), t(box_[2]), col, 1, k, dash=(d6 * 1.5, d6))
        if rng.random() < 0.5:
            cv.line(t(box_[1]), t(box_[3]), col, 1, k, dash=(d6 * 1.5, d6))
        s = str(rng.choice(["1540 x 2070", "1540x2070 TURNING SPACE", "1550 CLEAR", "CIRCULATION SPACE"]))
        text(cv, s, t(c), max(6, hand.cap * 0.45), hand, col=col, angle=0 if abs(d[0]) > abs(d[1]) else 90, k=k)
    for _ in range(int(rng.integers(2, 10))):                  # clear-width dimensions across corridors and doors
        p = _rand_room_point(pl, rng)
        ln = LineString([p - (3, 0), p + (3, 0)]) if rng.random() < 0.5 else LineString([p - (0, 3), p + (0, 3)])
        free = ln.difference(pl.wall_all.buffer(0.01))
        segs = [g for g in _lines(free) if g.distance(Point(*p)) < 0.05 and 0.7 < g.length < 4.5]
        if not segs:
            continue
        g = np.asarray(segs[0].coords)
        a, b = t(g[0]), t(g[-1])
        cv.line(a, b, col, 1, k)
        _head(cv, a, b, max(3, hand.cap * 0.3), col, k, "arrow")
        _head(cv, b, a, max(3, hand.cap * 0.3), col, k, "arrow")
        text(cv, f"{int(segs[0].length * 1000 / 10) * 10}" + str(rng.choice(["", " CLEAR", " MIN."])), (a + b) / 2 - (0, hand.cap * 0.5), max(6, hand.cap * 0.5), hand, col=col,
             angle=0 if abs(a[0] - b[0]) > abs(a[1] - b[1]) else 90, k=k)


def site_boundary(ctx):
    """The title boundary round the building: a heavy red or black dash-dot polygon, with its bearing text."""
    pl, rng, cv, t, hand = ctx.pl, ctx.rng, ctx.cv, ctx.t, ctx.hand
    k = K["site object"]
    r = np.asarray(pl.P.minimum_rotated_rectangle.exterior.coords)[:4]
    c = r.mean(0)
    pts = c + (r - c) * rng.uniform(1.03, 1.2) + rng.normal(0, 0.8, (4, 2))
    col = (40, 40, 220) if rng.random() < 0.65 else ctx.ink
    d = max(6, t.s * 0.35)
    cv.poly(t(pts), col, int(rng.choice([1, 2, 3, 4])), k, closed=True, dash=(d * 3, d * 0.6, d * 0.4, d * 0.6))
    i = int(rng.integers(4))
    a, b = t(pts[i]), t(pts[(i + 1) % 4])
    ang = -math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))
    if abs(ang) > 90:
        ang += 180
    text(cv, str(rng.choice(["TITLE BOUNDARY", "BOUNDARY"])) + f" {rng.uniform(20, 90):.2f}", (a + b) / 2, hand.cap * 0.7, hand, col=col, angle=ang, k=k)


def penetrations(ctx, n):
    """Small coloured dots by the walls: downpipes, stacks, service penetrations (in pairs, with a code)."""
    pl, rng, cv, t, hand = ctx.pl, ctx.rng, ctx.cv, ctx.t, ctx.hand
    cols = [(230, 80, 20), (200, 0, 200), (0, 130, 250), (40, 160, 40)]
    r = max(2.0, t.s * 0.05)
    for _ in range(n):
        p = t(_rand_wall_point(pl, rng)) + rng.normal(0, r * 2, 2)
        for j in range(int(rng.integers(1, 4))):
            col = cols[int(rng.integers(len(cols)))]
            q = p + (j * r * 3, 0)
            cv.circle(q, r, col, 1, K["services symbol"], filled=rng.random() < 0.6)
            cv.circle(q, r, (0, 0, 0), 1, K["services symbol"])
        if rng.random() < 0.4:
            text(cv, str(rng.choice(["DP", "FW", "S", "V", "HWU"])), p - (r * 3, 0), max(5, hand.cap * 0.4), hand, k=K["services symbol"])


def rcp_layer(ctx):
    """Reflected ceiling plan: ceiling tags, downlights on a grid with EQ dimension strings, linear lights (thin long
    rectangles: a wall lookalike), access panels, small revision clouds."""
    pl, rng, cv, t, hand = ctx.pl, ctx.rng, ctx.cv, ctx.t, ctx.hand
    k = K["services symbol"]
    r = max(3.0, t.s * 0.07)
    red = (40, 40, 220)
    for room, kd in zip(pl.rooms, getattr(pl, "room_kinds", ["room"] * len(pl.rooms))):
        o, u, v, A, B = _frame(room)
        inner = room.buffer(-0.25)
        if inner.is_empty or A < 1.2:
            continue
        c0 = np.array(room.representative_point().coords[0])
        _tag(cv, t(c0), [str(rng.choice(["CL101", "CL102", "PBC1", "CH"])), str(int(rng.choice([2400, 2550, 2600, 2700])))], "rrect", max(6, hand.cap * 0.7), hand, ctx.ink, K["symbol/tag/section"])
        nx, ny = max(1, int(A / rng.uniform(1.2, 2.0))), max(1, int(B / rng.uniform(1.2, 2.0)))
        pts = []
        for i in range(nx):
            for j in range(ny):
                p = o + u * A * (i + 0.5) / nx + v * B * (j + 0.5) / ny
                if inner.contains(Point(*p)) and np.hypot(*(p - c0)) > 0.5:
                    pts.append(p)
        linear = kd in ("living", "bed", "corridor") and rng.random() < 0.5
        for p in pts:
            q = t(p)
            if linear and rng.random() < 0.5:
                L, w = rng.uniform(0.9, 1.5), 0.1
                box_ = np.array([p - u * L / 2 - v * w / 2, p + u * L / 2 - v * w / 2, p + u * L / 2 + v * w / 2, p - u * L / 2 + v * w / 2])
                cv.fill([t(box_)], (255, 255, 255), k)
                cv.poly(t(box_), ctx.ink, 1, k, closed=True)
                cv.line(t(p - u * L / 2), t(p + u * L / 2), ctx.ink, 1, k)
            else:
                cv.circle(q, r, ctx.ink, 1, k)
                cv.line(q - (r * 1.5, 0), q + (r * 1.5, 0), ctx.ink, 1, k)
                cv.line(q - (0, r * 1.5), q + (0, r * 1.5), ctx.ink, 1, k)
                if rng.random() < 0.15:
                    cv.circle(q, r * 0.4, ctx.ink, 1, k, filled=True)
            if rng.random() < 0.04:                             # a small revision cloud round a fitting
                for a0 in np.linspace(0, 2 * np.pi, 9)[:-1]:
                    cv.arc(q + r * 3 * np.array([np.cos(a0), np.sin(a0)]), r * 1.4, math.degrees(a0) - 100, math.degrees(a0) + 100, red, 1, K["hand mark"])
        if len(pts) >= 2 and rng.random() < 0.5:                # an EQ / EQ dimension string through the fittings
            a, b = t(pts[0]), t(pts[-1])
            cv.line(a, b, ctx.ink, 1, K["dimension"], dash=(8, 4))
            text(cv, "EQ", (a + b) / 2 + (0, -hand.cap * 0.5), max(6, hand.cap * 0.5), hand, k=K["dimension"])
        if kd in ("bath", "ens", "ldry") and rng.random() < 0.5:   # access panel
            p = t(c0) + (hand.cap * 2, hand.cap * 2)
            s = max(5, t.s * 0.25)
            cv.poly(np.array([p, p + (s, 0), p + (s, s), p + (0, s)]), ctx.ink, 1, k, closed=True, dash=(4, 3))
            cv.line(p, p + (s, s), ctx.ink, 1, k)
            text(cv, "AP", p + (s * 1.5, s * 0.5), max(5, hand.cap * 0.45), hand, k=k)


def legend_block(cv, rng, hand, x0, y0, w, h):
    """A legend column: swatches (line types, hatch boxes, wall types, symbols) with their names."""
    k = K["frame/table/title"]
    from render import Pat, dashed
    ink = hand.ink
    cap = max(6, hand.cap * 0.5)
    text(cv, str(rng.choice(["LEGEND", "LEGEND:", "WALL TYPES", "ABBREVIATIONS", "FIRE RESISTANCE LEVELS"])), (x0 + w * 0.3, y0 + cap), cap * 1.2, hand, k=k, bold=True)
    y = y0 + cap * 3
    names = ["FIRE WALL FRL 90/90/90", "ACOUSTIC WALL", "CONCRETE WALL", "MASONRY WALL", "STUD PARTITION", "GLAZED PARTITION", "FLOOR WASTE", "DOWNPIPE",
             "SMOKE DETECTOR", "TILE FINISH", "CARPET", "TIMBER FLOOR", "SET DOWN", "EXIT SIGN", "FIRE HOSE REEL", "BALUSTRADE", "PRIVACY SCREEN", "TITLE BOUNDARY",
             "CEILING HEIGHT", "ACCESS PANEL", "BULKHEAD", "LINE OF SLAB OVER", "HYDRAULIC RISER", "WATERPROOF MEMBRANE"]
    cols = [ink, (40, 40, 220), (220, 120, 20), (150, 30, 120), (60, 170, 60), (0, 140, 240)]
    while y < y0 + h - cap * 2:
        sw = w * 0.22
        q = rng.integers(4)
        col = cols[int(rng.integers(len(cols)))]
        if q == 0:                                             # a line type
            for seg in dashed(np.array([[x0, y], [x0 + sw, y]], float), (8, 3, 2, 3) if rng.random() < 0.5 else (6, 4)):
                cv.poly(seg, col, int(rng.choice([1, 2, 3])), k)
        elif q == 1:                                           # a wall sample: looks like a piece of wall, is not one
            box_ = np.array([[x0, y - cap * 0.6], [x0 + sw, y - cap * 0.6], [x0 + sw, y + cap * 0.6], [x0, y + cap * 0.6]], float)
            mode = rng.integers(3)
            if mode == 0:
                cv.fill([box_], col, k)
            else:
                tile = Pat("lines" if mode == 1 else "concrete", 4, 1, 80, 45, rng)(int(cap * 1.2) + 1, int(sw) + 1, int(x0), int(y))
                yy, xx = int(y - cap * 0.6), int(x0)
                sub = cv.img[yy:yy + tile.shape[0], xx:xx + tile.shape[1]]
                if sub.shape[:2] == tile.shape:
                    sub[:] = np.minimum(sub, tile[..., None])
                    cv.kind[yy:yy + tile.shape[0], xx:xx + tile.shape[1]][tile < 250] = k
            cv.poly(box_, ink, 1, k, closed=True)
        elif q == 2:                                           # a symbol
            cv.circle(np.array([x0 + sw * 0.5, y]), cap * 0.55, col, 1, k)
            cv.line((x0 + sw * 0.5 - cap * 0.8, y), (x0 + sw * 0.5 + cap * 0.8, y), col, 1, k)
        else:                                                  # an abbreviation
            text(cv, str(rng.choice(["FW", "DP", "FHR", "AP", "CH", "SSL", "FFL", "HYD", "ELEC", "RWO", "TW"])), (x0 + sw * 0.5, y), cap * 0.8, hand, k=k)
        nm = names[int(rng.integers(len(names)))]
        text(cv, nm, (x0 + sw + cap + len(nm) * cap * 0.31, y), cap * 0.75, hand, k=k)
        y += cap * rng.uniform(1.9, 2.6)


def sheet_extras(cv, rng, hand, content, strip_x):
    """Legend columns, a general-notes table and a street name, placed only where the sheet is still empty."""
    H, W = cv.H, cv.W
    cx0, cy0, cx1, cy1 = content

    def free(x0, y0, x1, y1):
        x0, y0, x1, y1 = int(max(x0, 0)), int(max(y0, 0)), int(min(x1, W)), int(min(y1, H))
        if x1 - x0 < 60 or y1 - y0 < 60:
            return False
        return not cv.kind[y0:y1, x0:x1].any() and not cv.lab[y0:y1, x0:x1].any()
    lw = int(W * rng.uniform(0.07, 0.11))
    for (x0, y0, x1, y1) in [(strip_x - lw - 20, 50, strip_x - 20, int(H * rng.uniform(0.4, 0.8))), (50, int(H * 0.55), 50 + lw, H - 60), (50, 50, 50 + lw, int(H * 0.4))]:
        if rng.random() < 0.6 and free(x0, y0, x1, y1):
            legend_block(cv, rng, hand, x0 + 8, y0 + 8, x1 - x0 - 16, y1 - y0 - 16)
    if rng.random() < 0.5:                                     # notes table, top left
        tw, th = int(W * rng.uniform(0.1, 0.2)), int(H * rng.uniform(0.04, 0.1))
        x0, y0 = 45, 45
        if free(x0, y0, x0 + tw, y0 + th):
            k = K["frame/table/title"]
            rows, cols_ = int(rng.integers(3, 8)), int(rng.integers(2, 5))
            cv.poly(np.array([[x0, y0], [x0 + tw, y0], [x0 + tw, y0 + th], [x0, y0 + th]], float), hand.ink, 1, k, closed=True)
            for i in range(1, rows):
                cv.line((x0, y0 + th * i / rows), (x0 + tw, y0 + th * i / rows), hand.ink, 1, k)
            for j in range(1, cols_):
                cv.line((x0 + tw * j / cols_, y0), (x0 + tw * j / cols_, y0 + th), hand.ink, 1, k)
            for i in range(rows):
                for j in range(cols_):
                    if rng.random() < 0.7:
                        text(cv, str(rng.choice(["Regulated Design Record", "Rev", "Date", "Description", "DP Full Name", "Reg No", "01", "02", "ISSUE", "14.03.24", "CC ISSUE"])),
                             (x0 + tw * (j + 0.5) / cols_, y0 + th * (i + 0.5) / rows), max(5, th / rows * 0.4), hand, k=k)
    if rng.random() < 0.3:                                     # street name in spaced capitals
        nm = "   ".join(" ".join(w_) for w_ in str(rng.choice(["VISTA STREET", "OCEAN PARADE", "MYAHGAH ROAD", "STATION LANE", "PARK AVENUE", "HIGH STREET"])).split())
        y = cy0 - hand.cap * 3 if rng.random() < 0.5 else cy1 + hand.cap * 3
        if 40 < y < H - 40:
            text(cv, nm, ((cx0 + cx1) / 2, y), hand.cap * rng.uniform(1.2, 2.0), hand, col=(90, 90, 90), k=K["text"])
