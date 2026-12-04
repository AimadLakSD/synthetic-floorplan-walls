"""The geometry of one floor plan, in metres: walls, openings, columns, glazing, railings, rooms. Nothing is drawn here.

    make_plan(rng, kind=None, footprint=None) -> Plan

A plan is built the way a designer would draw it:
  1. a footprint: one box or an L, T, U, Z of boxes, then decorated (bay, half-round apse, curved facade, chamfered
     corner, round corner tower, entrance recess, angled wing);
  2. the exterior wall: the band between the footprint and its inward offset (mitred, so corners stay sharp);
  3. rooms: each part of the inside split again and again (binary space partition) along its own axes; a split is
     sometimes a curved wall (circle) or a diagonal wall across a corner, sometimes left open (open plan);
     multi-unit buildings get thicker party walls first, offices a corridor;
  4. openings: doors on interior walls, windows and entrance doors on the exterior wall (straight or curved runs),
     kept away from corners and junctions;
  5. extras: columns (free or in the wall), curtain-wall runs, balconies with railings, garden walls, shafts,
     walls to be demolished.
Every element keeps its class, so the label map can follow any benchmark's convention (see render.CLASSES).
Does not check: that the plan is a good plan (rooms reachable, sensible kitchen) -- the review does.
"""
import math

import numpy as np
from shapely import affinity, ops
from shapely.geometry import LineString, MultiLineString, Point, Polygon, box
from shapely.ops import unary_union

KINDS = {          # share, area m2, exterior wall m, partition m, room size m2
    "apartment": (0.40, (32, 120), (0.20, 0.45), (0.07, 0.15), (6, 18)),
    "house":     (0.30, (70, 210), (0.28, 0.55), (0.08, 0.16), (7, 22)),
    "office":    (0.15, (160, 750), (0.22, 0.40), (0.08, 0.15), (10, 45)),
    "multiunit": (0.15, (160, 520), (0.25, 0.45), (0.07, 0.14), (6, 16)),
    "carpark":   (0.00, (1200, 4200), (0.25, 0.40), (0.15, 0.25), (1e9, 1e9)),   # only on construction sheets (page.py)
}


def _snap(v, q=0.05):
    return round(v / q) * q


def _polys(g):
    if g is None or g.is_empty:
        return []
    if g.geom_type == "Polygon":
        return [g]
    return [p for p in getattr(g, "geoms", []) if p.geom_type == "Polygon"]


def _lines(g):
    if g is None or g.is_empty:
        return []
    if g.geom_type == "LineString":
        return [g]
    if g.geom_type in ("MultiLineString", "GeometryCollection"):
        out = []
        for p in g.geoms:
            out += _lines(p)
        return out
    return []


def _largest(g):
    ps = _polys(g)
    return max(ps, key=lambda p: p.area) if ps else None


def _thin(p):
    """Smallest side of the piece's minimum rotated rectangle."""
    r = p.minimum_rotated_rectangle
    c = np.asarray(r.exterior.coords)[:4]
    s = [np.hypot(*(c[i] - c[(i + 1) % 4])) for i in range(2)]
    return min(s)


# ---------------------------------------------------------------- footprint
def _base(rng, area):
    asp = rng.uniform(1.0, 2.1)
    W, H = _snap(math.sqrt(area * asp), 0.1), _snap(math.sqrt(area / asp), 0.1)
    kind = rng.choice(["rect", "L", "T", "U", "Z", "plus"], p=[0.34, 0.26, 0.12, 0.10, 0.12, 0.06])
    a, b, c = rng.uniform(0.45, 0.72), rng.uniform(0.32, 0.6), rng.uniform(0.15, 0.45)
    if kind == "rect":
        parts = [box(0, 0, W, H)]
    elif kind == "L":
        parts = [box(0, 0, W, H * a), box(0, 0, W * b, H)]
    elif kind == "T":
        parts = [box(0, 0, W, H * a), box(W * c, 0, W * min(c + b, 1), H)]
    elif kind == "U":
        parts = [box(0, 0, W, H * a), box(0, 0, W * b * 0.7, H), box(W * (1 - b * 0.7), 0, W, H)]
    elif kind == "Z":
        parts = [box(0, 0, W * 0.62, H * 0.56), box(W * 0.38, H * 0.44, W, H)]
    else:
        parts = [box(0, H * 0.3, W, H * 0.7), box(W * 0.3, 0, W * 0.7, H)]
    g = unary_union([affinity.scale(p, 1, 1) for p in parts])
    if rng.random() < 0.5:
        g = affinity.scale(g, -1, 1, origin=(W / 2, H / 2))
    if rng.random() < 0.5:
        g = affinity.scale(g, 1, -1, origin=(W / 2, H / 2))
    return g, kind


def _edges(poly, least):
    c = np.asarray(poly.exterior.coords)
    out = []
    for i in range(len(c) - 1):
        a, b = c[i], c[i + 1]
        L = float(np.hypot(*(b - a)))
        if L >= least:
            out.append((a, b, L))
    return out


def _outward(poly, a, b):
    u = (b - a) / max(np.hypot(*(b - a)), 1e-9)
    n = np.array([u[1], -u[0]])
    m = (a + b) / 2
    if poly.contains(Point(*(m + n * 0.05))):
        n = -n
    return u, n


def _decorate(rng, g, kind, notes):
    """Bays, apses, curved facades, chamfers, round towers, recesses, angled wing. -> (footprint, wing or None)"""
    wing = None
    p = _largest(g)
    for name, prob in (("bay", 0.16), ("box_bump", 0.12), ("apse", 0.07), ("curve", 0.07), ("recess", 0.15),
                       ("chamfer", 0.12), ("tower", 0.05), ("wing", 0.10 if kind != "multiunit" else 0.05)):
        if rng.random() >= prob:
            continue
        p = _largest(g)
        ed = _edges(p, 3.0)
        if not ed:
            continue
        a, b, L = ed[int(rng.integers(len(ed)))]
        u, n = _outward(p, a, b)
        try:
            if name == "bay":
                w = min(rng.uniform(1.8, 3.8), L * 0.7)
                d = rng.uniform(0.6, 1.3)
                s = rng.uniform(0.15, 0.85 - w / L) * L if L > w / 0.7 else (L - w) / 2
                p0, p1 = a + u * s, a + u * (s + w)
                k = d * rng.choice([1.0, 0.58, 1.73])       # 45, 60 or 30 degree sides
                k = min(k, w * 0.45)
                shp = Polygon([p0 - n * 0.01, p1 - n * 0.01, p1 + n * d - u * k, p0 + n * d + u * k])
                g = g.union(shp)
            elif name == "box_bump":
                w = min(rng.uniform(1.5, 4.5), L * 0.8)
                d = rng.uniform(0.6, 2.0)
                s = rng.uniform(0.05, 0.95 - w / L) * L if L > w / 0.9 else (L - w) / 2
                p0, p1 = a + u * s, a + u * (s + w)
                g = g.union(Polygon([p0 - n * 0.01, p1 - n * 0.01, p1 + n * d, p0 + n * d]))
            elif name == "apse":
                r = min(rng.uniform(1.0, 2.6), L * 0.4)
                m = a + u * rng.uniform(r + 0.2, L - r - 0.2) if L > 2 * r + 0.4 else (a + b) / 2
                off = rng.uniform(-0.4, 0.2) * r
                g = g.union(Point(*(m + n * off)).buffer(r, quad_segs=24))
            elif name == "curve":
                h = rng.uniform(0.4, min(2.2, L * 0.18))
                R = (L * L / 4 + h * h) / (2 * h)
                m = (a + b) / 2
                circ = Point(*(m + n * (h - R))).buffer(R, quad_segs=64)
                if rng.random() < 0.75:                         # the circular segment over the chord a-b only
                    strip = Polygon([a - n * 0.01, b - n * 0.01, b + n * (h + 0.2), a + n * (h + 0.2)])
                    g = g.union(circ.intersection(strip))
                else:                                           # concave facade
                    cc = Point(*(m - n * (h - R))).buffer(R, quad_segs=64)
                    strip = Polygon([a + n * 0.01, b + n * 0.01, b - n * (h + 0.2), a - n * (h + 0.2)])
                    g = g.difference(cc.intersection(strip))
            elif name == "recess":
                w = min(rng.uniform(1.4, 3.2), L * 0.5)
                d = rng.uniform(0.8, 1.8)
                s = rng.uniform(0.1, 0.9 - w / L) * L if L > w / 0.8 else (L - w) / 2
                p0, p1 = a + u * s, a + u * (s + w)
                g = g.difference(Polygon([p0 + n * 0.5, p1 + n * 0.5, p1 - n * d, p0 - n * d]))
            elif name == "chamfer":
                c = rng.uniform(0.9, 2.6)
                v = b
                c2 = _next_dir(p, b)
                if c2 is None:
                    continue
                g = g.difference(Polygon([v - u * c, v + c2 * c, v + (c2 - u) * 3]))
            elif name == "tower":
                r = rng.uniform(1.2, 2.6)
                g = g.union(Point(*b).buffer(r, quad_segs=32))
            elif name == "wing" and wing is None:
                w = rng.uniform(3.5, 7.0)
                l = rng.uniform(5.0, 11.0)
                ang = float(rng.choice([1, -1]) * rng.uniform(20, 60))
                base_dir = math.degrees(math.atan2(n[1], n[0])) - 90
                rect = box(-w / 2, -1.5, w / 2, l)
                rect = affinity.rotate(rect, base_dir + ang, origin=(0, 0))
                rect = affinity.translate(rect, *(b - u * w * 0.3))
                wing = (rect, base_dir + ang + 90)
                g = g.union(rect)
            notes.append(name)
        except Exception:
            continue
    p = _largest(g.buffer(0))
    p = p.simplify(0.01)
    return p, wing


def _bbox_pad(p, d):
    x0, y0, x1, y1 = p.bounds
    return x0 - d, y0 - d, x1 + d, y1 + d


def _next_dir(p, v):
    c = np.asarray(p.exterior.coords)[:-1]
    i = int(np.argmin(np.hypot(*(c - v).T)))
    nxt = c[(i + 1) % len(c)]
    d = nxt - c[i]
    L = np.hypot(*d)
    return d / L if L > 1e-6 else None


# ---------------------------------------------------------------- rooms
class Wall:
    def __init__(self, line, t, cls, kind="int"):
        self.line, self.t, self.cls, self.kind = line, t, cls, kind
        self.demolished = False


def _split_region(rng, region, angle, target, min_side, t_int, walls, rooms, party=None, corridor=False):
    """Binary space partition of one region in its own frame (angle in degrees)."""
    if region is None or region.is_empty:
        return
    o = region.centroid
    work = [(affinity.rotate(region, -angle, origin=o), 0)]
    first = True
    while work:
        r, depth = work.pop()
        lim = target * rng.uniform(0.6, 1.5)
        if r.area < lim or depth > 9 or (r.area < 2.2 * lim and rng.random() < 0.25):
            rooms.append(affinity.rotate(r, angle, origin=o))
            continue
        x0, y0, x1, y1 = r.bounds
        w, h = x1 - x0, y1 - y0
        done = False
        for _ in range(6):
            vertical = w > h * rng.uniform(0.75, 1.3)
            if corridor and first and depth == 0:
                vertical = not (w > h)
            lo, hi = (x0, x1) if vertical else (y0, y1)
            f = rng.uniform(0.28, 0.72) if rng.random() < 0.8 else rng.uniform(0.12, 0.3) * rng.choice([1, -1]) % 1
            pos = _snap(lo + f * (hi - lo), 0.05)
            kind = "straight"
            q = rng.random()
            if q < 0.045 and r.area > 12:
                kind = "curved"
            elif q < 0.085 and r.area > 10:
                kind = "diagonal"
            if kind == "straight":
                cut = LineString([(pos, y0 - 1), (pos, y1 + 1)]) if vertical else LineString([(x0 - 1, pos), (x1 + 1, pos)])
                pieces = [p for p in _polys(ops.split(r, cut)) if p.area > 0.3]
                wline = cut.intersection(r)
            elif kind == "curved":
                R = rng.uniform(1.2, 1.0 * max(w, h))
                cx = rng.choice([x0, x1]) + rng.uniform(-0.3, 0.3) * w
                cy = rng.choice([y0, y1]) + rng.uniform(-0.3, 0.3) * h
                circ = Point(cx, cy).buffer(R, quad_segs=48)
                pieces = [p for p in _polys(r.intersection(circ)) + _polys(r.difference(circ)) if p.area > 0.3]
                wline = circ.exterior.intersection(r)
            else:
                ax, ay = rng.uniform(0.25, 0.6) * w, rng.uniform(0.25, 0.6) * h
                cx, cy = rng.choice([x0, x1]), rng.choice([y0, y1])
                sx, sy = (1 if cx == x0 else -1), (1 if cy == y0 else -1)
                p0, p1 = (cx + sx * ax, cy), (cx, cy + sy * ay)
                d = np.subtract(p1, p0)
                cut = LineString([np.subtract(p0, d * 3), np.add(p1, d * 3)])
                pieces = [p for p in _polys(ops.split(r, cut)) if p.area > 0.3]
                wline = cut.intersection(r)
            if len(pieces) < 2 or any(_thin(p) < min_side for p in pieces):
                continue
            lines = _lines(wline)
            if not lines:
                continue
            wcls = "int"
            t = t_int
            if party is not None and first:
                wcls, t = "party", party
            elif corridor and first:
                wcls = "bearing"
                t = max(t_int, rng.uniform(0.15, 0.25))
            elif rng.random() < 0.18:
                wcls, t = "bearing", max(t_int * 1.4, rng.uniform(0.15, 0.24))
            open_plan = wcls == "int" and rng.random() < 0.10
            for ln in lines:
                if ln.length < 0.3:
                    continue
                if open_plan:
                    continue
                if kind == "straight" and rng.random() < 0.08 and ln.length > 3:
                    keep = rng.uniform(0.35, 0.7)                       # a stub wall: partly open
                    ln = ops.substring(ln, 0, ln.length * keep) if rng.random() < 0.5 else ops.substring(ln, ln.length * (1 - keep), ln.length)
                walls.append(Wall(affinity.rotate(ln, angle, origin=o), t, wcls, kind))
            if corridor and first and kind == "straight":
                # the corridor: a second cut parallel to the first, the strip between is not split again
                cw = rng.uniform(1.4, 2.4)
                cut2 = affinity.translate(cut, cw if vertical else 0, 0 if vertical else cw)
                pp = []
                for p in pieces:
                    sp = [q for q in _polys(ops.split(p, cut2)) if q.area > 0.3]
                    if len(sp) == 2:
                        for ln in _lines(cut2.intersection(p)):
                            walls.append(Wall(affinity.rotate(ln, angle, origin=o), t, "bearing", "straight"))
                        strip = min(sp, key=lambda q: _thin(q))
                        rooms.append(affinity.rotate(strip, angle, origin=o))
                        pp += [q for q in sp if q is not strip]
                    else:
                        pp.append(p)
                pieces = pp
            work += [(p, depth + 1) for p in pieces]
            first = False
            done = True
            break
        if not done:
            rooms.append(affinity.rotate(r, angle, origin=o))


# ---------------------------------------------------------------- openings
def _turn_points(line, deg=22.0):
    c = np.asarray(line.coords)
    out = []
    for i in range(1, len(c) - 1):
        d0, d1 = c[i] - c[i - 1], c[i + 1] - c[i]
        a = math.degrees(abs(math.atan2(d0[0] * d1[1] - d0[1] * d1[0], float(np.dot(d0, d1)))))
        if a > deg:
            out.append(line.project(Point(*c[i])))
    if line.is_ring or np.allclose(c[0], c[-1]):
        d0, d1 = c[-1] - c[-2], c[1] - c[0]
        a = math.degrees(abs(math.atan2(d0[0] * d1[1] - d0[1] * d1[0], float(np.dot(d0, d1)))))
        if a > deg:
            out += [0.0, line.length]
    return sorted(out)


def _free(s0, s1, blocked):
    return all(s1 <= a or s0 >= b for a, b in blocked)


def _straight(line, s0, s1):
    seg = ops.substring(line, s0, s1)
    return abs(seg.length - Point(seg.coords[0]).distance(Point(seg.coords[-1]))) < 0.01


class Opening:
    def __init__(self, kind, piece, t, host):
        self.kind, self.piece, self.t, self.host = kind, piece, t, host     # kind: door, window, double, sliding, passage
        self.poly = None
        self.flip = False           # hinge at the other end
        self.side = 1               # swing to the left (+1) or right (-1) of the piece direction
        self.entry = False


# ---------------------------------------------------------------- the plan
class Plan:
    pass


def make_plan(rng, kind=None, footprint=None, t_ext=None, t_int=None):
    pl = Plan()
    if kind is None:
        names = list(KINDS)
        kind = names[int(rng.choice(len(names), p=[KINDS[k][0] for k in names]))]
    _, area_r, ext_r, int_r, room_r = KINDS[kind]
    pl.kind = kind
    pl.notes = []
    if footprint is None:
        g, shape = _base(rng, rng.uniform(*area_r))
        pl.notes.append(shape)
        P, wing = _decorate(rng, g, kind, pl.notes)
    else:
        P, wing = footprint
    pl.footprint_src = (P, wing)
    t_ext = t_ext if t_ext is not None else _snap(rng.uniform(*ext_r), 0.01)
    t_int = t_int if t_int is not None else _snap(rng.uniform(*int_r), 0.01)
    pl.t_ext, pl.t_int = t_ext, t_int
    P = P.buffer(0)
    inner = _largest(P.buffer(-t_ext, join_style="mitre", mitre_limit=6.0))
    if inner is None or inner.area < 8:
        raise ValueError("footprint too small for its walls")
    pl.P, pl.inner = P, inner
    walls, rooms = [], []
    target = rng.uniform(*room_r)
    min_side = 1.0 if kind != "office" else 1.4
    party = _snap(rng.uniform(0.2, 0.35), 0.01) if kind == "multiunit" else None
    corridor = kind == "office" and rng.random() < 0.7 or (kind == "multiunit" and rng.random() < 0.4)
    pl.carpark = kind == "carpark"
    if pl.carpark:
        x0, y0, x1, y1 = inner.bounds
        cores = []
        for _ in range(int(rng.integers(1, 4))):
            w_, h_ = rng.uniform(4.5, 8.5), rng.uniform(4.0, 7.5)
            for _try in range(10):
                cx, cy = rng.uniform(x0 + w_ / 2 + 0.5, x1 - w_ / 2 - 0.5), rng.uniform(y0 + h_ / 2 + 0.5, y1 - h_ / 2 - 0.5)
                c = box(cx - w_ / 2, cy - h_ / 2, cx + w_ / 2, cy + h_ / 2)
                if inner.buffer(-0.3).contains(c) and not any(c.buffer(3).intersects(q) for q in cores):
                    cores.append(c)
                    break
        tc = _snap(rng.uniform(0.2, 0.3), 0.01)
        for c in cores:
            q = np.asarray(c.exterior.coords)
            for i in range(4):
                walls.append(Wall(LineString([q[i], q[i + 1]]), tc, "bearing", "core"))
            cx0, cy0, cx1, cy1 = c.bounds
            xm = cx0 + (cx1 - cx0) * rng.uniform(0.4, 0.6)
            walls.append(Wall(LineString([(xm, cy0), (xm, cy1)]), tc, "bearing", "core"))
            rooms += [box(cx0, cy0, xm, cy1), box(xm, cy0, cx1, cy1)]
        pl.cores = cores
        rooms.append(inner.difference(unary_union(cores)) if cores else inner)
    elif wing is not None:
        wr, wang = wing
        rest = inner.difference(wr)
        wreg = inner.intersection(wr).difference(rest.buffer(0.001))
        main = _largest(rest)
        _split_region(rng, main, 0.0, target, min_side, t_int, walls, rooms, party, corridor)
        for q in _polys(wreg):
            if q.area > 2:
                _split_region(rng, q, wang, target, min_side, t_int, walls, rooms)
        seam = [ln for ln in _lines(main.boundary.intersection(wr.boundary.buffer(0.02)).intersection(inner)) if ln.length > 0.5] if main is not None else []
        if rng.random() < 0.8:
            shared = main.intersection(wr) if main is not None else None
            for ln in _lines(wr.exterior.intersection(inner)):
                if ln.length > 0.6 and main is not None and main.buffer(0.05).contains(ln):
                    walls.append(Wall(ln, t_int if rng.random() < 0.5 else max(t_int, 0.18), "int", "angled"))
        _ = seam
    else:
        _split_region(rng, inner, 0.0, target, min_side, t_int, walls, rooms, party, corridor)
    if not pl.carpark:
        pl.cores = []
    pl.rooms = rooms
    return finish(pl, rng, walls, rooms)


def finish(pl, rng, walls, rooms):
    """Everything after the rooms: wall bodies, demolition, openings, columns, shafts, balconies. Shared by
    make_plan and building.make_building."""
    P, inner, t_ext, t_int, kind = pl.P, pl.inner, pl.t_ext, pl.t_int, pl.kind
    pl.rooms = rooms
    # partition bodies: extend a little at both ends so they meet the walls they stop at
    bodies = []
    for w in walls:
        ln = w.line
        if ln.length < 0.2:
            continue
        c = np.asarray(ln.coords)
        if len(c) == 2:
            d = (c[1] - c[0]) / max(np.hypot(*(c[1] - c[0])), 1e-9)
            ln = LineString([c[0] - d * 0.03, c[1] + d * 0.03])
            w.line = ln
        bodies.append(ln.buffer(w.t / 2, cap_style="flat", join_style="mitre"))
    ext_band = P.difference(inner)
    walls = [w for w in walls if w.line.length >= 0.2]
    pl.walls = walls
    # demolition: one or two partitions to be removed (drawn dashed, not a wall any more)
    if rng.random() < 0.07:
        for w in rng.permutation(len(walls))[: int(rng.integers(1, 3))]:
            if walls[w].cls == "int":
                walls[w].demolished = True
    live = [w.line.buffer(w.t / 2, cap_style="flat", join_style="mitre") for w in walls if not w.demolished]
    pl.ext_band = ext_band
    pl.int_body = unary_union(live).intersection(inner) if live else Polygon()
    pl.demolished = unary_union([w.line.buffer(w.t / 2, cap_style="flat") for w in walls if w.demolished]).intersection(inner) if any(w.demolished for w in walls) else Polygon()
    wall_all = unary_union([ext_band, pl.int_body])
    pl.wall_all = wall_all
    # ---------------- openings
    ops_ = []
    ring = P.buffer(-t_ext / 2, join_style="mitre", mitre_limit=6.0)
    ring = _largest(ring)
    ring_line = LineString(ring.exterior.coords) if ring is not None else None
    juncs = []
    for w in walls:
        if w.demolished:
            continue
        for e in (w.line.coords[0], w.line.coords[-1]):
            juncs.append((Point(e), w.t))
    if ring_line is not None:
        L = ring_line.length
        blocked = [(s - t_ext - 0.25, s + t_ext + 0.25) for s in _turn_points(ring_line)]
        for pnt, t in juncs:
            if pnt.distance(ring_line) < t_ext:
                s = ring_line.project(pnt)
                blocked.append((s - t / 2 - 0.3, s + t / 2 + 0.3))
        n_entry = 1 if kind in ("apartment", "house") else int(rng.integers(1, 4))
        s = rng.uniform(0, 2.0)
        if pl.carpark:                        # a basement: no windows, one or two driveway openings
            s = L
            for _ in range(int(rng.integers(1, 3))):
                w = rng.uniform(5.5, 7.5)
                s0 = rng.uniform(0, L - w)
                if _free(s0, s0 + w, blocked) and _straight(ring_line, s0, s0 + w):
                    ops_.append(Opening("passage", ops.substring(ring_line, s0, s0 + w), t_ext, "ext"))
                    blocked.append((s0 - 1, s0 + w + 1))
        win_w = rng.uniform(0.8, 1.8)
        while s < L - 0.5:
            if rng.random() < 0.18:
                w = rng.uniform(0.9, 1.1)
                kd = "door"
            elif rng.random() < 0.08:
                w = rng.uniform(1.6, 3.2)
                kd = "window"
            else:
                w = float(np.clip(win_w * rng.uniform(0.6, 1.4), 0.5, 2.6))
                kd = "window"
            if _free(s, s + w, blocked) and s + w < L:
                straight = _straight(ring_line, s, s + w)
                if kd == "door" and not straight:
                    kd = "window"
                o = Opening(kd, ops.substring(ring_line, s, s + w), t_ext, "ext")
                if kd == "door" and n_entry > 0:
                    o.entry = True
                    n_entry -= 1
                elif kd == "door" and rng.random() < 0.5:
                    o.kind = "door"           # balcony / terrace door
                o.side = -1 if rng.random() < 0.7 else 1
                ops_.append(o)
                blocked.append((s - 0.3, s + w + 0.3))
                s += w + rng.uniform(0.6, 3.5)
            else:
                s += 0.25
        # curtain walls: offices and some houses glaze whole straight runs
        pl.curtain = Polygon()
        if kind == "office" and rng.random() < 0.55 or kind == "house" and rng.random() < 0.08:
            c = np.asarray(ring_line.coords)
            cur = []
            for i in range(len(c) - 1):
                a, b = c[i], c[i + 1]
                Lr = float(np.hypot(*(b - a)))
                if Lr > 4 and rng.random() < 0.45:
                    u = (b - a) / Lr
                    seg = LineString([a + u * (t_ext + 0.15), b - u * (t_ext + 0.15)])
                    cur.append(seg.buffer(t_ext / 2 + 0.01, cap_style="flat").intersection(ext_band))
                    s0, s1 = ring_line.project(Point(*a)), ring_line.project(Point(*b))
                    ops_ = [o for o in ops_ if not (o.host == "ext" and s0 - 0.1 <= ring_line.project(Point(o.piece.coords[0])) <= s1 + 0.1)]
            if cur:
                pl.curtain = unary_union(cur)
    else:
        pl.curtain = Polygon()
    # interior doors
    for w in walls:
        if w.demolished:
            continue
        ln = w.line
        if ln.length < 1.1:
            continue
        others = [(ln.project(p), t) for p, t in juncs if p.distance(ln) < w.t and not (p.equals(Point(ln.coords[0])) or p.equals(Point(ln.coords[-1])))]
        blocked = [(-1, max(t_ext, 0.15) + 0.12), (ln.length - max(t_ext, 0.15) - 0.12, ln.length + 1)]
        blocked += [(s - t / 2 - 0.15, s + t / 2 + 0.15) for s, t in others]
        for o2 in walls:
            if o2 is w or o2.demolished:
                continue
            x = o2.line.intersection(ln)
            if not x.is_empty and x.geom_type == "Point":
                s = ln.project(x)
                blocked.append((s - o2.t / 2 - 0.15, s + o2.t / 2 + 0.15))
        if getattr(w, "nodoor", False):
            continue
        n_d = 1 if ln.length < 5 or w.kind == "corridor" else int(rng.integers(1, 3))
        for _ in range(n_d):
            if rng.random() > (1.0 if w.kind == "corridor" else 0.85 if w.cls != "party" else 0.25):
                continue
            q = rng.random()
            kd, wd = ("door", rng.uniform(0.7, 0.95))
            if q < 0.08:
                kd, wd = "double", rng.uniform(1.2, 1.8)
            elif q < 0.16:
                kd, wd = "sliding", rng.uniform(0.8, 1.6)
            elif q < 0.22:
                kd, wd = "passage", rng.uniform(0.8, 1.6)
            if w.kind == "corridor":
                kd, wd = "door", rng.uniform(0.85, 1.0)
            for _try in range(8):
                s = rng.uniform(0, max(ln.length - wd, 0.01)) if rng.random() < 0.5 else (blocked[0][1] + 0.02 if rng.random() < 0.5 else blocked[1][0] - wd - 0.02)
                if s >= 0 and s + wd <= ln.length and _free(s, s + wd, blocked) and _straight(ln, s, s + wd):
                    o = Opening(kd, ops.substring(ln, s, s + wd), w.t, "int")
                    o.flip = rng.random() < 0.5
                    o.side = 1 if rng.random() < 0.5 else -1
                    ops_.append(o)
                    blocked.append((s - 0.25, s + wd + 0.25))
                    break
    for o in ops_:
        poly = o.piece.buffer(o.t / 2 + 0.02, cap_style="flat", join_style="mitre").intersection(wall_all)
        o.poly = _largest(poly) if poly.geom_type != "Polygon" else poly
    pl.openings = [o for o in ops_ if o.poly is not None and not o.poly.is_empty]
    # ---------------- columns
    cols = []
    if kind in ("office", "carpark") or rng.random() < 0.12:
        sp = rng.uniform(5.0, 8.5) if kind != "carpark" else rng.uniform(7.6, 8.8)
        cs = rng.uniform(0.3, 0.6)
        round_ = rng.random() < 0.3
        x0, y0, x1, y1 = inner.bounds
        ox, oy = x0 + rng.uniform(0.5, sp), y0 + rng.uniform(0.5, sp)
        for xx in np.arange(ox, x1, sp):
            for yy in np.arange(oy, y1, sp):
                c = Point(xx, yy)
                shape = c.buffer(cs / 2, quad_segs=12) if round_ else box(xx - cs / 2, yy - cs / 2, xx + cs / 2, yy + cs / 2)
                if inner.buffer(-0.3).contains(shape) and not pl.int_body.buffer(0.1).intersects(shape):
                    cols.append(shape)
        # pilasters on the exterior wall
        if rng.random() < 0.5 and ring_line is not None:
            for s in np.arange(rng.uniform(1, sp), ring_line.length, sp):
                c = ring_line.interpolate(s)
                cols.append(box(c.x - cs / 2, c.y - cs / 2, c.x + cs / 2, c.y + cs / 2))
    if kind == "house" and rng.random() < 0.25:                   # porch posts
        ed = _edges(P, 3)
        if ed:
            a, b, L = ed[int(rng.integers(len(ed)))]
            u, n = _outward(P, a, b)
            d = rng.uniform(1.5, 2.8)
            for f in (0.15, 0.85):
                c = a + u * L * f + n * d
                cols.append(box(c[0] - 0.12, c[1] - 0.12, c[0] + 0.12, c[1] + 0.12))
            pl.porch = Polygon([a + u * L * 0.1, a + u * L * 0.9, a + u * L * 0.9 + n * (d + 0.2), a + u * L * 0.1 + n * (d + 0.2)])
    pl.columns = unary_union(cols) if cols else Polygon()
    # ---------------- shafts (filled blocks inside walls: chimney, duct) -- these are walls in the benchmarks
    shafts = []
    if rng.random() < 0.35:
        for _ in range(int(rng.integers(1, 3))):
            if not walls:
                break
            w = walls[int(rng.integers(len(walls)))]
            c = w.line.interpolate(rng.uniform(0.15, 0.85), normalized=True)
            s = rng.uniform(0.3, 0.7)
            sh = box(c.x - s / 2, c.y - s / 2, c.x + s / 2, c.y + s / 2).intersection(inner)
            if not any(o.poly.intersects(sh) for o in pl.openings):
                shafts.append(sh)
    pl.shafts = unary_union(shafts) if shafts else Polygon()
    # ---------------- balconies with railings, garden walls
    pl.balconies, pl.railings, pl.low_walls = [], [], []
    if kind == "building":
        pass                                   # building.py places one balcony per unit itself
    elif kind in ("apartment", "multiunit") and rng.random() < 0.6 or kind == "house" and rng.random() < 0.3:
        ed = _edges(P, 2.5)
        for _ in range(int(rng.integers(1, 3))):
            if not ed:
                break
            a, b, L = ed[int(rng.integers(len(ed)))]
            u, n = _outward(P, a, b)
            w = min(rng.uniform(2.0, 5.0), L * 0.9)
            d = rng.uniform(1.1, 2.0)
            s = rng.uniform(0, L - w)
            p0, p1 = a + u * s, a + u * (s + w)
            bal = Polygon([p0, p1, p1 + n * d, p0 + n * d])
            if bal.buffer(-0.05).intersects(P):
                continue
            rt = rng.uniform(0.04, 0.1)
            rail = LineString([p0 + n * 0.01, p0 + n * d, p1 + n * d, p1 + n * 0.01]).buffer(rt / 2, cap_style="flat", join_style="mitre")
            side_wall = rng.random() < 0.3
            pl.balconies.append(bal)
            if side_wall:   # one side closed by a real wall (as in many apartment blocks)
                sw = LineString([p0 + n * 0.01, p0 + n * d]).buffer(t_ext * 0.6 / 2, cap_style="flat")
                pl.low_walls.append(("wall", sw))
                rail = rail.difference(sw.buffer(0.02))
            pl.railings.append(rail)
    if kind == "house" and rng.random() < 0.3:
        ed = _edges(P, 3)
        if ed:
            a, b, L = ed[int(rng.integers(len(ed)))]
            u, n = _outward(P, a, b)
            far = rng.uniform(3, 7)
            pts = [a, a + n * far, a + n * far + u * rng.uniform(2, L)]
            pl.low_walls.append(("garden", LineString(pts).buffer(rng.uniform(0.1, 0.2), cap_style="flat", join_style="mitre")))
    return pl


def same_footprint(rng, pl):
    """Another floor of the same building: same footprint and exterior wall, new rooms."""
    return make_plan(rng, kind=pl.kind, footprint=pl.footprint_src, t_ext=pl.t_ext, t_int=pl.t_int)
