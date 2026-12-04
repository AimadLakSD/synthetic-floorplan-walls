"""A residential building floor plate as on production GA plans: wings with a corridor, lift and
stair cores, 6-30 apartments, each laid out the way apartments are drawn there.

    make_building(rng) -> plan.Plan  (kind "building"; same fields as plan.make_plan, plus room_kinds and units)

Wings: one bar, an L, a T, a U, or a second wing turned 20-45 degrees (as on 800024-type sheets). Each wing is
17-24 m deep; its corridor (1.5-2.1 m) runs along it, double-loaded (85%) or as a gallery along one face.
Cores (lift shafts + stair, concrete walls 200-250 mm) sit at a wing's end or at the corner where wings meet.
Units along the corridor, 6.5-13 m wide (studio to 3 bed), separated by intertenancy walls (250-320 mm, no doors).
Inside a unit, from the corridor to the facade: a wet strip (entry hall, bath, laundry or robe), then kitchen and
living to the facade, bedrooms to one side at the facade with an ensuite and a walk-in robe for the main one.
Walls are lines with a thickness and class; rooms are the spaces the walls enclose (inner minus wall bodies),
each named by the template cell it falls in. Openings, columns and the rest come from plan.finish.
"""
import math

import numpy as np
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

import plan as P_


def _snap(v, q=0.05):
    return round(v / q) * q


class Frame:
    def __init__(self, ox, oy, ang):
        self.o = np.array([ox, oy], float)
        a = math.radians(ang)
        self.R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
        self.ang = ang

    def pt(self, x, y):
        return self.R @ np.array([x, y], float) + self.o

    def line(self, a, b):
        return LineString([self.pt(*a), self.pt(*b)])

    def rect(self, x0, y0, x1, y1):
        return Polygon([self.pt(x0, y0), self.pt(x1, y0), self.pt(x1, y1), self.pt(x0, y1)])


def _wings(rng):
    """-> list of (Frame, length, depth, start_trim) and the shape name."""
    D = _snap(rng.uniform(17.0, 23.5), 0.1)
    shape = rng.choice(["bar", "L", "T", "U", "angled"], p=[0.32, 0.28, 0.1, 0.12, 0.18])
    L1 = _snap(rng.uniform(32, 80), 0.1)
    w = [(Frame(0, 0, 0), L1, D)]
    if shape in ("L", "U", "T"):
        L2 = _snap(rng.uniform(18, 45), 0.1)
        D2 = _snap(rng.uniform(16.0, D), 0.1)
        if shape == "T":
            x = _snap(rng.uniform(D2, max(D2 + 0.1, L1 - D2)), 0.1)
            w.append((Frame(x + D2 / 2, D, 90), L2, D2))
        else:
            w.append((Frame(L1, D, 90), L2, D2))
            if shape == "U":
                w.append((Frame(D2, D, 90), L2 * rng.uniform(0.7, 1.0), D2))
        w = [(f, L, d) for f, L, d in w]
    elif shape == "angled":
        ang = float(rng.choice([1, -1]) * rng.uniform(20, 45))
        L2 = _snap(rng.uniform(20, 50), 0.1)
        D2 = _snap(rng.uniform(16.0, D), 0.1)
        # second wing leaves from the far end, turned about the end's corner
        f = Frame(L1 - 2.0, 0 if ang < 0 else D, ang)
        if ang > 0:
            f = Frame(L1 - 2.0, 0, ang)
        w.append((f, L2, D2))
    # wings after the first are fixed so their local y runs across their depth, centred on their axis
    out = [(w[0][0], w[0][1], w[0][2])]
    for f, L, d in w[1:]:
        if f.ang == 90:                          # perpendicular wing: local x along +y world, centred on x = f.o.x - d/2 .. +d/2
            out.append((Frame(f.o[0], f.o[1], 90), L, d))
        else:
            out.append((f, L, d))
    return out, shape


def make_building(rng):
    pl = P_.Plan()
    pl.kind = "building"
    pl.notes = []
    wings, shape = _wings(rng)
    pl.notes.append(f"building {shape}")
    t_ext = _snap(rng.uniform(0.22, 0.36), 0.01)
    t_int = _snap(rng.uniform(0.09, 0.14), 0.01)
    t_party = _snap(rng.uniform(0.25, 0.32), 0.01)
    t_core = _snap(rng.uniform(0.2, 0.25), 0.01)
    pl.t_ext, pl.t_int = t_ext, t_int
    rects = []
    for f, L, d in wings:
        if f.ang == 90:
            rects.append(f.rect(0, -d, L, 0))
        else:
            rects.append(f.rect(0, 0, L, d))
    walls, cells = [], []            # cells: (polygon, kind) template areas used to name rooms
    adds, subs, blades = [], [], []  # facade steps per unit (out / in) and structural blade walls
    stepped = rng.random() < 0.7
    blade_p = float(rng.choice([0.0, 0.5, 0.9]))
    bt, bl = _snap(rng.uniform(0.2, 0.3), 0.01), _snap(rng.uniform(0.9, 1.8), 0.05)

    def W(f, a, b, t, cls, kind="int", nodoor=False):
        w = P_.Wall(f.line(a, b), t, cls, kind)
        w.nodoor = nodoor
        walls.append(w)

    gallery = rng.random() < 0.15
    for wi, (f, L, d) in enumerate(wings):
        y0, y1 = (-d, 0) if f.ang == 90 else (0, d)
        cw = _snap(rng.uniform(1.5, 2.1), 0.05)
        if gallery:
            c0 = y0 + t_ext
            c1 = c0 + cw
        else:
            mid = (y0 + y1) / 2 + rng.uniform(-1.2, 1.2)
            c0, c1 = mid - cw / 2, mid + cw / 2
        xs0 = 0.0 if wi == 0 else (d * 0.0)
        # where this wing overlaps an earlier one, leave the overlap to that wing (a core goes there)
        if wi > 0:
            overl = rects[wi].intersection(unary_union(rects[:wi]))
            xs0 = 0.0
            if not overl.is_empty:
                # local x extent of the overlap
                inv = np.linalg.inv(f.R)
                cx = [(inv @ (np.array(c) - f.o))[0] for c in np.asarray(overl.exterior.coords)] if overl.geom_type == "Polygon" else [0]
                xs0 = max(0.0, max(cx)) if min(cx) < 1 else 0.0
        cells.append((f.rect(xs0, c0, L, c1), "corridor"))
        # corridor walls, one segment per unit front
        sides = [(c1, y1, +1)] + ([] if gallery else [(y0, c0, -1)])
        core_at = []
        if wi == 0 or rng.random() < 0.6:
            core_at.append(L - rng.uniform(7, 9) if rng.random() < 0.5 else xs0 + rng.uniform(0.5, 3))
        if L > 55 and rng.random() < 0.7:
            core_at.append(L * rng.uniform(0.4, 0.6))
        for (a, b, sgn) in sides:
            near, far = (a, b) if sgn > 0 else (b, a)
            x = xs0 + (0.0 if xs0 == 0 else 0.0)
            segs = []
            while x < L - 3.0:
                is_core = any(abs(x - c) < 2.5 for c in core_at) and (sgn > 0 or gallery)
                if is_core:
                    w_ = _snap(rng.uniform(6.5, 9.0), 0.05)
                    segs.append((x, min(x + w_, L), "core"))
                    x += w_
                    core_at = [c for c in core_at if abs(x - w_ - c) >= 2.5]
                    continue
                w_ = _snap(float(rng.choice([rng.uniform(6.5, 8.0), rng.uniform(8.5, 10.5), rng.uniform(11, 13)], p=None)), 0.05)
                if L - (x + w_) < 4.0:
                    w_ = L - x
                segs.append((x, x + w_, "unit"))
                x += w_
            for (s0, s1, kd) in segs:
                if s0 > xs0 + 0.01:
                    W(f, (s0, near), (s0, far + sgn * 1.6), t_party if kd == "unit" else t_core, "party", "party", nodoor=True)
                yc = c1 if sgn > 0 else c0
                if kd == "unit":
                    W(f, (s0, yc), (s1, yc), max(t_party * 0.8, 0.2), "bearing", "corridor")
                    step = 0.0
                    if stepped and rng.random() < 0.45:           # this unit's facade steps out or in
                        step = float(rng.choice([1, -1])) * _snap(rng.uniform(0.4, 1.4), 0.05)
                    far_i = far + sgn * step
                    if step > 0:
                        adds.append(f.rect(*_r(s0, far - sgn * 0.02, s1, far_i)))
                    elif step < 0:
                        subs.append(f.rect(*_r(s0, far_i, s1, far + sgn * 0.05)))
                    _unit(f, s0, s1, yc, far_i, sgn, rng, t_int, W, cells)
                    if rng.random() < blade_p:                    # blade wall at the facade end of the party wall
                        blades.append(f.rect(*_r(s0 - bt / 2, far_i - sgn * bl, s0 + bt / 2, far_i)))
                    if rng.random() < blade_p * 0.5:              # and one along the facade
                        xm = rng.uniform(s0 + 1.0, max(s0 + 1.1, s1 - 1.0 - bl))
                        blades.append(f.rect(*_r(xm, far_i - sgn * bt, xm + bl, far_i)))
                else:
                    _core(f, s0, s1, yc, far, sgn, rng, t_core, W, cells)
    P = unary_union(rects + adds)
    if subs:
        P = P.difference(unary_union(subs))
    P = P.buffer(0.01, join_style="mitre").buffer(-0.01, join_style="mitre")
    P = P_._largest(P).simplify(0.01)
    q = rng.random()
    if q < 0.14:                                               # rounded corners: curved facade walls
        r = float(rng.uniform(1.5, 4.5))
        P = P_._largest(P.buffer(-r, join_style="mitre").buffer(r, join_style="round", quad_segs=16)) or P
        pl.notes.append("rounded corners")
    elif q < 0.26:                                             # chamfered corners
        r = float(rng.uniform(1.2, 3.5))
        P = P_._largest(P.buffer(-r, join_style="mitre").buffer(r, join_style="bevel")) or P
        pl.notes.append("chamfered corners")
    inner = P_._largest(P.buffer(-t_ext, join_style="mitre", mitre_limit=6))
    pl.P, pl.inner = P, inner
    pl.blades = unary_union(blades).intersection(P) if blades else Polygon()
    pl.units = len([c for c in cells if c[1] == "unitbox"])
    # rooms = the spaces walls enclose
    bodies = unary_union([w.line.buffer(w.t / 2 + 0.01, cap_style="flat") for w in walls])
    spaces = [p for p in P_._polys(inner.difference(bodies)) if p.area > 0.4]
    kinds = []
    for sp in spaces:
        pt = sp.representative_point()
        k = next((kd for poly, kd in reversed(cells) if poly.contains(pt)), "room")
        kinds.append(k)
    pl.room_kinds = ["room" if k == "unitbox" else k for k in kinds]
    pl.unit_boxes = [poly for poly, k in cells if k == "unitbox"]
    pl.cores = []
    pl.carpark = False
    pl.footprint_src = (P, None)
    pl = P_.finish(pl, rng, walls, spaces)
    _balconies(pl, rng, wings)
    return pl


def _unit(f, s0, s1, yc, far, sgn, rng, t, W, cells):
    """One apartment between x = s0..s1, from the corridor wall at yc to the facade at far (sgn: direction)."""
    w = s1 - s0
    depth = abs(far - yc)
    cells.insert(0, (f.rect(*_r(s0, yc, s1, far)), "unitbox"))
    W0, t0 = W, t

    def W(f_, a_, b_, t_, cls, kind="int", nodoor=False):       # partitions come in two or three thicknesses
        W0(f_, a_, b_, t0 * float(rng.choice([1.0, 1.0, 1.0, 1.5, 0.75])), cls, kind, nodoor)
    v = lambda dv: yc + sgn * dv                      # depth coordinate -> local y
    a = _snap(rng.uniform(2.3, 3.2), 0.05)            # wet strip depth
    hall = _snap(rng.uniform(1.2, 1.6), 0.05)
    flip = rng.random() < 0.5
    X = (lambda du: s1 - du) if flip else (lambda du: s0 + du)
    beds = 0 if w < 7 else (1 if w < 8.6 else (2 if w < 11 else 3))
    # wet strip: hall at the unit's start, then bath, laundry/robe
    W(f, (X(hall), v(0)), (X(hall), v(a)), t, "int")
    bath_w = _snap(rng.uniform(2.2, 2.9), 0.05)
    W(f, (X(hall + bath_w), v(0)), (X(hall + bath_w), v(a)), t, "int")
    end_strip = min(w - 0.5, hall + bath_w + rng.uniform(1.6, 2.6))
    if end_strip < w - 1.0:
        W(f, (X(end_strip), v(0)), (X(end_strip), v(a)), t, "int")
    W(f, (X(hall), v(a)), (X(min(w, end_strip + (0 if beds else 0.5))), v(a)), t, "int")
    cells += [(f.rect(*_r(X(0), v(0), X(hall), v(a))), "hall"), (f.rect(*_r(X(hall), v(0), X(hall + bath_w), v(a))), "bath"),
              (f.rect(*_r(X(hall + bath_w), v(0), X(end_strip), v(a))), "ldry")]
    if beds == 0:
        cells.append((f.rect(*_r(X(0), v(a), X(w), v(depth))), "living"))
        return
    # bedrooms on the far side of the unit, at the facade
    bw = _snap(rng.uniform(3.0, 3.6), 0.05)
    bd = _snap(min(depth - a - 1.0, rng.uniform(3.6, 4.6)), 0.05)
    bx0 = w - beds * bw
    for i in range(beds):
        xa = bx0 + i * bw
        W(f, (X(xa), v(depth - bd)), (X(xa), v(depth)), t, "int")
        cells.append((f.rect(*_r(X(xa), v(depth - bd), X(xa + bw), v(depth))), "bed"))
    W(f, (X(bx0), v(depth - bd)), (X(w), v(depth - bd)), t, "int")
    # ensuite + robe between the wet strip and the main bedroom
    if depth - bd - a > 1.8:
        W(f, (X(bx0), v(a)), (X(bx0), v(depth - bd)), t, "int")
        em = bx0 + _snap((w - bx0) * rng.uniform(0.45, 0.6), 0.05)
        W(f, (X(em), v(a)), (X(em), v(depth - bd)), t, "int")
        cells += [(f.rect(*_r(X(bx0), v(a), X(em), v(depth - bd))), "ens"), (f.rect(*_r(X(em), v(a), X(w), v(depth - bd))), "wir")]
    cells.append((f.rect(*_r(X(0), v(a), X(bx0), v(depth))), "living"))
    q = rng.random()
    if q < 0.3 and bx0 > 3.0:                                  # nib walls screening the kitchen
        nx = rng.uniform(1.0, bx0 - 1.0)
        W(f, (X(nx), v(a)), (X(nx), v(a + rng.uniform(0.5, 1.6))), t, "int", nodoor=True)
    elif q < 0.42 and bx0 > 3.5 and depth - a > 5:             # a diagonal wall across the living room's corner
        c = rng.uniform(1.2, 2.4)
        W(f, (X(0), v(depth - c)), (X(c), v(depth)), t, "int", nodoor=True)
        cells.append((f.rect(*_r(X(0), v(depth - c), X(c * 0.5), v(depth))), "store"))
    elif q < 0.55 and bx0 > 4.5 and depth - a > 5.5:           # a study or second bathroom at the facade
        sw = rng.uniform(1.8, 2.6)
        sd = rng.uniform(2.0, 3.0)
        W(f, (X(sw), v(depth - sd)), (X(sw), v(depth)), t, "int")
        W(f, (X(0), v(depth - sd)), (X(sw), v(depth - sd)), t, "int")
        cells.append((f.rect(*_r(X(0), v(depth - sd), X(sw), v(depth))), "bath" if rng.random() < 0.4 else "store"))


def _core(f, s0, s1, yc, far, sgn, rng, t, W, cells):
    """Lift shafts and a stair in concrete, with a lobby off the corridor."""
    depth = abs(far - yc)
    v = lambda dv: yc + sgn * dv
    lw = _snap(rng.uniform(2.2, 2.7), 0.05)
    nl = int(rng.integers(1, 3))
    x = s0
    for i in range(nl):
        W(f, (x, v(0)), (x + lw, v(0)), t, "bearing", "core", nodoor=False)
        W(f, (x + lw, v(0)), (x + lw, v(lw)), t, "bearing", "core", nodoor=True)
        W(f, (x, v(lw)), (x + lw, v(lw)), t, "bearing", "core", nodoor=True)
        cells.append((f.rect(*_r(x, v(0), x + lw, v(lw))), "lift"))
        x += lw
    sw = _snap(rng.uniform(2.6, 3.2), 0.05)
    sd = _snap(min(depth - 0.5, rng.uniform(5.5, 7.5)), 0.05)
    xs = min(x + 0.3, s1 - sw)
    W(f, (xs, v(0)), (xs, v(sd)), t, "bearing", "core", nodoor=True)
    W(f, (xs + sw, v(0)), (xs + sw, v(sd)), t, "bearing", "core", nodoor=True)
    W(f, (xs, v(sd)), (xs + sw, v(sd)), t, "bearing", "core", nodoor=True)
    W(f, (xs, v(0)), (xs + sw, v(0)), t, "bearing", "corridor")
    cells.append((f.rect(*_r(xs, v(0), xs + sw, v(sd))), "stair"))
    if s1 - (xs + sw) > 1.5:
        W(f, (xs + sw, v(0)), (s1, v(0)), t, "bearing", "corridor")
        cells.append((f.rect(*_r(xs + sw, v(0), s1, v(depth))), "riser" if s1 - xs - sw < 2.5 else "store"))


def _r(x0, y0, x1, y1):
    return min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)


def _balconies(pl, rng, wings):
    """One balcony per living room on the facade: slab outline, balustrade (railing), sometimes blade walls."""
    pl.balconies, pl.railings, pl.low_walls = [], [], []
    P = pl.P
    deep = rng.uniform(1.6, 2.6)
    rt = rng.uniform(0.05, 0.12)
    blade = rng.random() < 0.4
    for room, k in zip(pl.rooms, getattr(pl, "room_kinds", [])):
        if k != "living" or rng.random() < 0.15:
            continue
        # the room's edge on the facade
        edge = room.buffer(pl.t_ext + 0.05).intersection(P.exterior)
        segs = [g for g in P_._lines(edge) if g.length > 2.5]
        if not segs:
            continue
        g = max(segs, key=lambda s: s.length)
        c = np.asarray(g.coords)
        a, b = c[0], c[-1]
        L = float(np.hypot(*(b - a)))
        u = (b - a) / L
        n = np.array([u[1], -u[0]])
        if P.contains(Point(*((a + b) / 2 + n * 0.1))):
            n = -n
        w = min(L - 0.4, rng.uniform(3.0, 6.0))
        s = (L - w) / 2
        p0, p1 = a + u * s, a + u * (s + w)
        bal = Polygon([p0, p1, p1 + n * deep, p0 + n * deep])
        if rng.random() < 0.12:                                  # a rounded balcony end
            bal = bal.union(Point(*((p0 + p1) / 2 + n * deep * 0.5)).buffer(min(w / 2, deep * 1.2), quad_segs=24)).difference(P.buffer(0.01))
            bal = P_._largest(bal)
            if bal is None:
                continue
        if any(bal.buffer(-0.05).intersects(q) for q in pl.balconies) or bal.buffer(-0.05).intersects(P):
            continue
        pl.balconies.append(bal)
        rail = bal.exterior.difference(P.buffer(0.05)).buffer(rt / 2, cap_style="flat", join_style="mitre")
        if blade:
            for q in (p0, p1):
                bw = LineString([q + n * 0.01, q + n * deep]).buffer(0.1, cap_style="flat")
                pl.low_walls.append(("wall", bw))
                rail = rail.difference(bw.buffer(0.02))
        pl.railings.append(rail)
