"""The pre-registered analysis (PREREG.md, "Analysis"), computed from results/*.json only. No model, no image.

    python analysis/stats.py            # writes analysis/summary.json and analysis/summary.md

Runs: every results/arm_<TAG>_s<SEED>.json, with its _waffle, _cis (Floor Plan CIS) and _mlstruct (MLSTRUCT-FP)
files when present, plus the first generated-only run (seed 0, the run2_* files).
TAG: S (generated only), R<k> (k real plans; R4200 = all 4,199), FT<k> (S then k real plans), M (half and half);
variants: R200L (R-200 trained 8 h instead of 3 h), R<k>rn34 / Srn34 (ImageNet ResNet-34 encoder),
Sabl-<x> (S on a generator with one ingredient switched off), Sn<N> (S trained on the first N generated sheets
only: the volume curve), Sv5rn34 (the second generator, ResNet-34 encoder). Only the plain arms enter C1-C3, the exchange rate
and the robustness line; the variants are reported beside them.

Per run and test set: the headline score as stored by the scorer (pooled wall IoU; CVC-FP mean per plan, see A1),
and a 95% bootstrap interval over test images (2,000 resamples) of the mean per-image IoU, and of the pooled IoU
where per-image pixel counts exist (WAFFLE, CIS, MLSTRUCT-FP).
Per arm and test set: mean / min / max over seeds. Claims C1-C3 are judged as written in PREREG.md; C4 is listed.
Paired: S minus each other arm, mean per-image IoU on the same images (each arm's seeds averaged).
Exchange rate: real plans at which the log-linear interpolation of the R-k means reaches S's mean; seed bootstrap.
Effective robustness: line fitted on the plain R runs (x = CubiCasa pooled, y = WAFFLE pooled).
NOT pre-registered (amendment A3, added after results were read): a two-level bootstrap of the POOLED IoU
difference S minus arm on the out-of-domain sets, resampling test images (paired) and seeds within each arm.

What this does not check: seed 0's CubiCasa per-image IoU uses the repository's own label reading on the scaled
grid (its pooled headline is unaffected). Older WAFFLE files hold no pixel counts; for them the counts are rebuilt
from each image's size, wall share, precision and recall. A seed of an R-k arm changes both the starting weights
and WHICH k plans are drawn; a seed of S changes only the weights and the order: the seed ranges compare those two.
"""
import json
import math
import re
from pathlib import Path

import zlib

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "analysis"
B = 2000
SEED = 20261205


def rng_for(*key):
    """One generator per comparison, so adding a run does not move any other interval."""
    return np.random.default_rng([SEED, zlib.crc32("|".join(map(str, key)).encode())])
EXPLORATORY = {("S", 0, 0), ("S", 0, 1), ("R", 10, 1), ("R", 50, 1), ("R", 200, 1), ("R", 10, 2), ("R", 50, 2),
               ("R", 200, 2), ("R", 1000, 1), ("R", 1000, 2), ("R", 4199, 1), ("FT", 10, 1), ("FT", 50, 1),
               ("FT", 200, 1)}
HOME = ["cubicasa", "cvc_ink", "cvc_all"]
AWAY = ["waffle", "cis", "mlstruct"]
SETS = HOME + AWAY
NAMES = {"cubicasa": "CubiCasa5K test", "cvc_ink": "CVC-FP ink", "cvc_all": "CVC-FP all px", "waffle": "WAFFLE",
         "cis": "Floor Plan CIS", "mlstruct": "MLSTRUCT-FP"}
ABL = {"noclutter": "no clutter", "onelook": "one wall style", "nodamage": "no scan damage", "planonly": "plan sheets only"}


def load(p):
    return json.loads(p.read_text())


def count_block(d):
    """WAFFLE / CIS / MLSTRUCT-FP file -> pooled, names, per-image IoU, per-image (tp, fp, fn)."""
    per = [x for x in d["per_image"] if x.get("wall")]
    counts = []
    for x in per:
        if "tp" in x["wall"]:
            c = x["wall"]
        elif "counts" in x:
            c = x["counts"]["wall"]
        else:  # older WAFFLE files: rebuild from size, wall share, precision and recall
            W, H = x["size"]
            gt = x["gt_wall_share"] * W * H
            r, p = x["wall"]["recall"], x["wall"]["precision"]
            tp = r * gt
            pred = tp / p if p > 0 else 0.0
            c = {"tp": tp, "fp": max(pred - tp, 0.0), "fn": max(gt - tp, 0.0)}
        counts.append((c["tp"], c["fp"], c["fn"]))
    return {"pooled": d["pooled"]["wall"]["iou"], "names": [x["name"] for x in per],
            "per": np.array([x["wall"]["iou"] for x in per]), "counts": np.array(counts, dtype=float)}


def parse_tag(tag):
    if tag == "Sv5rn34":                                     # second generator (amendment A5), ResNet-34 encoder
        return "V5", 0, "v5"
    m = re.match(r"^Sn(\d+)$", tag)                          # volume curve: S on the first N generated sheets
    if m:
        return "S", 0, "n" + m.group(1)
    m = re.match(r"^(Sabl-[a-z]+|S|R|FT|M)(\d*)(L|rn34)?$", tag)
    if not m:
        return None
    fam, k, v = m.group(1), int(m.group(2) or 0), m.group(3) or ""
    if fam.startswith("Sabl-"):
        return "S", 0, "abl-" + fam[5:]
    return fam, (4199 if k == 4200 else k), {"L": "8h", "rn34": "rn34", "": ""}[v]


def label(fam, k, var=""):
    if fam == "V5":
        return "Second generator (ResNet-34)"
    base = "S" if fam == "S" else ("M" if fam == "M" else f"{fam}-{'all' if k > 4000 else k}")
    if var == "8h":
        return base + " (8 h)"
    if var == "rn34":
        return base + " (ResNet-34)"
    if var.startswith("abl-"):
        return "S, " + ABL.get(var[4:], var[4:])
    if var[:1] == "n" and var[1:].isdigit():
        return f"S, first {int(var[1:]):,} sheets"
    return base


def home_blocks(w):
    cc, cv = w["cubicasa_test"], w["cvc_fp"]
    wc = [[x["scaled_grid"][k] * x["weight"] for k in ("tp", "fp", "fn")] for x in cc.get("per_plan_counts", [])]
    return {"cubicasa_w": {"names": [x["plan"] for x in cc.get("per_plan_counts", [])], "counts": np.array(wc)},
            "cubicasa": {"pooled": cc["scaled_grid"]["iou"], "names": [n for n, _ in cc["per_plan"]],
                         "per": np.array([x for _, x in cc["per_plan"]])},
            "cvc_ink": {"pooled": cv["mean_per_image"]["ink_wall"]["iou"], "names": [x["plan"] for x in cv["per_plan"]],
                        "per": np.array([x["ink_wall"]["iou"] for x in cv["per_plan"]])},
            "cvc_all": {"pooled": cv["mean_per_image"]["all_wall"]["iou"], "names": [x["plan"] for x in cv["per_plan"]],
                        "per": np.array([x["all_wall"]["iou"] for x in cv["per_plan"]])}}


def runs():
    out = []
    for f in sorted(RES.glob("arm_*_s*.json")):
        m = re.match(r"^arm_(.+)_s(\d+)$", f.stem)
        if not m:
            continue
        p = parse_tag(m.group(1))
        if p is None:
            continue
        fam, k, var = p
        d = load(f)
        if fam == "R" and not var:
            k = int(d.get("real_plans_used") or k)
        r = {"fam": fam, "k": k, "var": var, "seed": int(m.group(2)), "file": f.name, **home_blocks(d["last_weights"])}
        for s in AWAY:
            g = f.with_name(f"{f.stem}_{s}.json")
            if g.exists():
                r[s] = count_block(load(g))
        out.append(r)
    t, o = load(RES / "run2_synthetic.json"), load(RES / "run2_official_labels.json")
    cvp = o["cvc_fp"]["per_plan"]
    r0 = {"fam": "S", "k": 0, "var": "", "seed": 0, "file": "run2_*",
          "cubicasa": {"pooled": t["cubicasa_test"]["A"]["wall_iou_pooled"],
                       "names": [x["plan"] for x in o["cubicasa_test"]["per_plan"]],
                       "per": np.array([x["A_ours"] for x in o["cubicasa_test"]["per_plan"]])},
          "cvc_ink": {"pooled": o["cvc_fp"]["mean_per_image"]["ink_wall"]["iou"], "names": [x["plan"] for x in cvp],
                      "per": np.array([x["ink_wall"]["iou"] for x in cvp])},
          "cvc_all": {"pooled": o["cvc_fp"]["mean_per_image"]["all_wall"]["iou"], "names": [x["plan"] for x in cvp],
                      "per": np.array([x["all_wall"]["iou"] for x in cvp])},
          "waffle": count_block(load(RES / "run2_waffle.json"))}
    for s, n in (("cis", "run2_cis.json"), ("mlstruct", "run2_mlstruct.json")):
        if (RES / n).exists():
            r0[s] = count_block(load(RES / n))
    out.append(r0)
    for r in out:
        r["label"] = label(r["fam"], r["k"], r["var"])
        r["plain"] = r["var"] == ""
        r["exploratory"] = r["plain"] and (r["fam"], r["k"], r["seed"]) in EXPLORATORY
    return out


def ci(a, key, fn=np.mean):
    idx = rng_for(*key).integers(0, len(a), (B, len(a)))
    v = np.array([fn(a[i]) for i in idx])
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def pooled_iou(c):
    tp, fp, fn = c.sum(0)
    return tp / max(tp + fp + fn, 1e-9)


def order_key(n):
    head = n.split(" ")[0].split(",")[0]
    fam = head.split("-")[0]
    rank = {"R": 0, "S": 1, "FT": 2, "M": 3}.get(fam, 4)
    k = head.split("-")[1] if "-" in head else ""
    return (rank, 9999 if k == "all" else int(k) if k.isdigit() else 0, n)


def two_level(sa, sb, s, key):
    """Pooled IoU difference arm a minus arm b, resampling images (paired) and seeds within each arm."""
    common = sorted(set.intersection(*[set(r[s]["names"]) for r in sa + sb]))
    if not common:
        return None

    def mats(rs):
        return np.stack([np.stack([dict(zip(r[s]["names"], r[s]["counts"]))[n] for n in common]) for r in rs])

    Ca, Cb = mats(sa), mats(sb)              # seeds x images x (tp, fp, fn)
    n = len(common)

    def pooled(C, w):
        t = np.einsum("sic,i->sc", C, w)
        return t[:, 0] / np.maximum(t.sum(1), 1e-9)

    point = pooled(Ca, np.ones(n)).mean() - pooled(Cb, np.ones(n)).mean()
    v = np.empty(B)
    rng = rng_for(*key)
    for b in range(B):
        w = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
        v[b] = (pooled(Ca, w)[rng.integers(0, len(sa), len(sa))].mean()
                - pooled(Cb, w)[rng.integers(0, len(sb), len(sb))].mean())
    return {"diff": round(100 * float(point), 2), "ci": [round(100 * float(np.percentile(v, q)), 2) for q in (2.5, 97.5)],
            "images": n, "seeds": [len(sa), len(sb)]}


def main():
    R = runs()
    report = {"runs": [], "arms": {}, "claims": {}, "paired": {}, "two_level_posthoc": {}, "exchange": {},
              "robustness": {}}
    for r in R:
        row = {"arm": r["label"], "seed": r["seed"], "exploratory": r["exploratory"], "file": r["file"]}
        for s in SETS:
            if s not in r:
                continue
            b = r[s]
            row[s] = {"headline": round(100 * b["pooled"], 2), "mean_per_image": round(100 * float(b["per"].mean()), 2),
                      "ci_mean_per_image": [round(100 * x, 2) for x in ci(b["per"], ("run_per", r["label"], r["seed"], s))]}
            if "counts" in b:
                row[s]["ci_pooled"] = [round(100 * x, 2) for x in ci(b["counts"], ("run_pooled", r["label"], r["seed"], s), pooled_iou)]
        report["runs"].append(row)
    groups = {}
    for r in R:
        groups.setdefault(r["label"], []).append(r)
    for name, rs in groups.items():
        a = {"seeds": sorted(r["seed"] for r in rs)}
        for s in SETS:
            v = [100 * r[s]["pooled"] for r in rs if s in r]
            if v:
                a[s] = {"mean": round(float(np.mean(v)), 2), "min": round(min(v), 2), "max": round(max(v), 2),
                        "range": round(max(v) - min(v), 2), "n": len(v)}
        report["arms"][name] = a
    A = report["arms"]

    def mean(n, s):
        return A.get(n, {}).get(s, {}).get("mean")

    def rng(n, s):
        return A.get(n, {}).get(s, {}).get("range")

    # ---- claims, as written in PREREG.md (C1 with amendment A1) ----
    c1 = {s: {"S": mean("S", s), "R-10": mean("R-10", s), "R-200": mean("R-200", s)} for s in HOME}
    for d in c1.values():
        d["holds"] = None if None in d.values() else d["R-10"] <= d["S"] <= d["R-200"]
    report["claims"]["C1"] = {"sets": c1, "verdict": "holds" if all(d["holds"] for d in c1.values()) else "falsified"}
    rk = [n for n in A if n.startswith("R-") and " " not in n]
    c2a = {}
    for s in AWAY:
        others = {n: mean(n, s) for n in rk if mean(n, s) is not None}
        if mean("S", s) is None or not others:
            continue
        best = max(others, key=others.get)
        c2a[s] = {"S": mean("S", s), "best_real": best, "best_real_mean": others[best], "holds": mean("S", s) > others[best]}
    fails = sum(not d["holds"] for d in c2a.values())
    report["claims"]["C2a"] = {"sets": c2a, "fails": fails, "verdict": "falsified" if fails >= 2 else "holds"}
    c2b = {s: {n: rng(n, s) for n in ("S", "R-50", "R-200", "R-1000")} for s in AWAY}
    for d in c2b.values():
        d["holds"] = None if None in d.values() else all(d["S"] < d[n] for n in ("R-50", "R-200", "R-1000"))
    report["claims"]["C2b"] = {"sets": c2b, "verdict": "holds" if c2b["waffle"]["holds"] else "falsified",
                               "judged_on": "waffle"}
    c3 = {}
    for k in (10, 50, 200):
        c3[k] = {s: {"FT": mean(f"FT-{k}", s), "R": mean(f"R-{k}", s)} for s in ("cubicasa", "waffle")}
        c3[k]["loses"] = any(d["FT"] is not None and d["R"] is not None and d["FT"] <= d["R"]
                             for s, d in c3[k].items() if s != "loses")
    nl = sum(c3[k]["loses"] for k in c3)
    report["claims"]["C3"] = {"k": c3, "k_losing": nl, "verdict": "falsified" if nl >= 2 else "holds"}
    report["claims"]["C4"] = {n: {s: (round(mean(n, s) - mean("S", s), 2) if mean(n, s) is not None else None)
                                  for s in SETS} for n in A if n.startswith("S, ")}

    # ---- paired S minus arm, mean per-image IoU ----
    def arm_per_image(rs, s):
        if not all(s in r for r in rs):
            return None, None
        names = sorted(set.intersection(*[set(r[s]["names"]) for r in rs]))
        M = np.mean([[dict(zip(r[s]["names"], r[s]["per"]))[n] for n in names] for r in rs], axis=0)
        return names, M

    S = groups["S"]
    for name, rs in groups.items():
        if name == "S":
            continue
        report["paired"][name] = {}
        for s in SETS:
            n1, a1 = arm_per_image([r for r in S if s in r] or S, s)
            n2, a2 = arm_per_image([r for r in rs if s in r] or rs, s)
            if a1 is None or a2 is None:
                continue
            common = sorted(set(n1) & set(n2))
            d = np.array([dict(zip(n1, a1))[n] - dict(zip(n2, a2))[n] for n in common])
            report["paired"][name][s] = {"S_minus": round(100 * float(d.mean()), 2), "ci": [round(100 * x, 2) for x in ci(d, ("paired", name, s))],
                                         "images": len(d), "S_better_on": int((d > 0).sum())}

    # ---- post hoc (A3): two-level bootstrap of the pooled difference, out-of-domain sets ----
    for name in ("R-200", "R-200 (8 h)", "R-1000", "R-all", "M", "R-200 (ResNet-34)", "R-all (ResNet-34)"):
        if name not in groups:
            continue
        report["two_level_posthoc"][name] = {}
        for s in AWAY:
            sa, sb = [r for r in S if s in r], [r for r in groups[name] if s in r]
            if sa and sb:
                report["two_level_posthoc"][name][s] = two_level(sa, sb, s, ("two_level", name, s))
    # like for like on the pretrained encoder: S (ResNet-34) minus each real arm on the same encoder
    report["two_level_posthoc_rn34"] = {}
    Sr = groups.get("S (ResNet-34)", [])
    for name in ("R-200 (ResNet-34)", "R-all (ResNet-34)"):
        if not Sr or name not in groups:
            continue
        report["two_level_posthoc_rn34"][name] = {}
        for s in AWAY:
            sa, sb = [r for r in Sr if s in r], [r for r in groups[name] if s in r]
            if sa and sb:
                report["two_level_posthoc_rn34"][name][s] = two_level(sa, sb, s, ("two_level_rn34", name, s))

    # amendment A5: second generator minus the first, same encoder (one seed against two; its seed noise is NOT in it)
    V5 = groups.get("Second generator (ResNet-34)", [])
    report["second_generator_minus_first_rn34"] = {} if not V5 or not Sr else {
        s: two_level(V5, Sr, k, ("v5_v4", s)) for s, k in [("cubicasa", "cubicasa_w")] + [(s, s) for s in AWAY]}

    # ---- exchange rate (plain R arms) ----
    Rp = [r for r in R if r["fam"] == "R" and r["plain"]]
    Rk = sorted({r["k"] for r in Rp})
    for s in SETS:
        def cross(sample):
            ks = [k for k in Rk if sample.get(k) is not None]
            ys = [sample[k] for k in ks]
            sv = sample["S"]
            for (k0, y0), (k1, y1) in zip(zip(ks, ys), zip(ks[1:], ys[1:])):
                if (y0 - sv) * (y1 - sv) <= 0 and y1 != y0:
                    t = (sv - y0) / (y1 - y0)
                    return float(math.exp(math.log(k0) + t * (math.log(k1) - math.log(k0))))
            return None

        pools = {k: [100 * r[s]["pooled"] for r in Rp if r["k"] == k and s in r] for k in Rk}
        pools["S"] = [100 * r[s]["pooled"] for r in S if s in r]
        if not pools["S"] or not all(pools[k] for k in Rk):
            continue
        point = cross({k: float(np.mean(v)) for k, v in pools.items()})
        boots = []
        rng = rng_for("exchange", s)
        for _ in range(B):
            c = cross({k: float(np.mean(rng.choice(v, len(v)))) for k, v in pools.items()})
            boots.append(np.nan if c is None else c)
        boots = np.array(boots, dtype=float)
        ok = boots[~np.isnan(boots)]
        report["exchange"][s] = {"real_plans_matched": None if point is None else round(point, 1),
                                 "ci": [round(float(np.percentile(ok, q)), 1) for q in (2.5, 97.5)] if len(ok) else None,
                                 "no_crossing_share": round(float(np.isnan(boots).mean()), 3)}

    # ---- effective robustness: plain R runs, CubiCasa -> WAFFLE ----
    xr = [(100 * r["cubicasa"]["pooled"], 100 * r["waffle"]["pooled"]) for r in Rp if "waffle" in r]
    if len(xr) >= 3:
        x, y = np.array(xr).T
        b1, b0 = np.polyfit(x, y, 1)
        report["robustness"] = {"fit": {"slope": round(float(b1), 3), "intercept": round(float(b0), 2), "runs": len(xr)},
                                "residuals": [{"arm": r["label"], "seed": r["seed"], "x": round(100 * r["cubicasa"]["pooled"], 2),
                                               "y": round(100 * r["waffle"]["pooled"], 2),
                                               "above_line": round(100 * r["waffle"]["pooled"] - (b1 * 100 * r["cubicasa"]["pooled"] + b0), 2)}
                                              for r in R if "waffle" in r and not (r["fam"] == "R" and r["plain"])]}
    OUT.mkdir(exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(report, indent=1))
    write_md(report)


def write_md(report):
    A, C = report["arms"], report["claims"]
    order = sorted(A, key=order_key)

    def f1(v):
        return "-" if v is None else f"{v:.1f}"

    md = ["# Analysis summary (generated by analysis/stats.py; do not edit by hand)", "",
          "Wall IoU x 100 (CVC-FP: mean per plan, amendment A1; the other sets pooled). Per arm: mean over seeds "
          "[min, max]. Runs read before `prereg-v1` are exploratory (PREREG.md).", "",
          "| Arm | Seeds | " + " | ".join(NAMES[s] for s in SETS) + " |", "|---|---|" + "---|" * len(SETS)]
    for n in order:
        a = A[n]
        md.append(f"| {n} | {', '.join(map(str, a['seeds']))} | " + " | ".join(
            (f"{a[s]['mean']:.1f} [{a[s]['min']:.1f}, {a[s]['max']:.1f}]" + ("" if a[s]["n"] == len(a["seeds"]) else f" (n={a[s]['n']})"))
            if s in a else "-" for s in SETS) + " |")
    md += ["", "## Claims (as written in PREREG.md)", ""]
    md.append(f"- **C1, exchange rate at home: {C['C1']['verdict']}.** S between R-10 and R-200: " + "; ".join(
        f"{NAMES[s]} {f1(d['R-10'])} <= {f1(d['S'])} <= {f1(d['R-200'])} ({'yes' if d['holds'] else 'no'})"
        for s, d in C["C1"]["sets"].items()))
    md.append(f"- **C2a, S above every R-k away from home: {C['C2a']['verdict']}** (fails on {C['C2a']['fails']} of "
              f"{len(C['C2a']['sets'])} sets; two or more falsify). " + "; ".join(
        f"{NAMES[s]} S {f1(d['S'])} vs best real {d['best_real']} {f1(d['best_real_mean'])} ({'yes' if d['holds'] else 'no'})"
        for s, d in C["C2a"]["sets"].items()))
    md.append(f"- **C2b, S's seed range below R-50, R-200, R-1000 (judged on WAFFLE): {C['C2b']['verdict']}.** Ranges: " + "; ".join(
        f"{NAMES[s]} S {f1(d['S'])}, R-50 {f1(d['R-50'])}, R-200 {f1(d['R-200'])}, R-1000 {f1(d['R-1000'])}"
        for s, d in C["C2b"]["sets"].items()))
    md.append(f"- **C3, FT-k above R-k on CubiCasa5K and WAFFLE: {C['C3']['verdict']}** ({C['C3']['k_losing']} of 3 k lose "
              f"somewhere; two or more falsify). " + "; ".join(
        f"k={k}: CubiCasa {f1(d['cubicasa']['FT'])} vs {f1(d['cubicasa']['R'])}, WAFFLE {f1(d['waffle']['FT'])} vs {f1(d['waffle']['R'])}"
        for k, d in C["C3"]["k"].items()))
    md.append("- **C4, ablations (exploratory, no threshold):** change against S's mean, points: " + "; ".join(
        f"{n}: " + ", ".join(f"{NAMES[s]} {v:+.1f}" for s, v in d.items() if v is not None) for n, d in C["C4"].items()))
    md += ["", "## Paired difference, S minus arm, mean per-image IoU on the same images (95% bootstrap interval)", "",
           "| Arm | " + " | ".join(NAMES[s] for s in SETS) + " |", "|---|" + "---|" * len(SETS)]
    for n in order:
        if n in report["paired"]:
            p = report["paired"][n]
            md.append(f"| {n} | " + " | ".join(f"{p[s]['S_minus']:+.1f} [{p[s]['ci'][0]:+.1f}, {p[s]['ci'][1]:+.1f}]"
                                                if s in p else "-" for s in SETS) + " |")
    md += ["", "## Not pre-registered (amendment A3): pooled IoU, S minus arm, images and seeds both resampled", "",
           "| Arm | " + " | ".join(NAMES[s] for s in AWAY) + " |", "|---|" + "---|" * len(AWAY)]
    for n, p in report["two_level_posthoc"].items():
        md.append(f"| {n} | " + " | ".join(f"{p[s]['diff']:+.1f} [{p[s]['ci'][0]:+.1f}, {p[s]['ci'][1]:+.1f}]"
                                            if p.get(s) else "-" for s in AWAY) + " |")
    if report.get("two_level_posthoc_rn34"):
        md += ["", "## Not pre-registered (amendment A3): same, on the ImageNet-pretrained ResNet-34 encoder, "
               "S (ResNet-34) minus arm", "", "| Arm | " + " | ".join(NAMES[s] for s in AWAY) + " |",
               "|---|" + "---|" * len(AWAY)]
        for n, p in report["two_level_posthoc_rn34"].items():
            md.append(f"| {n} | " + " | ".join(f"{p[s]['diff']:+.1f} [{p[s]['ci'][0]:+.1f}, {p[s]['ci'][1]:+.1f}]"
                                                if p.get(s) else "-" for s in AWAY) + " |")
    if report.get("second_generator_minus_first_rn34"):
        md += ["", "## Not pre-registered (amendment A5): second generator minus the first, ResNet-34 encoder", "",
               "Images and the first generator's two seeds resampled; the second generator has one seed.", ""]
        md += [f"- {NAMES[s]}: {d['diff']:+.1f} [{d['ci'][0]:+.1f}, {d['ci'][1]:+.1f}]"
               for s, d in report["second_generator_minus_first_rn34"].items()]
    md += ["", "## Exchange rate (real plans matched by S's mean; interval from resampling seeds)", ""]
    for s, e in report["exchange"].items():
        md.append(f"- {NAMES[s]}: {e['real_plans_matched']} real plans, interval {e['ci']}, no crossing in "
                  f"{100 * e['no_crossing_share']:.0f}% of resamples")
    if report["robustness"]:
        f = report["robustness"]["fit"]
        md += ["", f"## Effective robustness: line fitted on {f['runs']} real-only runs, WAFFLE = {f['slope']} x CubiCasa + {f['intercept']}",
               "", "Distance above the line (points), per run:", ""]
        for x in report["robustness"]["residuals"]:
            md.append(f"- {x['arm']} seed {x['seed']}: {x['above_line']:+.1f}")
    (OUT / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
