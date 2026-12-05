"""The pre-registered analysis (PREREG.md, "Analysis"), computed from results/*.json only. No model, no image.

    python analysis/stats.py            # writes analysis/summary.json and analysis/summary.md

Runs: every results/arm_<ARM><K>_s<SEED>.json (+ _waffle.json), plus the first generated-only run (seed 0, the
run2_* files). Arms: S (generated only), R-k (k real plans; k=4199 is "all"), FT-k (S then k real plans), M (mixed).

Per run and test set:
  - the headline score (pooled wall IoU; CVC-FP also mean per plan), as stored by the scorer;
  - a 95% bootstrap interval (2,000 resamples of test images) of the MEAN PER-IMAGE wall IoU; on WAFFLE also of the
    POOLED wall IoU, using pixel counts rebuilt from each image's size, wall share, precision and recall.
Per arm and test set: mean / min / max over seeds.
Paired: S minus each other arm on the same images (per-image IoU averaged over each arm's seeds), bootstrap interval.
Exchange rate: real plans at which the log-linear interpolation of the R-k means reaches S's mean; interval by
  resampling seeds within each arm (2,000 times).
Effective robustness: line fitted on the R runs (x = CubiCasa pooled, y = WAFFLE pooled); each other run's
  vertical distance to it.
Exploratory / confirmatory: runs read before the prereg-v1 tag (listed in PREREG.md) are marked exploratory.

What this does not check: the per-image IoU of seed 0's CubiCasa scores uses the repository's own label reading on
the scaled grid (the official-label per-plan file holds original-grid scores); its pooled headline is unaffected.
Images whose WAFFLE masks were resized are kept (one image; see the scorer).
"""
import json
import math
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "analysis"
B = 2000
RNG = np.random.default_rng(20261205)
EXPLORATORY = {("S", 0, 0), ("S", 0, 1), ("R", 10, 1), ("R", 50, 1), ("R", 200, 1), ("R", 10, 2), ("R", 50, 2),
               ("R", 200, 2), ("R", 1000, 1), ("R", 1000, 2), ("R", 4199, 1), ("FT", 10, 1), ("FT", 50, 1),
               ("FT", 200, 1)}
SETS = ["cubicasa", "cvc_ink", "cvc_all", "waffle"]


def load(p):
    return json.loads(p.read_text())


def waffle_block(w):
    per = [x for x in w["per_image"] if x.get("wall")]
    iou = np.array([x["wall"]["iou"] for x in per])
    counts = []
    for x in per:
        W, H = x["size"]
        gt = x["gt_wall_share"] * W * H
        r, p = x["wall"]["recall"], x["wall"]["precision"]
        tp = r * gt
        pred = tp / p if p > 0 else 0.0
        counts.append((tp, max(pred - tp, 0.0), max(gt - tp, 0.0)))
    return {"pooled": w["pooled"]["wall"]["iou"], "names": [x["name"] for x in per], "per": iou,
            "counts": np.array(counts)}


def runs():
    out = []
    for f in sorted(RES.glob("arm_*_s*.json")):
        if f.stem.endswith("_waffle"):
            continue
        m = re.match(r"arm_(S|R|FT|M)(\d*)_s(\d+)$", f.stem)
        if not m:
            continue
        d = load(f)
        arm, seed = m.group(1), int(m.group(3))
        k = int(d.get("real_plans_used") or (m.group(2) or 0))
        w = d["last_weights"]
        cc, cv = w["cubicasa_test"], w["cvc_fp"]
        r = {"arm": arm, "k": k, "seed": seed, "file": f.name,
             "cubicasa": {"pooled": cc["scaled_grid"]["iou"], "names": [n for n, _ in cc["per_plan"]],
                          "per": np.array([x for _, x in cc["per_plan"]])},
             "cvc_ink": {"pooled": cv["mean_per_image"]["ink_wall"]["iou"], "names": [x["plan"] for x in cv["per_plan"]],
                         "per": np.array([x["ink_wall"]["iou"] for x in cv["per_plan"]])},
             "cvc_all": {"pooled": cv["mean_per_image"]["all_wall"]["iou"], "names": [x["plan"] for x in cv["per_plan"]],
                         "per": np.array([x["all_wall"]["iou"] for x in cv["per_plan"]])}}
        wf = f.with_name(f.stem + "_waffle.json")
        if wf.exists():
            r["waffle"] = waffle_block(load(wf))
        out.append(r)
    # seed 0 of S: the first generated-only run
    t, o = load(RES / "run2_synthetic.json"), load(RES / "run2_official_labels.json")
    cvp = o["cvc_fp"]["per_plan"]
    r0 = {"arm": "S", "k": 0, "seed": 0, "file": "run2_*",
          "cubicasa": {"pooled": t["cubicasa_test"]["A"]["wall_iou_pooled"],
                       "names": [x["plan"] for x in o["cubicasa_test"]["per_plan"]],
                       "per": np.array([x["A_ours"] for x in o["cubicasa_test"]["per_plan"]])},
          "cvc_ink": {"pooled": o["cvc_fp"]["mean_per_image"]["ink_wall"]["iou"], "names": [x["plan"] for x in cvp],
                      "per": np.array([x["ink_wall"]["iou"] for x in cvp])},
          "cvc_all": {"pooled": o["cvc_fp"]["mean_per_image"]["all_wall"]["iou"], "names": [x["plan"] for x in cvp],
                      "per": np.array([x["all_wall"]["iou"] for x in cvp])},
          "waffle": waffle_block(load(RES / "run2_waffle.json"))}
    out.append(r0)
    for r in out:
        r["exploratory"] = (r["arm"], r["k"], r["seed"]) in EXPLORATORY
    return out


def ci(a, fn=np.mean):
    n = len(a)
    idx = RNG.integers(0, n, (B, n))
    v = np.array([fn(a[i]) for i in idx])
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def pooled_iou(c):
    tp, fp, fn = c.sum(0)
    return tp / max(tp + fp + fn, 1e-9)


def label(arm, k):
    return "S" if arm == "S" else f"{arm}-{'all' if k > 4000 else k}"


def main():
    R = runs()
    report = {"runs": [], "arms": {}, "paired": {}, "exchange": {}, "robustness": {}}
    for r in R:
        row = {"arm": label(r["arm"], r["k"]), "seed": r["seed"], "exploratory": r["exploratory"]}
        for s in SETS:
            if s in r:
                b = r[s]
                row[s] = {"headline": round(100 * b["pooled"], 2), "mean_per_image": round(100 * float(b["per"].mean()), 2),
                          "ci_mean_per_image": [round(100 * x, 2) for x in ci(b["per"])]}
                if s == "waffle":
                    c = b["counts"]
                    idx = RNG.integers(0, len(c), (B, len(c)))
                    v = np.array([pooled_iou(c[i]) for i in idx])
                    row[s]["pooled_rebuilt"] = round(100 * pooled_iou(c), 2)
                    row[s]["ci_pooled"] = [round(100 * float(np.percentile(v, q)), 2) for q in (2.5, 97.5)]
        report["runs"].append(row)
    # per arm
    groups = {}
    for r in R:
        groups.setdefault(label(r["arm"], r["k"]), []).append(r)
    for name, rs in groups.items():
        a = {"seeds": sorted(r["seed"] for r in rs)}
        for s in SETS:
            v = [100 * r[s]["pooled"] for r in rs if s in r]
            if v:
                a[s] = {"mean": round(float(np.mean(v)), 2), "min": round(min(v), 2), "max": round(max(v), 2),
                        "range": round(max(v) - min(v), 2), "n": len(v)}
        report["arms"][name] = a
    # paired S minus other arms, per-image IoU averaged over each arm's seeds, on common images
    def arm_per_image(rs, s):
        common = set.intersection(*[set(r[s]["names"]) for r in rs if s in r]) if all(s in r for r in rs) else set()
        if not common:
            return None, None
        names = sorted(common)
        M = np.mean([[dict(zip(r[s]["names"], r[s]["per"]))[n] for n in names] for r in rs], axis=0)
        return names, M
    S = groups.get("S", [])
    for name, rs in groups.items():
        if name == "S":
            continue
        report["paired"][name] = {}
        for s in SETS:
            n1, a1 = arm_per_image(S, s)
            n2, a2 = arm_per_image(rs, s)
            if a1 is None or a2 is None:
                continue
            common = sorted(set(n1) & set(n2))
            d = np.array([dict(zip(n1, a1))[n] - dict(zip(n2, a2))[n] for n in common])
            report["paired"][name][s] = {"S_minus": round(100 * float(d.mean()), 2),
                                         "ci": [round(100 * x, 2) for x in ci(d)], "images": len(d),
                                         "S_better_on": int((d > 0).sum())}
    # exchange rate (log-linear interpolation of R-k means), seed bootstrap
    Rk = sorted({r["k"] for r in R if r["arm"] == "R"})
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
        pools = {k: [100 * r[s]["pooled"] for r in R if r["arm"] == "R" and r["k"] == k and s in r] for k in Rk}
        pools["S"] = [100 * r[s]["pooled"] for r in S if s in r]
        if not pools["S"] or not all(pools[k] for k in Rk):
            continue
        point = cross({k: float(np.mean(v)) for k, v in pools.items()})
        boots = []
        for _ in range(B):
            smp = {k: float(np.mean(RNG.choice(v, len(v)))) for k, v in pools.items()}
            c = cross(smp)
            boots.append(c if c is not None else np.nan)
        boots = np.array(boots, dtype=float)
        ok = boots[~np.isnan(boots)]
        report["exchange"][s] = {"real_plans_matched": None if point is None else round(point, 1),
                                 "ci": [round(float(np.percentile(ok, q)), 1) for q in (2.5, 97.5)] if len(ok) else None,
                                 "no_crossing_share": round(float(np.isnan(boots).mean()), 3)}
    # effective robustness: line on R runs, CubiCasa -> WAFFLE
    xr = [(100 * r["cubicasa"]["pooled"], 100 * r["waffle"]["pooled"]) for r in R if r["arm"] == "R" and "waffle" in r]
    if len(xr) >= 3:
        x, y = np.array(xr).T
        b1, b0 = np.polyfit(x, y, 1)
        report["robustness"] = {"fit": {"slope": round(float(b1), 3), "intercept": round(float(b0), 2), "runs": len(xr)},
                                "residuals": [{"arm": label(r["arm"], r["k"]), "seed": r["seed"],
                                               "x": round(100 * r["cubicasa"]["pooled"], 2), "y": round(100 * r["waffle"]["pooled"], 2),
                                               "above_line": round(100 * r["waffle"]["pooled"] - (b1 * 100 * r["cubicasa"]["pooled"] + b0), 2)}
                                              for r in R if "waffle" in r]}
    OUT.mkdir(exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(report, indent=1))
    md = ["# Analysis summary (generated by analysis/stats.py; do not edit by hand)", "",
          "Wall IoU x 100. Per arm: mean over seeds [min, max]. Runs read before `prereg-v1` are exploratory.", "",
          "| Arm | Seeds | CubiCasa5K test | CVC-FP ink | CVC-FP all px | WAFFLE |", "|---|---|---|---|---|---|"]
    order = sorted(report["arms"], key=lambda n: ({"R": 0, "S": 1, "FT": 2, "M": 3}[n.split("-")[0]],
                                                 int(n.split("-")[1]) if "-" in n and n.split("-")[1].isdigit() else 9999))
    for n in order:
        a = report["arms"][n]
        cells = [f"{a[s]['mean']:.1f} [{a[s]['min']:.1f}, {a[s]['max']:.1f}]" if s in a else "-" for s in SETS]
        md.append(f"| {n} | {', '.join(map(str, a['seeds']))} | " + " | ".join(cells) + " |")
    md += ["", "Paired difference, S minus arm, mean per-image IoU on the same images (95% bootstrap interval):", "",
           "| Arm | CubiCasa5K | CVC-FP ink | CVC-FP all | WAFFLE |", "|---|---|---|---|---|"]
    for n in order:
        if n in report["paired"]:
            p = report["paired"][n]
            md.append(f"| {n} | " + " | ".join(f"{p[s]['S_minus']:+.1f} [{p[s]['ci'][0]:+.1f}, {p[s]['ci'][1]:+.1f}]" if s in p else "-" for s in SETS) + " |")
    md += ["", "Exchange rate (real plans matched by S's mean; interval from resampling seeds):", ""]
    for s, e in report["exchange"].items():
        md.append(f"- {s}: {e['real_plans_matched']} real plans, interval {e['ci']}, no crossing in {100 * e['no_crossing_share']:.0f}% of resamples")
    if report["robustness"]:
        f = report["robustness"]["fit"]
        md += ["", f"Effective robustness: line fitted on {f['runs']} real-only runs, WAFFLE = {f['slope']} x CubiCasa + {f['intercept']}.",
               "Distance above the line (points):", ""]
        for x in report["robustness"]["residuals"]:
            if not x["arm"].startswith("R"):
                md.append(f"- {x['arm']} seed {x['seed']}: {x['above_line']:+.1f}")
    (OUT / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
