"""Draw the README charts from the result files in results/ (no image or model needed).

    python scripts/make_figures.py

Writes:
  examples/scores_by_test_set.png   generated only vs all real plans (same network, same 8 h) vs the public model
  examples/real_data_curve.png      score against the number of real training plans, one panel per test set, with
                                    the generated-only model as a dashed line and the fine-tuned arms as points
  examples/home_vs_away.png         one dot per run: CubiCasa5K test score (x) against WAFFLE score (y), with the
                                    line fitted on the real-only runs

Inputs (all in results/):
  run2_synthetic.json, run2_official_labels.json, run2_waffle.json, run2_cis.json, run2_mlstruct.json
                                        the first generated-only run (seed 0)
  public_cubicasa_model.json, public_cubicasa_model_waffle.json        the public CubiCasa5K model
  arm_<TAG>_s<seed>.json (+ _waffle, _cis, _mlstruct)                  every arm of the controlled experiment;
                                        TAG = S, R<k>, FT<k> or M (variants such as R200L, *rn34 and Sabl-* are
                                        in analysis/summary.md, not on these charts)
Every arm file present is used. An arm without a test set's file is left out of that set's panel only. Every arm
is scored on its final weights: no weights are chosen at all, on validation or on test.

EXCLUDED DIMENSION: the different training budgets (generated 8 h; real arms 1 to 8 h by size; see the R-200 8 h
control in analysis/summary.md), and what a seed means (for a real arm it also redraws WHICH plans are used). The
public model is a different network, so it is in the bar chart only, as a reference, and it was not scored on
Floor Plan CIS or MLSTRUCT-FP.
"""
import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import NullLocator  # noqa: E402

BASE = Path(__file__).resolve().parents[1]
RES = BASE / "results"
EX = BASE / "examples"
# validated categorical order (blue, orange, aqua, yellow) + neutral grey for the other network
SYN, REAL, FT, MIX, PUB = "#257de0", "#f47230", "#00b894", "#f2a600", "#9c9c9c"
INK, SOFT, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
PLAN_COUNTS = [10, 50, 200, 1000, 4200]                    # the real-data arms of the experiment (4,200 = all)
METRICS = [  # key, label on the charts, test-set group for the headline
    ("cc", "CubiCasa5K test, 400 plans\n(wall IoU, pooled)", "CubiCasa5K"),
    ("cvc_ink", "CVC-FP, 122 plans, ink pixels\n(Jaccard, mean per plan)", "CVC-FP"),
    ("cvc_all", "CVC-FP, all pixels\n(wall IoU, mean per plan)", "CVC-FP"),
    ("waffle", "WAFFLE, 110 internet plans\n(wall IoU, pooled)", "WAFFLE"),
    ("cis", "Floor Plan CIS, 500 plans\n(wall IoU, pooled)", "Floor Plan CIS"),
    ("mlstruct", "MLSTRUCT-FP, 239 floors\n(wall IoU, pooled)", "MLSTRUCT-FP"),
]
CURVE = ["cc", "cvc_ink", "cvc_all", "waffle", "cis", "mlstruct"]
EXTRA = {"waffle": "_waffle", "cis": "_cis", "mlstruct": "_mlstruct"}


def load(name: str) -> dict:
    return json.loads((RES / name).read_text())


def synthetic_run2() -> dict:
    t, o, w = load("run2_synthetic.json"), load("run2_official_labels.json"), load("run2_waffle.json")
    out = {"arm": "S", "seed": 0, "plans": 0, "cc": t["cubicasa_test"]["A"]["wall_iou_pooled"],
           "cvc_ink": o["cvc_fp"]["mean_per_image"]["ink_wall"]["iou"],
           "cvc_all": o["cvc_fp"]["mean_per_image"]["all_wall"]["iou"], "waffle": w["pooled"]["wall"]["iou"]}
    for key, name in (("cis", "run2_cis.json"), ("mlstruct", "run2_mlstruct.json")):
        if (RES / name).exists():
            out[key] = load(name)["pooled"]["wall"]["iou"]
    return out


def public_model() -> dict:
    p, w = load("public_cubicasa_model.json"), load("public_cubicasa_model_waffle.json")
    return {"cc": p["cubicasa_test"]["scaled_input"]["iou"],
            "cvc_ink": p["cvc_fp"]["mean_per_image"]["ink_wall"]["iou"],
            "cvc_all": p["cvc_fp"]["mean_per_image"]["all_wall"]["iou"], "waffle": w["pooled"]["wall"]["iou"]}


def arm(path: Path, fam: str, k: int) -> dict:
    d = json.loads(path.read_text())
    w = d["last_weights"]   # every arm, like the first generated-only run, is scored on its final weights
    out = {"arm": fam, "seed": d["seed"], "plans": d.get("real_plans_used") or k,
           "cc": w["cubicasa_test"]["scaled_grid"]["iou"],
           "cvc_ink": w["cvc_fp"]["mean_per_image"]["ink_wall"]["iou"],
           "cvc_all": w["cvc_fp"]["mean_per_image"]["all_wall"]["iou"]}
    for key, suf in EXTRA.items():
        f = path.with_name(path.stem + suf + ".json")
        if f.exists():
            wd = json.loads(f.read_text())
            if str(wd.get("weights", "")).endswith("walls_best.pt"):
                print(f"  note: {f.name} scored the best-on-validation weights, not the final ones")
            out[key] = wd["pooled"]["wall"]["iou"]
    return out


def style(ax) -> None:
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(colors=SOFT, labelsize=9, length=0)
    ax.set_axisbelow(True)


def mean(xs: list[float]) -> float:
    return sum(xs) / len(xs)


def arm_mean(runs: list[dict]) -> dict:
    return {k: mean([r[k] for r in runs if k in r]) for k, _, _ in METRICS if any(k in r for r in runs)}


def bar_chart(syn_runs: list[dict], real_runs: list[dict], pub: dict) -> None:
    syn, real = arm_mean(syn_runs), arm_mean(real_runs)
    n = lambda rs: f"{len(rs)} seed{'s' * (len(rs) > 1)}"  # noqa: E731
    series = [(f"Generated sheets only (this repo, 8 h, mean of {n(syn_runs)})", syn, SYN),
              (f"Same network, all 4,199 real CubiCasa plans (8 h, mean of {n(real_runs)})", real, REAL),
              ("Public CubiCasa5K model (other network; not scored on CIS or MLSTRUCT-FP)", pub, PUB)]
    groups = {}
    for key, _, g in METRICS:
        groups.setdefault(g, []).append(syn[key] > real[key])
    won = [g for g, v in groups.items() if all(v)]
    close = min((k for k, _, _ in METRICS), key=lambda k: abs(syn[k] - real[k]))
    cname = dict((k, g) for k, _, g in METRICS)[close]
    title = (f"Same network on all real plans beats the generated sheets everywhere except {' and '.join(won) or 'nowhere'};\n"
             f"closest: {cname}, {real[close] * 100:.1f} against {syn[close] * 100:.1f}")
    fig, ax = plt.subplots(figsize=(8, 7.2), dpi=200)
    h = 0.8 / len(series)
    for i, (name, vals, col) in enumerate(series):
        for r, (key, _, _) in enumerate(METRICS):
            if key not in vals:
                continue
            y, x = r + (i - (len(series) - 1) / 2) * h, vals[key] * 100
            ax.barh(y, x, height=h * 0.86, color=col, label=name if r == 0 else None)
            ax.text(x + 0.8, y, f"{x:.1f}", va="center", ha="left", fontsize=8.5, color=INK)
    ax.set_yticks(range(len(METRICS)))
    ax.set_yticklabels([lab for _, lab, _ in METRICS], fontsize=9, color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, 104)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("Score (0 to 100, higher is better)", fontsize=9, color=SOFT)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    style(ax)
    ax.set_title(title, loc="left", fontsize=11, color=INK, pad=62)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), frameon=False, fontsize=8.5, ncol=1, labelcolor=INK,
              handlelength=1.2, borderaxespad=0.3)
    fig.tight_layout()
    fig.savefig(EX / "scores_by_test_set.png", facecolor="white")
    plt.close(fig)
    print(f"wrote examples/scores_by_test_set.png; title: {title}")


def curve_chart(syn_runs: list[dict], arms: list[dict], ft: list[dict]) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(11, 7.2), dpi=200, sharex=True, sharey=True)
    labels = dict((k, lab.split("\n")[0]) for k, lab, _ in METRICS)
    for ax, key in zip(axes.flat, CURVE):
        lo = [r[key] * 100 for r in syn_runs if key in r]
        s = mean(lo)
        ax.axhline(s, color=SYN, linestyle=(0, (5, 3)), linewidth=2)
        if len(lo) > 1:
            ax.axhspan(min(lo), max(lo), color=SYN, alpha=0.1, linewidth=0)
        pts, fpts = {}, {}
        for a in arms:
            if key in a:
                pts.setdefault(a["plans"], []).append(a[key] * 100)
        for a in ft:
            if key in a:
                fpts.setdefault(a["plans"], []).append(a[key] * 100)
        ks = sorted(pts)
        ax.plot(ks, [mean(pts[k]) for k in ks], color=REAL, linewidth=2, marker="o", markersize=7,
                markeredgecolor="white", markeredgewidth=1.5, zorder=3)
        for k in ks:
            ax.scatter([k] * len(pts[k]), pts[k], s=12, color=REAL, alpha=0.5, zorder=2, linewidths=0)
        fk = sorted(fpts)
        if fk:
            ax.scatter([k * 1.18 for k in fk], [mean(fpts[k]) for k in fk], s=60, marker="D", color=FT,
                       edgecolors="white", linewidths=1.5, zorder=4)
        last = ks[-1]
        ax.annotate(f"{mean(pts[last]):.1f}", (last, mean(pts[last])), xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=8.5, color=INK)
        reach = [k for k in ks if mean(pts[k]) >= s]
        sub = (f"real passes it at {reach[0]:,}" if reach
               else "real never reaches it")
        ax.set_title(f"{labels[key]}\ngenerated {s:.1f}; {sub}", loc="left", fontsize=9, color=INK)
        ax.set_xscale("log")
        ax.set_xlim(7, 6500)
        ax.set_xticks(PLAN_COUNTS)
        ax.set_xticklabels([f"{k:,}" for k in PLAN_COUNTS])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_ylim(25, 100)
        ax.yaxis.grid(True, color=GRID, linewidth=0.8)
        style(ax)
    for ax in axes[1]:
        ax.set_xlabel("Real CubiCasa5K training plans (log scale)", fontsize=9, color=SOFT)
    for ax in axes[:, 0]:
        ax.set_ylabel("Score (0 to 100)", fontsize=9, color=SOFT)
    seeds = sorted({len([a for a in arms if a["plans"] == k]) for k in {a["plans"] for a in arms}})
    handles = [Line2D([], [], color=REAL, marker="o", linewidth=2, markersize=6,
                      label=f"Same network trained on real plans (mean; small dots = single seeds, {seeds[0]}-{seeds[-1]} per size)"),
               Line2D([], [], color=SYN, linestyle=(0, (5, 3)), linewidth=2,
                      label=f"Generated sheets only ({len(syn_runs)} seeds; band = their range)"),
               Line2D([], [], color=FT, marker="D", linestyle="none", markersize=7,
                      label="Generated sheets, then fine-tuned on that many real plans (mean)")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.01, 0.955), ncol=1, frameon=False, fontsize=8.5)
    fig.suptitle("How many real plans the same network needs to match the generated sheets", x=0.01, ha="left",
                 fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.885))
    fig.savefig(EX / "real_data_curve.png", facecolor="white")
    plt.close(fig)
    print(f"wrote examples/real_data_curve.png: {len(arms)} real-only runs, {len(ft)} fine-tuned runs, {len(syn_runs)} generated-only runs")


def scatter_chart(groups: list[tuple[str, list[dict], str, str]]) -> None:
    fig, ax = plt.subplots(figsize=(8, 6.2), dpi=200)
    real = [r for name, rs, _, _ in groups if name.startswith("Real") for r in rs if "waffle" in r]
    x, y = np.array([r["cc"] * 100 for r in real]), np.array([r["waffle"] * 100 for r in real])
    b1, b0 = np.polyfit(x, y, 1)
    xs = np.array([64, 84])
    ax.plot(xs, b1 * xs + b0, color=REAL, linewidth=1.2, linestyle=(0, (2, 2)), zorder=1)
    ax.annotate("line fitted on the real-only runs", (64.3, b1 * 64.3 + b0), xytext=(0, -16), textcoords="offset points",
                ha="left", fontsize=8.5, color=SOFT)
    for name, rs, col, mk in groups:
        rs = [r for r in rs if "waffle" in r]
        ax.scatter([r["cc"] * 100 for r in rs], [r["waffle"] * 100 for r in rs], s=46, marker=mk, color=col,
                   edgecolors="white", linewidths=1.2, zorder=3, label=f"{name} ({len(rs)} runs)")
    ax.set_xlim(64, 84)
    ax.set_xticks([65, 70, 75, 80])
    ax.set_ylim(25, 75)
    ax.set_xlabel("CubiCasa5K test, wall IoU (the real plans' own test set)", fontsize=9, color=SOFT)
    ax.set_ylabel("WAFFLE, wall IoU (internet plans, no arm trained on them)", fontsize=9, color=SOFT)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    style(ax)
    ax.set_title("At the same home score, runs that saw generated sheets score higher away,\n"
                 "and the real-only runs scatter widely", loc="left", fontsize=11, color=INK, pad=12)
    ax.legend(loc="lower right", frameon=False, fontsize=8.5, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(EX / "home_vs_away.png", facecolor="white")
    plt.close(fig)
    print(f"wrote examples/home_vs_away.png: line WAFFLE = {b1:.3f} x CubiCasa + {b0:.2f} on {len(real)} real-only runs")


def main() -> int:
    pub = public_model()
    by = {"S": [synthetic_run2()], "R": [], "FT": [], "M": []}
    files = [f for f in sorted(RES.glob("arm_*_s*.json"))
             if not f.stem.endswith(tuple(EXTRA.values()))]
    used = 0
    for f in files:
        m = re.fullmatch(r"arm_(S|R|FT|M)(\d*)_s\d+", f.stem)
        if not m:
            continue
        k = int(m.group(2) or 0)
        by[m.group(1)].append(arm(f, m.group(1), 4199 if k == 4200 else k))
        used += 1
    print(f"arm files: {len(files)} found, {used} plain arms used (S {len(by['S'])}, R {len(by['R'])}, "
          f"FT {len(by['FT'])}, M {len(by['M'])})")
    if not by["R"]:
        sys.exit("no real-data arm found: nothing to draw")
    EX.mkdir(exist_ok=True)
    bar_chart(by["S"], [a for a in by["R"] if a["plans"] >= 4000], pub)
    curve_chart(by["S"], by["R"], by["FT"])
    scatter_chart([("Real plans only", by["R"], REAL, "o"), ("Generated only", by["S"], SYN, "s"),
                   ("Generated, then fine-tuned", by["FT"], FT, "D"), ("Half and half", by["M"], MIX, "^")])
    return 0


if __name__ == "__main__":
    sys.exit(main())
