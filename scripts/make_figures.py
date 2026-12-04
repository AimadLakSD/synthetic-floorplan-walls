"""Draw the README charts from the result files in results/ (no image or model needed).

    python scripts/make_figures.py

Writes:
  examples/scores_by_test_set.png   synthetic only vs all real plans (same network, same 8 h) vs the public model
  examples/real_data_curve.png      score against the number of real training plans, one panel per test set,
                                    with the synthetic-only model as a dashed line

Inputs (all in results/):
  run2_synthetic.json, run2_official_labels.json, run2_waffle.json    the synthetic-only model (run 2, seed 0)
  public_cubicasa_model.json, public_cubicasa_model_waffle.json        the public CubiCasa5K model
  arm_R<k>_s<seed>.json (+ arm_R<k>_s<seed>_waffle.json)              real-data arms of the controlled experiment
  arm_S_s<seed>.json    (+ arm_S_s<seed>_waffle.json)                 further synthetic-only seeds, if present
Every arm file present is used, so re-running after new arms land updates both charts. An arm without its
WAFFLE file is left out of the WAFFLE panels only. Every arm is scored on its final weights, as the synthetic model is: no weights are chosen
at all, on validation or on test. (The arms also saved a best-on-validation set; it is in the result files.)

EXCLUDED DIMENSION: run-to-run spread when an arm has one seed (the charts then show a single run as if it were
the arm), and the different training budgets (synthetic 8 h; real arms 1 to 8 h by size). The public model is a
different network, so it is in the bar chart only, as a reference, not on the curve.
"""
import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import NullLocator  # noqa: E402

BASE = Path(__file__).resolve().parents[1]
RES = BASE / "results"
EX = BASE / "examples"
SYN, REAL, PUB = "#257de0", "#f47230", "#9c9c9c"          # this model, same network on real plans, public model
INK, SOFT, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
PLAN_COUNTS = [10, 50, 200, 1000, 4200]                    # the real-data arms of the experiment (4,200 = all)
METRICS = [  # key, label on the charts, test-set group for the headline
    ("cc", "CubiCasa5K test, 400 plans\n(wall IoU, pooled)", "CubiCasa5K"),
    ("cvc_ink", "CVC-FP, 122 plans, ink pixels\n(Jaccard, mean per plan)", "CVC-FP"),
    ("cvc_all", "CVC-FP, all pixels\n(wall IoU, mean per plan)", "CVC-FP"),
    ("waffle", "WAFFLE, 110 internet plans\n(wall IoU, pooled)", "WAFFLE"),
    ("waffle_mean", "WAFFLE\n(wall IoU, mean per image)", "WAFFLE"),
]
CURVE = ["cc", "cvc_ink", "cvc_all", "waffle"]


def load(name: str) -> dict:
    return json.loads((RES / name).read_text())


def synthetic_run2() -> dict:
    t, o, w = load("run2_synthetic.json"), load("run2_official_labels.json"), load("run2_waffle.json")
    return {"cc": t["cubicasa_test"]["A"]["wall_iou_pooled"],
            "cvc_ink": o["cvc_fp"]["mean_per_image"]["ink_wall"]["iou"],
            "cvc_all": o["cvc_fp"]["mean_per_image"]["all_wall"]["iou"],
            "waffle": w["pooled"]["wall"]["iou"], "waffle_mean": w["mean_per_image"]["wall"]["iou"]}


def public_model() -> dict:
    p, w = load("public_cubicasa_model.json"), load("public_cubicasa_model_waffle.json")
    return {"cc": p["cubicasa_test"]["scaled_input"]["iou"],
            "cvc_ink": p["cvc_fp"]["mean_per_image"]["ink_wall"]["iou"],
            "cvc_all": p["cvc_fp"]["mean_per_image"]["all_wall"]["iou"],
            "waffle": w["pooled"]["wall"]["iou"], "waffle_mean": w["mean_per_image"]["wall"]["iou"]}


def arm(path: Path) -> dict:
    d = json.loads(path.read_text())
    chosen = "last_weights"   # every arm, like the synthetic model, is scored on its final weights
    w = d[chosen]
    out = {"arm": d["arm"], "seed": d["seed"], "plans": d.get("real_plans_used") or 0, "weights": chosen,
           "cc": w["cubicasa_test"]["scaled_grid"]["iou"],
           "cvc_ink": w["cvc_fp"]["mean_per_image"]["ink_wall"]["iou"],
           "cvc_all": w["cvc_fp"]["mean_per_image"]["all_wall"]["iou"]}
    wf = path.with_name(path.stem + "_waffle.json")
    if wf.exists():
        wd = json.loads(wf.read_text())
        scored = "best_on_validation" if str(wd.get("weights", "")).endswith("walls_best.pt") else "last_weights"
        if scored != chosen:
            print(f"  note: {wf.name} scored the {scored} weights; the other sets use the {chosen} weights")
        out["waffle"], out["waffle_mean"] = wd["pooled"]["wall"]["iou"], wd["mean_per_image"]["wall"]["iou"]
    return out


def style(ax) -> None:
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(colors=SOFT, labelsize=9, length=0)
    ax.set_axisbelow(True)


def mean(xs: list[float]) -> float:
    return sum(xs) / len(xs)


def bar_chart(syn: dict, real: dict | None, pub: dict, n_real_seeds: int) -> None:
    series = [("Generated sheets only (this repo, 8 h)", syn, SYN)]
    if real:
        series.append((f"Same network, all {REAL_N:,} real CubiCasa plans (8 h, {n_real_seeds} seed{'s' * (n_real_seeds > 1)})",
                       real, REAL))
    series.append(("Public CubiCasa5K model (other network, 4,200 real plans)", pub, PUB))
    if real:
        groups = {}
        for key, _, g in METRICS:
            groups.setdefault(g, []).append(syn[key] > real[key])
        won = [g for g, v in groups.items() if all(v)]
        lost = [g for g, v in groups.items() if not any(v)]
        title = (f"All real plans win on {' and '.join(lost) or 'no set'},\n"
                 f"generated sheets win on {' and '.join(won) or 'no set'}")
    else:
        title = "Generated sheets against the public CubiCasa model"
    fig, ax = plt.subplots(figsize=(8, 6.2), dpi=200)
    h = 0.8 / len(series)
    for i, (name, vals, col) in enumerate(series):
        ys = [r + (i - (len(series) - 1) / 2) * h for r in range(len(METRICS))]
        xs = [vals[k] * 100 for k, _, _ in METRICS]
        ax.barh(ys, xs, height=h * 0.86, color=col, label=name)
        for y, x in zip(ys, xs):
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
    print(f"wrote examples/scores_by_test_set.png: {len(series)} models x {len(METRICS)} scores; title: {title}")


def curve_chart(syn_runs: list[dict], arms: list[dict]) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(8, 6.6), dpi=200, sharex=True, sharey=True)
    scored = sorted({a["plans"] for a in arms})
    labels = dict((k, lab.split("\n")[0]) for k, lab, _ in METRICS)
    for ax, key in zip(axes.flat, CURVE):
        s = mean([r[key] for r in syn_runs if key in r]) * 100
        ax.axhline(s, color=SYN, linestyle=(0, (5, 3)), linewidth=2)
        lo = [r[key] * 100 for r in syn_runs if key in r]
        if len(lo) > 1:
            ax.axhspan(min(lo), max(lo), color=SYN, alpha=0.1, linewidth=0)
        pts = {}
        for a in arms:
            if key in a:
                pts.setdefault(a["plans"], []).append(a[key] * 100)
        ks = sorted(pts)
        if ks:
            ax.plot(ks, [mean(pts[k]) for k in ks], color=REAL, linewidth=2, marker="o", markersize=7,
                    markeredgecolor="white", markeredgewidth=1.5, zorder=3)
            for k in ks:
                if len(pts[k]) > 1:
                    ax.scatter([k] * len(pts[k]), pts[k], s=12, color=REAL, alpha=0.5, zorder=2)
            last = ks[-1]
            ax.annotate(f"{mean(pts[last]):.1f}", (last, mean(pts[last])), xytext=(8, 0), textcoords="offset points",
                        va="center", fontsize=8.5, color=INK)
        ax.annotate(f"{s:.1f}", (PLAN_COUNTS[0], s), xytext=(-4, 5), textcoords="offset points", ha="left",
                    va="bottom", fontsize=8.5, color=INK)
        reach = [k for k in ks if mean(pts[k]) >= s]
        if not ks:
            sub = "no real-data arm scored yet"
        elif not reach:
            sub = "below the generated sheets at every size scored"
        else:
            smaller = [k for k in PLAN_COUNTS if k < reach[0] * 0.95 and k not in ks]
            sub = f"real plans pass it at {reach[0]:,} plans" + (", fewer not scored yet" if smaller else "")
        ax.set_title(f"{labels[key]}\n{sub}", loc="left", fontsize=9, color=INK)
        ax.set_xscale("log")
        ax.set_xlim(7, 6500)
        ax.set_xticks(PLAN_COUNTS)
        ax.set_xticklabels([f"{k:,}" for k in PLAN_COUNTS])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_ylim(40, 100)
        ax.yaxis.grid(True, color=GRID, linewidth=0.8)
        style(ax)
    for ax in axes[1]:
        ax.set_xlabel("Real CubiCasa5K training plans (log scale)", fontsize=9, color=SOFT)
    for ax in axes[:, 0]:
        ax.set_ylabel("Score (0 to 100)", fontsize=9, color=SOFT)
    missing = [k for k in PLAN_COUNTS if not any(abs(k - p) / k < 0.05 for p in scored)]
    handles = [Line2D([], [], color=REAL, marker="o", linewidth=2, markersize=6, label="Same network trained on real plans"),
               Line2D([], [], color=SYN, linestyle=(0, (5, 3)), linewidth=2,
                      label=f"Generated sheets only ({len(syn_runs)} seed{'s' * (len(syn_runs) > 1)})")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.01, 0.955), ncol=2, frameon=False, fontsize=8.5)
    fig.suptitle("How many real plans the same network needs to match the generated sheets", x=0.01, ha="left",
                 fontsize=11, color=INK)
    foot = ("Scored so far: " + (", ".join(f"{k:,}" for k in scored) or "none") + " real plans. "
            + ("Not scored yet: " + ", ".join(f"{k:,}" for k in missing) + "." if missing else "All sizes scored."))
    fig.text(0.01, 0.005, foot, fontsize=8, color=SOFT, ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.03, 1, 0.93))
    fig.savefig(EX / "real_data_curve.png", facecolor="white")
    plt.close(fig)
    print(f"wrote examples/real_data_curve.png: {len(arms)} real-data arm file(s); {foot}")


def main() -> int:
    syn, pub = synthetic_run2(), public_model()
    syn_runs = [syn]
    real_arms = []
    files = sorted(RES.glob("arm_*_s*.json"))
    files = [f for f in files if not f.stem.endswith("_waffle")]
    print(f"arm files found: {len(files)} ({', '.join(f.name for f in files) or 'none'})")
    for f in files:
        if not re.fullmatch(r"arm_(R\d+|S)_s\d+", f.stem):
            print(f"  skipped {f.name}: not an R or S arm")
            continue
        a = arm(f)
        print(f"  {f.name}: arm {a['arm']}, {a['plans']} real plans, seed {a['seed']}, {a['weights']}, "
              f"WAFFLE {'yes' if 'waffle' in a else 'not yet'}")
        (syn_runs if a["arm"] == "S" else real_arms).append(a)
    global REAL_N
    r1000 = [a for a in real_arms if a["plans"] >= 4000] or [a for a in real_arms if a["plans"] == 1000]
    REAL_N = r1000[0]["plans"] if r1000 else 0
    real = None
    if r1000:
        real = {k: mean([a[k] for a in r1000 if k in a]) for k, _, _ in METRICS if any(k in a for a in r1000)}
        if len(real) < len(METRICS):
            print("the real-data arm lacks WAFFLE scores: bar chart drawn without it")
            real = None
    EX.mkdir(exist_ok=True)
    bar_chart(syn, real, pub, len(r1000))
    curve_chart(syn_runs, real_arms)
    return 0


if __name__ == "__main__":
    sys.exit(main())
