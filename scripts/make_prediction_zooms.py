"""Three full-resolution zooms of the model's walls on the U.S. Army standard design plan: one it gets right and
two mistakes, with a small map of where each zoom sits.

    python predict.py weights/walls_synthetic_run2.pt us_army_plan.png --out out/ --device mps
    python scripts/make_prediction_zooms.py out/us_army_plan_overlay.jpg     writes examples/prediction_zooms.jpg

The input is the overlay `predict.py` writes (walls tinted red, openings blue), at the sheet's own resolution.
The three boxes below were chosen by eye on that overlay, as fractions of the page, so they follow the same
places at any rendering size.
This does not check: how common either mistake is on other sheets. It is one sheet, read once.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from PIL import Image  # noqa: E402

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "examples/prediction_zooms.jpg"
INK, SOFT = "#191919", "#666666"
# (x0, y0, x1, y1) as fractions of the page width and height
BOXES = {
    "1": ((0.03, 0.43, 0.33, 0.62), "1. Right: walls traced, door openings found,\nthe thin toilet partitions not marked"),
    "2": ((0.20, 0.36, 0.62, 0.45), "2. Wrong: a heavy dashed line read as a wall (red), its gaps as openings (blue)"),
    "3": ((0.815, 0.44, 0.885, 0.66), "3. Partly wrong: a run of\nwindows, several panes split\nbetween wall and opening"),
}


def main() -> int:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    im = Image.open(sys.argv[1]).convert("RGB")
    W, H = im.size
    if min(W, H) < 2000:
        print(f"warning: the overlay is only {W} x {H} px; the zooms will be soft")
    crops = {k: im.crop((int(b[0] * W), int(b[1] * H), int(b[2] * W), int(b[3] * H))) for k, (b, _) in BOXES.items()}
    fig = plt.figure(figsize=(11, 9.2), dpi=190)
    gs = fig.add_gridspec(2, 3, width_ratios=[0.7, 1.25, 0.42], height_ratios=[1.0, 0.62], wspace=0.06, hspace=0.16)
    ax0 = fig.add_subplot(gs[0, 0])
    thumb = im.copy()
    thumb.thumbnail((900, 900))
    ax0.imshow(thumb, extent=(0, 1, 1, 0))
    for k, (b, _) in BOXES.items():
        ax0.add_patch(Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, edgecolor=INK, linewidth=1.2))
        ax0.text(b[0] + 0.01, b[1] - 0.012, k, color=INK, fontsize=10, fontweight="bold", va="bottom")
    ax0.set_title("Where the zooms are", loc="left", fontsize=10, color=SOFT)
    for key, cell in (("1", gs[0, 1]), ("3", gs[0, 2]), ("2", gs[1, :])):
        ax = fig.add_subplot(cell)
        ax.imshow(crops[key])
        ax.set_title(BOXES[key][1], loc="left", fontsize=10, color=INK)
    for ax in fig.axes:
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color("#c2c2c2")
    OUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUT, facecolor="white", bbox_inches="tight", pil_kwargs={"quality": 88})
    print(f"wrote {OUT.relative_to(BASE)} from a {W} x {H} px overlay, {len(crops)} zooms")
    return 0


if __name__ == "__main__":
    sys.exit(main())
