"""Grid of generated sheet crops, one per drawing look, to show the generator's variety.

    python build.py sheets_grid --n 48 --seed0 500000 --workers 4
    python scripts/make_generator_grid.py sheets_grid            writes examples/generator_variety.jpg

Reads the pages and labels that `build.py` wrote, picks the seeds listed in SEEDS (chosen by look from that
run's index.jsonl), and cuts from each page the square window that holds the most wall pixels according to
its own label image. Nothing is drawn by hand; the label decides the crop.
This does not check: that the same seeds give the same pages on another machine (lettering uses the
installed fonts), or anything about how well the model reads these looks.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "examples/generator_variety.jpg"
# seed -> caption; one look each (the look and damage come from index.jsonl and are checked below)
SEEDS = {
    500003: "outline with material hatch",
    500006: "layered CAD walls",
    500018: "solid black walls",
    500012: "outline with grey fill",
    500044: "single-line walls",
    500038: "ladder (double line, ties)",
    500025: "renovation colours, scan blur",
    500015: "ceiling plan, paper tone",
    500008: "services sheet, faded underlay",
    500047: "ceiling plan, inverted",
    500046: "mixed styles, one plan",
    500010: "construction sheet, skewed",
}
TILE, COLS, CAP = 420, 4, 34


def best_window(lab: np.ndarray, side: int) -> tuple[int, int]:
    """Top-left corner of the side x side window with the most wall-class pixels (labels 1-3: wall, window, door)."""
    m = ((lab >= 1) & (lab <= 3)).astype(np.float32)
    ii = cv2.integral(m)
    h, w = m.shape
    best, at = -1.0, (0, 0)
    step = max(8, side // 16)
    for y in range(0, max(1, h - side + 1), step):
        for x in range(0, max(1, w - side + 1), step):
            s = ii[y + side, x + side] - ii[y, x + side] - ii[y + side, x] + ii[y, x]
            if s > best:
                best, at = s, (y, x)
    return at


def main() -> int:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    run = Path(sys.argv[1])
    meta = {}
    for line in (run / "index.jsonl").read_text().splitlines():
        m = json.loads(line)
        meta[m.get("seed")] = m
    missing = [s for s in SEEDS if s not in meta or "error" in meta[s]]
    if missing:
        sys.exit(f"seeds not built in {run}: {missing}")
    font = ImageFont.load_default(size=19)
    rows = (len(SEEDS) + COLS - 1) // COLS
    gap = 12
    W = COLS * TILE + (COLS + 1) * gap
    H = rows * (TILE + CAP) + (rows + 1) * gap
    canvas = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(canvas)
    for i, (seed, cap) in enumerate(SEEDS.items()):
        img = cv2.imread(str(run / "pages" / f"{seed}.jpg"), cv2.IMREAD_COLOR)
        lab = cv2.imread(str(run / "pages" / f"{seed}_lab.png"), cv2.IMREAD_GRAYSCALE)
        if img is None or lab is None:
            sys.exit(f"cannot read page {seed}")
        h, w = lab.shape
        side = int(min(h, w, min(720, max(460, 0.2 * min(h, w)))))
        y, x = best_window(lab, side)
        crop = cv2.cvtColor(img[y:y + side, x:x + side], cv2.COLOR_BGR2RGB)
        tile = Image.fromarray(crop).resize((TILE, TILE), Image.LANCZOS)
        r, c = divmod(i, COLS)
        px, py = gap + c * (TILE + gap), gap + r * (TILE + CAP + gap)
        canvas.paste(tile, (px, py))
        draw.rectangle([px, py, px + TILE - 1, py + TILE - 1], outline=(194, 194, 194))
        draw.text((px, py + TILE + 6), cap, fill=(25, 25, 25), font=font)
        print(f"seed {seed}: look {meta[seed]['look']}, damage {meta[seed]['degrade']}, crop {side} px at ({x}, {y})")
    OUT.parent.mkdir(exist_ok=True)
    canvas.save(OUT, quality=88)
    print(f"wrote {OUT.relative_to(BASE)}: {len(SEEDS)} crops, {W} x {H} px")
    return 0


if __name__ == "__main__":
    sys.exit(main())
