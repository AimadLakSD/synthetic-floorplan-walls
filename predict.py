"""Wall mask for one drawing image (PNG or JPEG).

    python predict.py weights/walls_synthetic_run2.pt sheet.png --out out/
    python predict.py weights/walls_synthetic_run2.pt sheet.png --out out/ --scales 0.5 --device cpu

Writes into --out:
    <name>_walls.png      255 = wall body (doors and windows cut out)
    <name>_openings.png   255 = a door or window inside a wall
    <name>_overlay.jpg    the sheet with walls tinted red and openings tinted blue

The settings are the ones every reported score used: the page read at full size and at half size, the two averaged,
a mirrored read added, threshold 0.5. Nothing is tuned per image. A scale is a zoom on the input: on a large
construction sheet rendered at 150 dpi or more, `--scales 0.5` alone is faster and often enough.
This does not check: that the image is a floor plan at all (sections and details get wall-like marks too).
"""
import argparse
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / "train"))
import train_walls as tw  # noqa: E402


def load(weights, dev):
    ck = torch.load(weights, map_location="cpu")
    model = tw.UNet(tuple(ck.get("widths", (32, 64, 128, 256, 384, 512))))
    model.load_state_dict({k: v.float() for k, v in ck["ema"].items()})
    return model.eval().to(dev)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("weights"); ap.add_argument("image"); ap.add_argument("--out", default="out")
    ap.add_argument("--scales", type=float, nargs="+", default=[1.0, 0.5]); ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    dev = torch.device(a.device)
    img = cv2.imread(a.image, cv2.IMREAD_COLOR)
    if img is None:
        sys.exit(f"cannot read {a.image}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    model = load(a.weights, dev)
    with torch.no_grad():
        p = tw.predict(model, img, tuple(a.scales), dev)
    p = p.cpu().numpy() if hasattr(p, "cpu") else np.asarray(p)
    wall, opening = p[0] >= a.threshold, (p[1] >= a.threshold) & (p[0] < a.threshold)
    os.makedirs(a.out, exist_ok=True)
    stem = os.path.join(a.out, Path(a.image).stem)
    cv2.imwrite(stem + "_walls.png", wall.astype(np.uint8) * 255)
    cv2.imwrite(stem + "_openings.png", opening.astype(np.uint8) * 255)
    over = img.astype(np.float32)
    over[wall] = over[wall] * 0.35 + np.array([225, 40, 40], np.float32) * 0.65
    over[opening] = over[opening] * 0.35 + np.array([40, 90, 225], np.float32) * 0.65
    cv2.imwrite(stem + "_overlay.jpg", cv2.cvtColor(over.astype(np.uint8), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(f"{a.image}: {img.shape[1]} x {img.shape[0]} px, wall {wall.mean():.2%} of the page, openings {opening.mean():.2%} -> {stem}_*")


if __name__ == "__main__":
    main()
