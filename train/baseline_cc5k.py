"""The public CubiCasa5K model (Kalervo et al. 2019) as a baseline predictor. Evaluation only.

Official code (github.com/CubiCasa/CubiCasa5k, CC BY-NC) and the official weights file model_best_val_loss_var.pkl
(Google Drive link in their README; epoch 430). Inference follows their eval: RGB scaled to [-1, 1], four rotations
averaged, room map = channels 21..32 (Wall = class 2, Railing = 8), icon map = channels 33..43 (Window 1, Door 2).
Only the raw segmentation is used (not their polygon post-processing).
The weights are opened with torch's safe loader (weights_only=True): tensors only, no code from the file is run.
Images over MAX_PIX pixels are shrunk for the forward pass and the class scores enlarged back (memory); counted.
"""
import os, sys
import cv2
import numpy as np
import torch
import torch.nn.functional as F

MAX_PIX = 4_000_000


def load(weights, repo, dev):
    if os.environ.get("CC5K_PYDEPS"):                           # where svgpathtools / lmdb live when not installed
        sys.path.insert(0, os.environ["CC5K_PYDEPS"])
    sys.path.insert(0, repo)
    from floortrans.models.hg_furukawa_original import hg_furukawa_original
    m = hg_furukawa_original(n_classes=51)                      # no init_weights(): the checkpoint sets every weight
    m.conv4_ = torch.nn.Conv2d(256, 44, bias=True, kernel_size=1)
    m.upsample = torch.nn.ConvTranspose2d(44, 44, kernel_size=4, stride=4)
    ck = torch.load(weights, map_location="cpu", weights_only=True)
    missing = m.load_state_dict(ck["model_state"], strict=True)
    print("CubiCasa5K weights loaded: epoch", ck.get("epoch"), "|", missing, flush=True)
    return m.eval().to(dev)


def _rot(t, n):
    if n == 1:
        return t.flip(2).transpose(3, 2)
    if n == -1:
        return t.transpose(3, 2).flip(2)
    if n == 2:
        return t.flip(2).flip(3)
    return t


@torch.no_grad()
def predict(model, img_bgr, dev):
    """-> dict of boolean maps at the image size: wall, railing, door, window; and 'shrunk' (bool)."""
    H, W = img_bgr.shape[:2]
    f = min(1.0, (MAX_PIX / float(H * W)) ** 0.5)
    im = cv2.resize(img_bgr, (max(64, int(W * f)), max(64, int(H * f))), interpolation=cv2.INTER_AREA) if f < 1 else img_bgr
    h, w = im.shape[:2]
    x = torch.from_numpy(np.ascontiguousarray(im[:, :, ::-1])).permute(2, 0, 1)[None].float().div(255).mul(2).sub(1).to(dev)
    acc = torch.zeros(23, h, w)
    for fwd, back in ((0, 0), (1, -1), (2, 2), (-1, 1)):
        p = model(_rot(x, fwd))
        p = _rot(p, back)[:, 21:44]                              # rooms + icons only: no junction heatmaps to re-order
        acc += F.interpolate(p, size=(h, w), mode="bilinear", align_corners=True)[0].float().cpu()
    acc /= 4
    rooms, icons = acc[:12].softmax(0), acc[12:].softmax(0)
    if (h, w) != (H, W):
        rooms = F.interpolate(rooms[None], size=(H, W), mode="bilinear", align_corners=False)[0]
        icons = F.interpolate(icons[None], size=(H, W), mode="bilinear", align_corners=False)[0]
    r, i = rooms.argmax(0).numpy(), icons.argmax(0).numpy()
    return {"wall": r == 2, "railing": r == 8, "window": i == 1, "door": i == 2, "shrunk": f < 1}
