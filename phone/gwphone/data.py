"""Loading the reference dumps written by box_dump.py."""
import json
from pathlib import Path

import numpy as np
import torch

from . import geometry as G

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
DUMPS = DATA / "dumps"
CHECKPOINT = DATA / "model_ema_step56000.pth"
EMPTY, NUM_CLASSES = 17, 18


def info():
    return json.load(open(DUMPS / "info.json"))


def frame(k):
    """dict of numpy arrays for dump frame k, with the mask unpacked to bool (200,200,16)."""
    with np.load(DUMPS / f"frame_{k:03d}.npz") as z:
        d = {name: z[name] for name in z.files}
    d["mask"] = np.unpackbits(d["front_mask"])[: int(np.prod(G.GRID))].reshape(G.GRID).astype(bool)
    return d


def inputs(d, device="cpu"):
    """(img (1,3,448,800), proj (4,4), mask (200,200,16)) for FrontOccModel.forward, built from the raw frame."""
    img = torch.from_numpy(G.preprocess(d["raw_bgr"]))[None].to(device)
    proj = torch.from_numpy(G.projection_matrix(d["lidar2img"], d["img_aug_matrix"])).to(device)
    return img, proj, torch.from_numpy(d["mask"]).to(device)


class Confusion:
    """Occupancy metrics as in run_front.evaluate: mIoU over classes 1..16, geometry IoU of occupied (1..16),
    voxels with label 0 ignored by the semantic score."""
    def __init__(self):
        self.m = np.zeros((NUM_CLASSES, NUM_CLASSES), np.int64)

    def add(self, pred, label):
        self.m += np.bincount(NUM_CLASSES * pred.astype(np.int64) + label.astype(np.int64),
                              minlength=NUM_CLASSES ** 2).reshape(NUM_CLASSES, NUM_CLASSES)

    def scores(self):
        m = self.m.copy()
        geo = m.copy()
        m[:, 0] = 0                                      # ignore label 0 (rows = prediction, cols = label)
        tp = np.diag(m).astype(float)
        union = m.sum(0) + m.sum(1) - tp
        iou = tp / np.maximum(union, 1)
        occ = lambda i: (i > 0) & (i < EMPTY)
        idx = np.arange(NUM_CLASSES)
        po, lo = occ(idx), occ(idx)
        inter = geo[np.ix_(po, lo)].sum()
        un = geo[po].sum() + geo[:, lo].sum() - inter
        return dict(mIoU=100 * float(iou[1:EMPTY].mean()), IoU=100 * float(inter / max(un, 1)))
