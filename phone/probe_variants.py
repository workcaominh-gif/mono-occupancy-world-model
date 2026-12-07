"""No-retraining probes of cheaper phone variants, scored on the dumped val frames with the PyTorch replica.

  .venv/bin/python probe_variants.py [--frames 40]

base            the model as trained (4 encoder iterations, 3800 Gaussians, cube radius from 5 x scale)
iters3, iters2  stop the encoder after 3 / 2 iterations (iteration 3 has its own training loss; iteration 2 has none)
radius_x4/x3    smaller splat neighbourhood (scale multiplier 4 / 3 instead of 5)
gauss50/75      keep a random 50 / 75 % of the 3800 anchors through the whole encoder and head
None of these is retrained: the numbers are lower bounds for a retrained variant."""
import argparse
import json

import numpy as np
import torch

from gwphone import data, model as M, ops
from gwphone.geometry import IMG_H, IMG_W, VOXEL


def head_logits(net, anchor, mask, multiplier=5.0):
    flat = mask.flatten()
    xyz = net.head.gt_xyz.reshape(-1, 3)[flat]
    index = torch.full((flat.numel(),), -1, dtype=torch.long)
    index[flat] = torch.arange(xyz.shape[0])
    return ops.splat(xyz, index, voxel=VOXEL, scale_multiplier=multiplier, **net.head.gaussians(anchor))


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--frames", type=int, default=40)
    a = p.parse_args()
    torch.set_num_threads(6)
    net = M.load(data.CHECKPOINT)
    full = net.lifter.anchor.detach().clone()
    rng = np.random.RandomState(0)
    subsets = {f"gauss{q}": torch.from_numpy(np.sort(rng.choice(len(full), len(full) * q // 100, replace=False))) for q in (50, 75)}
    conf = {}
    add = lambda n, logits, lab: conf.setdefault(n, data.Confusion()).add(logits.argmax(1).numpy().astype(np.uint8), lab)
    for k in range(a.frames):
        d = data.frame(k)
        img, proj, mask = data.inputs(d)
        lab = d["label"][d["mask"]]
        feats = [f[0] for f in net.features(img)]
        wh = proj.new_tensor([float(IMG_W), float(IMG_H)])
        trace = {}
        preds = net.encoder(full, feats, proj, wh, trace=trace)
        add("base", head_logits(net, preds[-1], mask), lab)
        add("iters3", head_logits(net, trace["enc14_refine"], mask), lab)
        add("iters2", head_logits(net, trace["enc09_refine"], mask), lab)
        add("radius_x4", head_logits(net, preds[-1], mask, 4.0), lab)
        add("radius_x3", head_logits(net, preds[-1], mask, 3.0), lab)
        for name, idx in subsets.items():
            add(name, head_logits(net, net.encoder(full[idx], feats, proj, wh)[-1], mask), lab)
        print("frame", k, flush=True)
    out = {n: c.scores() for n, c in conf.items()}
    for n, s in out.items():
        print(f"{n:10s} mIoU {s['mIoU']:6.3f}  IoU {s['IoU']:6.3f}")
    json.dump(dict(frames=a.frames, variants=out), open(data.ROOT / "results/variant_probes.json", "w"), indent=1)


if __name__ == "__main__":
    main()
