"""Smoke test of the self-contained Stage A model (pure PyTorch, no GaussianWorld clone, no CUDA ops, no dataset).

  python scripts/smoke_stageA.py                              # random weights, synthetic image
  python scripts/smoke_stageA.py --weights release/stageA_front_r50_ema_step56000_fp32.safetensors

Builds the 51 M-parameter front-camera model, feeds one synthetic 448x800 image plus a pinhole projection, and prints the
logits shape and the number of occupied voxels in the front wedge. With real weights and a real nuScenes CAM_FRONT frame
(see phone/gwphone/data.py for the exact preprocessing) it gives the Stage A prediction."""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phone"))
from gwphone import model as M            # noqa: E402
from gwphone import geometry as G         # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--weights", default=None, help=".safetensors or .pth state dict")
a = ap.parse_args()

net = M.FrontOccModel().eval()
if a.weights:
    if a.weights.endswith(".safetensors"):
        from safetensors.torch import load_file
        sd = load_file(a.weights)
    else:
        sd = torch.load(a.weights, map_location="cpu", weights_only=False)
        sd = {k.replace("module.", "", 1): v for k, v in sd.get("model", sd).items()}
    print(net.load_state_dict(sd, strict=True))
print("parameters (M):", round(sum(p.numel() for p in net.parameters()) / 1e6, 2))

torch.manual_seed(0)
img = torch.randn(1, 3, G.IMG_H, G.IMG_W)
f = 800.0                                             # pinhole, camera looking along +x of the lidar frame
K = np.array([[f, 0, G.IMG_W / 2, 0], [0, f, G.IMG_H / 2, 0], [0, 0, 1, 0], [0, 0, 0, 1]], np.float32)
lidar2cam = np.array([[0, -1, 0, 0], [0, 0, -1, 1.5], [1, 0, 0, 0], [0, 0, 0, 1]], np.float32)   # x fwd, y left, z up -> cam
proj = torch.from_numpy(K @ lidar2cam)
mask = torch.zeros(*G.GRID, dtype=torch.bool)
mask[100:150, 60:140, :] = True                       # a box in front of the car
with torch.no_grad():
    logits, _ = net(img, proj, mask)
lg = logits[0]
print("logits", tuple(lg.shape), "occupied voxels (class 1..16):", int(((lg.argmax(1) > 0) & (lg.argmax(1) < 17)).sum()))
