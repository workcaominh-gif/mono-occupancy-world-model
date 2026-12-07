#!/usr/bin/env python3
"""FlashOcc (BEVDetOCC R50, mmdet3d naming) -> our mmdet ResNet-50 backbone. FlashOcc's backbone IS mmdet ResNet ('img_backbone.*'), so the map
is a prefix strip; neck/head/view-transformer/bev-encoder keys are NOT used. Verifies strict load into our backbone config + a feature check.
usage (venv python): convert_flashocc_r50.py CKPT OUT.pth [IMAGE.jpg]"""
import sys, torch, numpy as np
from mmdet.models.backbones import ResNet
src, out = sys.argv[1], sys.argv[2]; img = sys.argv[3] if len(sys.argv) > 3 else None
c = torch.load(src, map_location="cpu"); sd = c.get("state_dict", c)
bb = {k[len("img_backbone."):]: v for k, v in sd.items() if k.startswith("img_backbone.")}
cfg = dict(depth=50, num_stages=4, out_indices=(0, 1, 2, 3), frozen_stages=1, norm_cfg=dict(type="BN2d", requires_grad=False), norm_eval=True, style="pytorch", with_cp=False)
net = ResNet(**cfg); r = net.load_state_dict(bb, strict=True)
nconv = sum(1 for k in bb if k.endswith("conv1.weight") or k.endswith("conv2.weight") or k.endswith("conv3.weight") or k.endswith("downsample.0.weight")) 
print("src keys", len(sd), "backbone keys", len(bb), "convs", nconv, "(+stem conv1 counted)", "missing", list(r.missing_keys), "unexpected", list(r.unexpected_keys))
assert len(net.state_dict()) == len(bb) and not r.missing_keys and not r.unexpected_keys
torch.save(dict(state_dict=bb, note="FlashOcc M0 img_backbone, prefix stripped; mean 123.675/116.28/103.53 std 58.395/57.12/57.375 RGB"), out); print("saved", out)
if img:
    import cv2
    imb = cv2.resize(cv2.imread(img), (800, 450))[:448].astype(np.float32)   # BGR (what mmcv.imread / our cache gives)
    def mk(a): return torch.from_numpy((a - [123.675, 116.28, 103.53]) / [58.395, 57.12, 57.375]).permute(2, 0, 1)[None].float().contiguous()
    xs = dict(BGRorder=mk(imb), RGBorder=mk(np.ascontiguousarray(imb[:, :, ::-1])))
    imn = ResNet(**cfg); imn.init_cfg = dict(type="Pretrained", checkpoint="torchvision://resnet50"); imn.init_weights()
    for nm, m in (("flashocc", net), ("imagenet", imn)):
        m.eval()
        for xn, x in xs.items():
            with torch.no_grad(): fs = m(x)
            print(nm, xn, [(tuple(f.shape), "mean", round(float(f.mean()), 3), "std", round(float(f.std()), 3), "max", round(float(f.abs().max()), 1), "finite", bool(torch.isfinite(f).all()), "zero", round(float((f == 0).float().mean()), 3)) for f in fs])
