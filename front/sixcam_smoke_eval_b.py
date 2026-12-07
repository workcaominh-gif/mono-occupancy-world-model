#!/usr/bin/env python3
"""second half of the front-identity smoke (separate process: install_cache monkeypatches the dataset classes globally). See sixcam_smoke_eval.py."""
import os, sys, pickle, numpy as np, torch
os.environ.setdefault("FRONT_BGR", "1")
sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mmengine import Config
import front_lib, sixcam_lib
from model import build_model
from dataset import OPENOCC_DATAWRAPPER, custom_collate_fn
from utils.iou_eval import IOUEvalBatch
ck = sys.argv[1]; frac = float(sys.argv[2]) if len(sys.argv) > 2 else 0.2; nfr = int(sys.argv[3]) if len(sys.argv) > 3 else 30
torch.cuda.set_per_process_memory_fraction(frac)
cfg = Config.fromfile("/content/wm6/front/config_front_6cam.py"); m = build_model(cfg.model); c = torch.load(ck, map_location="cpu"); sd = {k.replace("module.", "", 1): v for k, v in c["model"].items()}
print("load", m.load_state_dict(sd, strict=False)); m = m.cuda().eval()
d = pickle.load(open("/content/work6/data/sixcam_infos_val.pkl", "rb")); k = sorted(d["infos"])[0]; d["infos"] = {k: d["infos"][k]}; pickle.dump(d, open("/content/work6/chk/one_six.pkl", "wb"))
ds = sixcam_lib.SixCamDataset(data_path="data/nuscenes/", num_frames=1, offset=0, imageset="/content/work6/chk/one_six.pkl", phase="val", cams=[0], scale=0.5)
w = front_lib.FrontWrapper(ds, final_dim=[448, 800], resize_lim=[1., 1.], flip=False, phase="val")
oa = torch.load("/content/work6/chk/smoke_front_a.pt"); ma = float(open("/content/work6/chk/smoke_front_a.txt").read())
sem = IOUEvalBatch(18, bs=2, ignore=[0]); eq = 0; mx = 0.0
with torch.no_grad():
    for i in range(nfr):
        imgs, metas, label = custom_collate_fn([w[i]]); out = m(imgs=imgs.cuda(), metas=metas, label=label.cuda(), test_mode=True)
        x = out["ce_input"].float().cpu(); eq += int(torch.equal(x, oa[i])); mx = max(mx, float((x - oa[i]).abs().max()))
        mk = torch.as_tensor(metas[0]["front_mask"]).cuda().flatten(); sem.addBatch(out["ce_input"].argmax(1).long().flatten(1)[:, mk].cpu(), out["ce_label"].long().flatten(1)[:, mk].cpu())
mb = float(sem.getIoU()[-1, 1:17].mean())
print(f"6cam pipeline mIoU {mb:.6f} vs cached front pipeline {ma:.6f}; frames bit-identical logits {eq}/{nfr}; max |diff| {mx:.3g}")
