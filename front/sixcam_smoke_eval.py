#!/usr/bin/env python3
"""Front-identity smoke: the same checkpoint (EMA weights), 1 val scene, deterministic transforms (wrapper phase='val'), evaluated through (a) the Stage-A
cached front pipeline (FrontSegmentor/FrontLifter/install_cache) and (b) the 6-camera pipeline (SixCamSegmentor/SixCamDataset, cam 0). Compares logits
bit-for-bit and the mIoU. usage (cwd repo, venv python): sixcam_smoke_eval.py CKPT [GPU_FRAC] [NFRAMES]"""
import os, sys, numpy as np, torch
os.environ.setdefault("FRONT_BGR", "1")
sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mmengine import Config
import front_lib, sixcam_lib
from model import build_model
from dataset import OPENOCC_DATASET, OPENOCC_DATAWRAPPER, custom_collate_fn
from utils.iou_eval import IOUEvalBatch
ck = sys.argv[1]; frac = float(sys.argv[2]) if len(sys.argv) > 2 else 0.2; nfr = int(sys.argv[3]) if len(sys.argv) > 3 else 30
torch.cuda.set_per_process_memory_fraction(frac)
def load(cfgp):
    cfg = Config.fromfile(cfgp); m = build_model(cfg.model); c = torch.load(ck, map_location="cpu"); sd = {k.replace("module.", "", 1): v for k, v in c["model"].items()}
    print("load", m.load_state_dict(sd, strict=False)); return cfg, m.cuda().eval()
def run(cfg, m, w):
    outs = []; sem = IOUEvalBatch(18, bs=2, ignore=[0]); geo = IOUEvalBatch(2, bs=2, ignore=[])
    with torch.no_grad():
        for i in range(nfr):
            imgs, metas, label = custom_collate_fn([w[i]]); out = m(imgs=imgs.cuda(), metas=metas, label=label.cuda(), test_mode=True)
            pr = out["ce_input"].argmax(1).long(); lb = out["ce_label"].long(); mk = torch.as_tensor(metas[0]["front_mask"]).cuda().flatten()
            outs.append(out["ce_input"].float().cpu()); sem.addBatch(pr.flatten(1)[:, mk].cpu(), lb.flatten(1)[:, mk].cpu())
    return outs, float(sem.getIoU()[-1, 1:17].mean())
scene_pkl = "data/front_infos_val.pkl"
# (a) Stage-A cached path
cfg, m = load("/content/wm0/front/config_front_cached.py"); front_lib.install_cache("/content/cache", 0.5)
import pickle; d = pickle.load(open(scene_pkl, "rb")); k = sorted(d["infos"])[0]; d["infos"] = {k: d["infos"][k]}; pickle.dump(d, open("/content/work6/chk/one_front.pkl", "wb"))
ds = OPENOCC_DATASET.build(dict(type="NuScenes_Scene_SurroundOcc_Dataset", data_path="data/nuscenes/", num_frames=1, offset=0, imageset="/content/work6/chk/one_front.pkl", phase="val"))
wa = OPENOCC_DATAWRAPPER.build(dict(type="FrontWrapper", final_dim=[448, 800], resize_lim=[1., 1.], flip=False, phase="val"), default_args={"in_dataset": ds})
oa, ma = run(cfg, m, wa); print("cached front pipeline: frames", len(oa), "mIoU", ma); del m; torch.cuda.empty_cache()
open("/content/work6/chk/smoke_front_a.txt", "w").write(str(ma)); torch.save(oa, "/content/work6/chk/smoke_front_a.pt")
