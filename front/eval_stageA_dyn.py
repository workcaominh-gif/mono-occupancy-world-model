"""Standalone Stage A eval with dynamic metrics. cwd = GaussianWorld repo (venv python, env as in /content/jobs/wmB/env.sh).
usage: eval_stageA_dyn.py CKPT OUT.json --scenes 20|150 [--config config_front_dyn.py] [--jitter] [--mem-frac 0.15] [--limit-frames N]
Clean val transform (no photometric jitter) unless --jitter (= the legacy eval that produced 20.38). Scores the front wedge, label != 0, last returned layer."""
import os, sys, json, pickle, argparse, numpy as np, torch
sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
p = argparse.ArgumentParser(); p.add_argument("ckpt"); p.add_argument("out"); p.add_argument("--scenes", type=int, default=20)
p.add_argument("--config", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "config_front_dyn.py")); p.add_argument("--jitter", action="store_true")
p.add_argument("--cache", default="/content/cache"); p.add_argument("--workers", type=int, default=4); p.add_argument("--mem-frac", type=float, default=0); p.add_argument("--limit-frames", type=int, default=0)
a = p.parse_args()
if a.mem_frac: torch.cuda.set_per_process_memory_fraction(a.mem_frac)
from mmengine import Config
import front_lib, stageA_dyn_lib as dl
from model import build_model
from dataset import OPENOCC_DATASET, OPENOCC_DATAWRAPPER, custom_collate_fn
from torch.utils.data import DataLoader
cfg = Config.fromfile(a.config)
if a.jitter: cfg.val_wrapper_config.phase = "train"
front_lib.install_cache(a.cache, 0.5)
src = cfg.val_dataset_config.imageset; d = pickle.load(open(src, "rb"))
ks = sorted(d["infos"])[:a.scenes]; d["infos"] = {k: d["infos"][k] for k in ks}; sub = a.out + ".val_sub.pkl"; pickle.dump(d, open(sub, "wb")); cfg.val_dataset_config.imageset = sub
w = OPENOCC_DATAWRAPPER.build(cfg.val_wrapper_config, default_args={'in_dataset': OPENOCC_DATASET.build(cfg.val_dataset_config)})
if a.limit_frames: w = torch.utils.data.Subset(w, range(0, len(w), max(1, len(w) // a.limit_frames))[:a.limit_frames])
vl = DataLoader(w, batch_size=1, shuffle=False, num_workers=a.workers, collate_fn=custom_collate_fn, pin_memory=True)
cfg.model.backbone.init_cfg = None; model = build_model(cfg.model)
c = torch.load(a.ckpt, map_location="cpu"); sd = c.get("model", c.get("state_dict", c)); sd = {k.replace("module.", "", 1): v for k, v in sd.items()}
print("load", model.load_state_dict(sd, strict=False), "ckpt step", c.get("step"), flush=True)
model = model.cuda().eval(); res = dl.evaluate_dyn(model, vl, os.path.basename(a.out), print)
res.update(ckpt=a.ckpt, ckpt_step=c.get("step"), scenes=a.scenes, jitter=a.jitter); json.dump(res, open(a.out, "w"), indent=1); os.remove(sub)
