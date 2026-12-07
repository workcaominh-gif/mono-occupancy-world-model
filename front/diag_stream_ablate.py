"""Diagnostic (no training): streaming ablations + recurrent-state statistics. cwd = GaussianWorld repo.
 python diag_stream_ablate.py CONFIG CKPT [--ema] [--scenes 4] [--tag name] [--out f.json]
Modes per frame index bin: single (history None), stream, stream_nofeat (carried instance feature replaced by the prior's zeros),
reset4 (history dropped every 4 frames). Also: per-bin stats of the carried Gaussians (scale logit, max semantic, opacity logit) and fill_num (fresh slots/frame)."""
import os, sys, json, argparse, pickle, numpy as np, torch
sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
p = argparse.ArgumentParser(); p.add_argument("config"); p.add_argument("ckpt"); p.add_argument("--scenes", type=int, default=4); p.add_argument("--cache", default="/content/cache")
p.add_argument("--scale", type=float, default=0.5); p.add_argument("--work", default="/content/work/stageB_diag/ev2"); p.add_argument("--out", default=""); p.add_argument("--ema", action="store_true")
p.add_argument("--gpu-frac", type=float, default=0.15); p.add_argument("--modes", default="single,stream,stream_nofeat,reset4")
a = p.parse_args(); torch.cuda.set_per_process_memory_fraction(a.gpu_frac)
from mmengine import Config
import front_lib, stream_eval_lib as sl
from model import build_model
from dataset import OPENOCC_DATASET, OPENOCC_DATAWRAPPER, custom_collate_fn
from torch.utils.data import DataLoader
cfg = Config.fromfile(a.config); os.makedirs(a.work, exist_ok=True); front_lib.install_cache(a.cache, a.scale)
model = build_model(cfg.model); c = torch.load(a.ckpt, map_location="cpu")
sd = (c["ema"] if a.ema and c.get("ema") is not None else c.get("model", c.get("state_dict", c))); sd = {k.replace("module.", "", 1): v for k, v in sd.items()}
msd = model.state_dict(); print("load", model.load_state_dict({k: v for k, v in sd.items() if k in msd and msd[k].shape == v.shape}, strict=False), "step", c.get("step"))
model = model.cuda().eval()
d = pickle.load(open(cfg.val_dataset_config.imageset, "rb")); ks = sorted(d["infos"]); ks = ks[::max(1, len(ks) // a.scenes)][:a.scenes]; d["infos"] = {k: d["infos"][k] for k in ks}; pickle.dump(d, open(a.work + "/val_sub.pkl", "wb"))
vdc = dict(cfg.val_dataset_config); vdc["imageset"] = a.work + "/val_sub.pkl"
w = OPENOCC_DATAWRAPPER.build(cfg.val_wrapper_config, default_args={'in_dataset': OPENOCC_DATASET.build(vdc)})
vl = DataLoader(w, batch_size=1, shuffle=False, num_workers=2, collate_fn=custom_collate_fn)
dev = torch.device("cuda"); modes = a.modes.split(","); BINS = sl.BINS; names = sl.BIN_NAMES
cm = {m: [torch.zeros(18, 18, dtype=torch.long, device=dev) for _ in BINS] for m in modes}
st = {b: dict(scale=[], semmax=[], opa=[], fill=[], n=0) for b in names}
with torch.no_grad():
    for imgs, metas, label in vl:
        imgs, label = imgs.cuda(), label.cuda(); n = imgs.shape[1]
        masks = [torch.as_tensor(metas[0][i][0]["front_mask"], device=dev) for i in range(n)]
        for mode in modes:
            h = None
            for i in range(n):
                np.random.seed(1000 + i)
                hh = h
                if mode == "single": hh = None
                elif mode == "reset4" and i % 4 == 0: hh = None
                elif mode == "stream_nofeat" and h is not None: hh = [h[0], torch.zeros_like(h[1])]
                out = model(imgs=imgs[:, i], metas=metas[0][i], label=label[:, i:i + 1], history_anchor=hh); h = out["history_anchor"]
                bi = [b for b, (lo, hi) in enumerate(BINS) if lo <= min(i, 39) < hi][0]
                cm[mode][bi] += sl.cmat(sl._pred(out, masks[i]), label[0, i].long())
                if mode == "stream":
                    A = h[0][0, 0]; s_ = st[names[bi]]; s_["n"] += 1
                    s_["scale"].append(float(A[:, 3:6].mean())); s_["semmax"].append(float(torch.nn.functional.softplus(A[:, 11:28]).max(-1)[0].mean())); s_["opa"].append(float(A[:, 10].mean()))
                    s_["fill"].append(metas[0][i][0].get("fill_num", -1))
R = {m: {names[b]: sl.stats(cm[m][b])["miou"] for b in range(len(BINS))} for m in modes}
R["all"] = {m: sl.stats(sum(cm[m]))["miou"] for m in modes}
R["state"] = {b: {k: (float(np.mean(v)) if len(v) else None) for k, v in s_.items() if k != "n"} for b, s_ in st.items()}
f = lambda x: "  n/a" if x is None else f"{100 * x:5.1f}"
print("bins:", names)
for m in modes: print(f"{m:14s}", " | ".join(f(R[m][b]) for b in names), "| all", f(R["all"][m]))
for b in names: print("state", b, {k: (round(v, 3) if v is not None else None) for k, v in R["state"][b].items()})
if a.out: json.dump(R, open(a.out, "w"))
