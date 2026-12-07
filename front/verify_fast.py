"""Equivalence / speed check for the opt-in fast-training flags (dev tool; small GPU footprint). cwd = GaussianWorld repo, venv python.
 verify_fast.py CKPT OUT_DIR TAG [--samples 8] [--scenes 2]
Process-level flag: FRONT_TF32 (spconv reads SPCONV_ALLOW_TF32 at import). In-process flag: FRONT_GPU_INV (toggled per pass).
For `passes` = [inv0, inv0 again (noise floor), inv1] on the SAME 8 training samples / seeds: loss, per-sample + summed gradient, 2-scene eval mIoU;
gradients are saved to OUT/TAG_<pass>.pt so passes of different processes (TF32 on/off) can be compared with --compare."""
import os
if os.environ.get("FRONT_TF32") == "1": os.environ["SPCONV_ALLOW_TF32"] = "1"
import sys, time, json, argparse, pickle, numpy as np, torch
sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
p = argparse.ArgumentParser(); p.add_argument("ckpt", nargs="?"); p.add_argument("out"); p.add_argument("tag", nargs="?", default="x")
p.add_argument("--samples", type=int, default=8); p.add_argument("--scenes", type=int, default=2); p.add_argument("--config", default="/content/wm0/front/config_front_cached.py")
p.add_argument("--compare", nargs=2, default=None); p.add_argument("--time-reps", type=int, default=12)
a = p.parse_args(); os.makedirs(a.out, exist_ok=True)
def P(*s): print(*s, flush=True)
if a.compare:
    x, y = [torch.load(f"{a.out}/{t}.pt") for t in a.compare]; r = []
    for i, (gx, gy) in enumerate(zip(x["g"], y["g"])):
        r.append(dict(sample=i, loss_x=x["loss"][i], loss_y=y["loss"][i], rel=abs(x["loss"][i] - y["loss"][i]) / abs(x["loss"][i]), cos=float(torch.nn.functional.cosine_similarity(gx, gy, dim=0)),
                      gn_ratio=float(gy.norm() / gx.norm())))
    sx, sy = sum(x["g"]), sum(y["g"])
    P("COMPARE", a.compare, json.dumps(dict(max_loss_rel=max(q["rel"] for q in r), min_cos=min(q["cos"] for q in r), cos_sum=float(torch.nn.functional.cosine_similarity(sx, sy, dim=0)),
                                           min_gn_ratio=min(q["gn_ratio"] for q in r), max_gn_ratio=max(q["gn_ratio"] for q in r), eval_x=x["eval"], eval_y=y["eval"])))
    sys.exit(0)
import front_lib
from mmengine import Config
from utils.iou_eval import IOUEvalBatch
torch.backends.cudnn.benchmark = False; torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True   # as run_front.py (benchmark off: deterministic algo choice for A/B)
if os.environ.get("FRONT_TF32") == "1": torch.set_float32_matmul_precision("high")
cfg = Config.fromfile(a.config)
from model import build_model
from dataset import OPENOCC_DATASET, OPENOCC_DATAWRAPPER, custom_collate_fn
from torch.utils.data import DataLoader
from loss import GPD_LOSS
front_lib.install_cache("/content/cache", 0.5)
def loader(dc, wc, shuffle):
    w = OPENOCC_DATAWRAPPER.build(wc, default_args={'in_dataset': OPENOCC_DATASET.build(dc)})
    return DataLoader(w, batch_size=1, shuffle=shuffle, num_workers=0, collate_fn=custom_collate_fn)
d = pickle.load(open(cfg.val_dataset_config.imageset, "rb")); ks = sorted(d["infos"])[:a.scenes]; d["infos"] = {k: d["infos"][k] for k in ks}
sub = a.out + "/val_sub.pkl"; pickle.dump(d, open(sub, "wb")); vdc = dict(cfg.val_dataset_config); vdc["imageset"] = sub
cfg.model.backbone.init_cfg = None
model = build_model(cfg.model); c = torch.load(a.ckpt, map_location="cpu"); sd = c.get("model", c.get("state_dict", c))
P("load", model.load_state_dict({k.replace("module.", "", 1): v for k, v in sd.items()}, strict=False), "ckpt step", c.get("step"))
model = model.cuda(); loss_func = GPD_LOSS.build(cfg.loss).cuda(); params = [q for q in model.parameters() if q.requires_grad]
np.random.seed(123); torch.manual_seed(123); import random; random.seed(123)
tw = OPENOCC_DATAWRAPPER.build(cfg.train_wrapper_config, default_args={'in_dataset': OPENOCC_DATASET.build(cfg.train_dataset_config)}); batches = []
for i in range(a.samples):
    imgs, metas, label = custom_collate_fn([tw[(i * 997) % len(tw)]]); batches.append((imgs.cuda(), metas, label.cuda()))
vl = loader(vdc, cfg.val_wrapper_config, False); frames = [(i.cuda(), m, l.cuda()) for i, m, l in vl]; P("train samples", len(batches), "val frames", len(frames))
def sync(): torch.cuda.synchronize(); return time.perf_counter()
def one(f, seed):
    imgs, metas, label = f; torch.manual_seed(seed); np.random.seed(seed)
    out = model(imgs=imgs, metas=metas, label=label); loss, ld = loss_func(out)
    for q in params: q.grad = None
    loss.backward(); return float(loss), torch.cat([(q.grad if q.grad is not None else torch.zeros_like(q)).flatten() for q in params]).cpu()
@torch.no_grad()
def ev():
    model.eval(); sem = IOUEvalBatch(18, bs=2, ignore=[0])
    for imgs, metas, label in frames:
        out = model(imgs=imgs, metas=metas, label=label, test_mode=True); pr = out["ce_input"].argmax(1).long(); lb = out["ce_label"].long()
        m = torch.as_tensor(metas[0]["front_mask"]).cuda().flatten(); sem.addBatch(pr.flatten(1)[:, m].cpu(), lb.flatten(1)[:, m].cpu())
    s = sem.getIoU(); return 100 * float(s[:, 1:17].mean(-1)[-1])
for name, inv in (("off", "0"), ("off2", "0"), ("inv", "1")):
    os.environ["FRONT_GPU_INV"] = inv; model.train(); model.backbone.train(); ls, gs = [], []
    for i, f in enumerate(batches): l, g = one(f, i); ls.append(l); gs.append(g)
    e = ev(); torch.save(dict(loss=ls, g=gs, eval=e), f"{a.out}/{a.tag}_{name}.pt"); P("PASS", a.tag, name, "loss", [round(x, 4) for x in ls], "eval_mIoU", round(e, 3))
# interleaved fwd+bwd timing GPU_INV off/on (relative only if GPU is shared)
model.train(); model.backbone.train(); tt = {"0": [], "1": []}
for r in range(a.time_reps + 3):
    for inv in (("0", "1") if r % 2 == 0 else ("1", "0")):
        os.environ["FRONT_GPU_INV"] = inv; t0 = sync(); one(batches[r % len(batches)], r); t1 = sync()
        if r >= 3: tt[inv].append(t1 - t0)
P("TIMING fwd+bwd s (inv off, on)", float(np.mean(tt["0"])), float(np.mean(tt["1"])), "speedup", float(np.mean(tt["0"]) / np.mean(tt["1"])))
