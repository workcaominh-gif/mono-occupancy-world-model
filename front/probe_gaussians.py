"""'Half the Gaussians' probe: NO training. Evaluate one Stage-A checkpoint on the same 20 val scenes / same metric as run_front.py's evaluate()
with only a random subset of the 3,800 Gaussians kept. cwd = GaussianWorld repo (venv python), PYTHONPATH=repo, FRONT_BGR=1, FRONT_AMP=bf16.
 probe_gaussians.py CONFIG CKPT OUT [--max-frames N] [--eval-scenes 20] [--variants all|base,enc50s0,...] [--time-cap 2400]
Variants (name = <where><keep%>s<seed>):
  base     all anchors, untouched (must reproduce the logged eval)
  enc50s0 / enc50s1 / enc75s0   anchors sub-sampled right after the lifter -> fewer Gaussians through the WHOLE forward pass (encoder + head)
  head50s0 / head50s1 / head75s0  the full-size encoder runs first; the dropped Gaussians are only excluded at the head (splat aggregation)
All variants are scored on the same frames in one pass (each batch is loaded once). ms/frame = synchronised GPU forward only (no data loading);
the GPU is shared with training when run alongside it, so treat ms as indicative."""
import sys, os, time, json, argparse, pickle, numpy as np, torch
sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mmengine import Config
import front_lib
from utils.iou_eval import IOUEvalBatch
p = argparse.ArgumentParser()
p.add_argument("config"); p.add_argument("ckpt"); p.add_argument("out")
p.add_argument("--eval-scenes", type=int, default=20); p.add_argument("--max-frames", type=int, default=0)
p.add_argument("--cache", default="/content/cache"); p.add_argument("--scale", type=float, default=0.5); p.add_argument("--workers", type=int, default=3)
p.add_argument("--variants", default="all"); p.add_argument("--time-cap", type=float, default=2400.0, help="seconds; stop scoring new frames after this and mark the result truncated")
p.add_argument("--warmup", type=int, default=2)
a = p.parse_args()
torch.backends.cudnn.benchmark = True; torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
os.makedirs(a.out, exist_ok=True)
CLASSES = ["barrier", "bicycle", "bus", "car", "construction_vehicle", "motorcycle", "pedestrian", "traffic_cone", "trailer", "truck",
           "driveable_surface", "other_flat", "sidewalk", "terrain", "manmade", "vegetation"]
ALL = [("base", None, 1.0, 0), ("enc50s0", "enc", .5, 0), ("enc50s1", "enc", .5, 1), ("enc75s0", "enc", .75, 0),
       ("head50s0", "head", .5, 0), ("head50s1", "head", .5, 1), ("head75s0", "head", .75, 0)]
VAR = ALL if a.variants == "all" else [v for v in ALL if v[0] in a.variants.split(",")]
def log(*s):
    m = " ".join(str(x) for x in s); print(m, flush=True); open(a.out + "/probe_log.txt", "a").write(m + "\n")

cfg = Config.fromfile(a.config)
cfg.val_loader_config['num_workers'] = a.workers; cfg.val_loader_config['batch_size'] = 1
log("cache", front_lib.install_cache(a.cache, a.scale)["n"], "images, scale", a.scale)
d = pickle.load(open(cfg.val_dataset_config.imageset, "rb")); ks = sorted(d["infos"])[:a.eval_scenes]; d["infos"] = {k: d["infos"][k] for k in ks}   # == run_front.subset_pkl
sub = a.out + "/val_sub.pkl"; pickle.dump(d, open(sub, "wb")); cfg.val_dataset_config.imageset = sub
from model import build_model
from dataset import OPENOCC_DATASET, OPENOCC_DATAWRAPPER, custom_collate_fn
from torch.utils.data import DataLoader
lc = cfg.val_loader_config
w = OPENOCC_DATAWRAPPER.build(cfg.val_wrapper_config, default_args={'in_dataset': OPENOCC_DATASET.build(cfg.val_dataset_config)})
vl = DataLoader(w, batch_size=1, shuffle=False, num_workers=lc['num_workers'], collate_fn=custom_collate_fn, pin_memory=True,
                persistent_workers=lc['num_workers'] > 0, prefetch_factor=4 if lc['num_workers'] > 0 else None)
cfg.model.backbone.init_cfg = None                      # weights come from the checkpoint
model = build_model(cfg.model)
ck = torch.load(a.ckpt, map_location="cpu"); sd = ck.get("model", ck.get("state_dict", ck)); sd = {k.replace("module.", "", 1): v for k, v in sd.items()}
log("LOAD", a.ckpt, "ckpt step", ck.get("step"), "ckpt mIoU_pts", ck.get("mIoU_pts"), model.load_state_dict(sd, strict=True))
model = model.cuda().eval(); G = cfg.model.lifter.num_anchor

# ---- the switch: one mutable state, two thin wrappers (instance attributes; the model classes are untouched)
ST = dict(mode=None, idx=None)
_lf, _hf = model.lifter.forward, model.head.forward
def lifter_fwd(*args, **kw):
    anc = _lf(*args, **kw)
    return anc[:, ST["idx"]] if ST["mode"] == "enc" else anc            # (B, G', C): fewer anchors through encoder + head
def head_fwd(anchors, label, output_dict):
    if ST["mode"] == "head": anchors = anchors[:, :, ST["idx"]]          # (B, L, G', C): encoder ran on all G, aggregation sees only the kept ones
    return _hf(anchors=anchors, label=label, output_dict=output_dict)
model.lifter.forward = lifter_fwd; model.head.forward = head_fwd
def keep_idx(frac, seed):
    g = torch.Generator().manual_seed(seed); k = int(round(frac * G))
    return torch.randperm(G, generator=g)[:k].sort().values.cuda()
SPEC = {}
for name, mode, frac, seed in VAR: SPEC[name] = dict(mode=mode, idx=None if mode is None else keep_idx(frac, seed), frac=frac, seed=seed, kept=G if mode is None else int(round(frac * G)))
sem = {n: IOUEvalBatch(18, bs=2, ignore=[0]) for n in SPEC}; geo = {n: IOUEvalBatch(2, bs=2, ignore=[]) for n in SPEC}
tms = {n: [] for n in SPEC}

@torch.no_grad()
def run_one(name, imgs, metas, label, score=True):
    ST.update(mode=SPEC[name]["mode"], idx=SPEC[name]["idx"])
    torch.cuda.synchronize(); t0 = time.perf_counter()
    out = model(imgs=imgs, metas=metas, label=label, test_mode=True)         # verbatim run_front.evaluate call
    torch.cuda.synchronize(); dt = (time.perf_counter() - t0) * 1000
    if not score: return
    tms[name].append(dt)
    pr = out["ce_input"].argmax(1).long(); lb = out["ce_label"].long()
    mm_ = metas[0]["front_mask"]; mm_ = mm_[out["front_box"]] if out.get("front_box") is not None else mm_
    m = torch.as_tensor(mm_).cuda().flatten(); pr, lb = pr.flatten(1)[:, m].cpu(), lb.flatten(1)[:, m].cpu()
    sem[name].addBatch(pr, lb); geo[name].addBatch(((pr > 0) & (pr < 17)).long(), ((lb > 0) & (lb < 17)).long())

def summarise(n_frames, truncated):
    res = dict(ckpt=a.ckpt, ckpt_step=ck.get("step"), ckpt_logged_mIoU_pts=ck.get("mIoU_pts"), frames=n_frames, eval_scenes=a.eval_scenes, anchors_full=G, truncated=truncated, variants={})
    for n, sp in SPEC.items():
        s = sem[n].getIoU(); g = geo[n].getIoU(); t = tms[n]
        res["variants"][n] = dict(mode=sp["mode"] or "none", keep_frac=sp["frac"], seed=sp["seed"], gaussians_kept=sp["kept"],
            mIoU_pts=float(s[-1, 1:17].mean()) * 100, mIoU=[float(x) for x in s[:, 1:17].mean(-1)], IoU=[float(x) for x in g[:, 1]], IoU_pts=float(g[-1, 1]) * 100,
            per_class_last={c: float(x) * 100 for c, x in zip(CLASSES, s[-1, 1:17])}, ms_per_frame=float(np.mean(t)) if t else None, ms_median=float(np.median(t)) if t else None)
    b = res["variants"].get("base")
    if b and ck.get("mIoU_pts") is not None: res["base_vs_logged_mIoU_pts_diff"] = b["mIoU_pts"] - float(ck["mIoU_pts"])
    json.dump(res, open(a.out + "/probe_results.json", "w"), indent=1)
    L = [f"# Half-the-Gaussians probe (no training)\n", f"checkpoint `{a.ckpt}` (step {ck.get('step')}, logged best mIoU {ck.get('mIoU_pts')}), {n_frames} frames of the {a.eval_scenes}-scene val subset"
         + (" (TRUNCATED by time cap)" if truncated else "") + f"; {G} Gaussians in the full model. `enc` = removed before the encoder (fewer anchors through the whole pass); `head` = encoder ran on all, removed only at the splat aggregation. ms/frame = GPU forward, GPU shared with training.\n",
         "| variant | where | kept | mIoU % | d vs base | IoU % | ms/frame |", "|---|---|---|---|---|---|---|"]
    for n, r in res["variants"].items():
        L.append(f"| {n} | {r['mode']} | {r['gaussians_kept']} ({r['keep_frac']:.0%}) | {r['mIoU_pts']:.2f} | {r['mIoU_pts'] - b['mIoU_pts']:+.2f} | {r['IoU_pts']:.2f} | {r['ms_per_frame']:.1f} |" if b and r["ms_per_frame"] else f"| {n} | - | - | - | - | - | - |")
    L += ["", "Per-class IoU %:", "", "| class | " + " | ".join(res["variants"]) + " |", "|---|" + "---|" * len(res["variants"])]
    for c in CLASSES: L.append(f"| {c} | " + " | ".join(f"{r['per_class_last'][c]:.1f}" for r in res["variants"].values()) + " |")
    open(a.out + "/probe_results.md", "w").write("\n".join(L) + "\n"); return res

t_start = time.time(); n = 0; truncated = False
for imgs, metas, label in vl:
    imgs, label = imgs.cuda(), label.cuda()
    if n == 0:
        for nm in SPEC:
            for _ in range(a.warmup): run_one(nm, imgs, metas, label, score=False)
    for nm in SPEC: run_one(nm, imgs, metas, label)
    n += 1
    if n % 50 == 0: log(f"frame {n} elapsed {time.time() - t_start:.0f}s  " + " ".join(f"{k}={float(sem[k].getIoU()[-1, 1:17].mean()) * 100:.2f}" for k in SPEC))
    if a.max_frames and n >= a.max_frames: break
    if time.time() - t_start > a.time_cap: truncated = True; log("TIME CAP hit, stopping at frame", n); break
res = summarise(n, truncated)
log("DONE frames", n, "seconds", round(time.time() - t_start), json.dumps({k: [round(v["mIoU_pts"], 2), round(v["ms_per_frame"], 1)] for k, v in res["variants"].items()}))
