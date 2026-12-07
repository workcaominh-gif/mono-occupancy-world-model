"""Diagnostic (read-only, no training): is the Gaussian ego-warp (future_decoder) consistent with the grid ego-warp baseline of stream_eval_lib?
 cwd = GaussianWorld repo, venv python, GPU_FRAC set. python diag_warp.py CONFIG CKPT [--scenes 2] [--ema] [--out f.json]
Per scene, after STARTS frames of normal streaming (camera on): for k=0..5 compare, vs GT
  ctrl   = the normal stream prediction (camera on)
  grid   = egowarp_t of the last predicted map (stream_eval_lib 'warp' baseline)
  gwarp  = history Gaussians moved by future_decoder.warp_anchor ONLY (encoder skipped, fill anchors dropped, i.e. nothing new appears) -> head
  gwarp_fill = same but with the prior-fill anchors kept (their random prior semantics, unmuted)
  gwarp_inv  = control: same as gwarp but with the INVERSE pose (cur->prev); must be much worse if direction matters
  gwarp_rot  = gwarp + the ego rotation applied to the Gaussian quaternions (not done upstream)
  enc_blk    = existing blackout 'model' path (warp + encoder with zero image evidence)
plus voxel agreement gwarp vs grid (fraction equal among voxels occupied in either)."""
import os, sys, json, argparse, pickle, numpy as np, torch
sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
p = argparse.ArgumentParser(); p.add_argument("config"); p.add_argument("ckpt"); p.add_argument("--scenes", type=int, default=2); p.add_argument("--cache", default="/content/cache")
p.add_argument("--scale", type=float, default=0.5); p.add_argument("--work", default="/content/work/stageB_diag/ev"); p.add_argument("--out", default=""); p.add_argument("--ema", action="store_true")
p.add_argument("--gpu-frac", type=float, default=0.15); p.add_argument("--starts", default="10,20"); p.add_argument("--nb", type=int, default=6)
a = p.parse_args()
torch.cuda.set_per_process_memory_fraction(a.gpu_frac)
from mmengine import Config
import front_lib, stream_eval_lib as sl, demo_v00 as dm
from model import build_model
from dataset import OPENOCC_DATASET, OPENOCC_DATAWRAPPER, custom_collate_fn
from torch.utils.data import DataLoader
cfg = Config.fromfile(a.config); os.makedirs(a.work, exist_ok=True); front_lib.install_cache(a.cache, a.scale)
model = build_model(cfg.model); c = torch.load(a.ckpt, map_location="cpu")
sd = (c["ema"] if a.ema and c.get("ema") is not None else c.get("model", c.get("state_dict", c))); sd = {k.replace("module.", "", 1): v for k, v in sd.items()}
msd = model.state_dict(); print("load", model.load_state_dict({k: v for k, v in sd.items() if k in msd and msd[k].shape == v.shape}, strict=False), "step", c.get("step"), "ema" if a.ema else "raw")
model = model.cuda().eval()
d = pickle.load(open(cfg.val_dataset_config.imageset, "rb")); d["infos"] = {k: d["infos"][k] for k in sorted(d["infos"])[:a.scenes]}; pickle.dump(d, open(a.work + "/val_sub.pkl", "wb"))
vdc = dict(cfg.val_dataset_config); vdc["imageset"] = a.work + "/val_sub.pkl"
w = OPENOCC_DATAWRAPPER.build(cfg.val_wrapper_config, default_args={'in_dataset': OPENOCC_DATASET.build(vdc)})
vl = DataLoader(w, batch_size=1, shuffle=False, num_workers=2, collate_fn=custom_collate_fn)
dev = torch.device("cuda"); NB = a.nb; STARTS = [int(x) for x in a.starts.split(",")]
KEYS = ("ctrl", "grid", "gwarp", "gwarp_fill", "gwarp_inv", "gwarp_rot", "enc_blk", "frozen")
cm = {k: [torch.zeros(18, 18, dtype=torch.long, device=dev) for _ in range(NB)] for k in KEYS}
agree = [[0, 0] for _ in range(NB)]
EMPTY = sl.EMPTY

def quat_mul(q1, q2):   # (w,x,y,z)
    w1, x1, y1, z1 = q1.unbind(-1); w2, x2, y2, z2 = q2.unbind(-1)
    return torch.stack([w1*w2 - x1*x2 - y1*y2 - z1*z2, w1*x2 + x1*w2 + y1*z2 - z1*y2, w1*y2 - x1*z2 + y1*w2 + z1*x2, w1*z2 + x1*y2 - y1*x2 + z1*w2], -1)
def mat2quat(R):
    R = R.double(); t = R[0, 0] + R[1, 1] + R[2, 2]
    w = torch.sqrt(torch.clamp(1 + t, min=1e-12)) / 2
    return torch.stack([w, (R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w)]).float()

@torch.no_grad()
def warp_only(hist, metas, mode):
    """upstream warp_anchor on the history; mode plain|rot|inv drop the prior-fill anchors (nothing new appears), fill keeps them.
    returns (anchors (1,G,C), instance feats (1,G,D))"""
    prev_anchor, inst = hist
    m = metas
    if mode == "inv":   # swap prev/cur poses -> inverse motion (control)
        l2g = np.array(metas[0]["lidar2global"]); m = [dict(metas[0])]; m[0]["lidar2global"] = l2g[::-1].copy()
    wa, wi = model.future_decoder.warp_anchor(prev_anchor, m, inst)
    if mode != "fill":
        n = wa.shape[1] - m[0]["fill_num"]; wa = wa[:, :n].clone(); wi = wi[:, :n].clone()
    if mode == "rot":   # also rotate the Gaussian orientations by the ego rotation (upstream does not)
        l2g = torch.tensor(np.array(metas[0]["lidar2global"]), dtype=torch.float32, device=dev); T = torch.linalg.inv(l2g[1]) @ l2g[0]
        q = mat2quat(T[:3, :3]).to(dev); wa[..., 6:10] = torch.nn.functional.normalize(quat_mul(q.expand_as(wa[..., 6:10]), wa[..., 6:10]), dim=-1)
    return wa, wi

@torch.no_grad()
def decode(anc, lab, mask):
    model.head.mask = mask; model.head.box = None
    out = model.head(anchors=anc, label=lab.long().repeat(1, anc.shape[1], 1, 1, 1), output_dict={})
    return out["ce_input"].argmax(1)[-1]

with torch.no_grad():
    for si, (imgs, metas, label) in enumerate(vl):
        imgs, label = imgs.cuda(), label.cuda(); n = imgs.shape[1]
        masks = [torch.as_tensor(metas[0][i][0]["front_mask"], device=dev) for i in range(n)]
        l2g = [np.array(metas[0][i][0]["lidar2global"][1]) if "lidar2global" in metas[0][i][0] else None for i in range(n)]
        h = None; preds = []; snaps = {}
        for i in range(n):
            if i in STARTS and i + NB <= n: snaps[i] = (h[0].clone(), h[1].clone())
            np.random.seed(1000 + i)
            out = model(imgs=imgs[:, i], metas=metas[0][i], label=label[:, i:i + 1], history_anchor=h); h = out["history_anchor"]
            preds.append(sl._pred(out, masks[i]))
        print(f"scene {si}: {n} frames, starts {list(snaps)}", flush=True)
        dummy = torch.full((1, 1) + sl.GRID, EMPTY, dtype=torch.long, device=dev)
        for s, hb in snaps.items():
            last, l2g_last = preds[s - 1], l2g[s - 1]
            hg = {m_: (hb[0].clone(), hb[1].clone()) for m_ in ("plain", "fill", "inv", "rot", "blk")}
            for k in range(NB):
                j = s + k; lb = label[0, j].long(); mj = masks[j]; E = torch.full_like(last, EMPTY)
                np.random.seed(1000 + j)
                grid = torch.where(mj, sl.egowarp_t(last, l2g_last, l2g[j]), E)
                cm["ctrl"][k] += sl.cmat(preds[j], lb); cm["grid"][k] += sl.cmat(grid, lb); cm["frozen"][k] += sl.cmat(torch.where(mj, last, E), lb)
                res = {}
                for mode, key in (("plain", "gwarp"), ("fill", "gwarp_fill"), ("inv", "gwarp_inv"), ("rot", "gwarp_rot")):
                    np.random.seed(1000 + j)
                    wa, wi = warp_only(hg[mode], metas[0][j], mode)
                    pr = torch.where(mj, decode(wa[:, None], label[:, j:j + 1], mj), torch.full_like(last, EMPTY).long()).to(torch.uint8)
                    res[key] = pr; cm[key][k] += sl.cmat(pr, lb)
                    hg[mode] = (wa.unsqueeze(1).clone(), wi.unsqueeze(1).clone())   # carry only the warped (unrefined) Gaussians forward
                # blackout path of the existing eval
                np.random.seed(1000 + j)
                model.head.mask = mj; model.head.box = None
                ob = dm.step_blackout(model, metas[0][j], dummy, hg["blk"]); hg["blk"] = ob["history_anchor"]
                cm["enc_blk"][k] += sl.cmat(sl._pred(ob, mj), lb)
                g_, w_ = res["gwarp"].long(), grid.long(); occ = ((g_ > 0) & (g_ < 17) | (w_ > 0) & (w_ < 17)) & mj
                agree[k][0] += int(((g_ == w_) & occ).sum()); agree[k][1] += int(occ.sum())
        print("done scene", si, flush=True)
R = {}
for H in (2, 4, 6):
    R[f"{H // 2}s"] = {k: sl.stats(sum(cm[k][:H])) for k in KEYS}
R["per_step_miou"] = {k: [sl.stats(cm[k][t])["miou"] for t in range(NB)] for k in KEYS}
R["agree_gwarp_vs_grid"] = [x[0] / max(x[1], 1) for x in agree]
f = lambda x: "  n/a" if x is None else f"{100 * x:5.1f}"
for H in ("1s", "2s", "3s"):
    print(f"blackout-free horizon {H}  [all mIoU/moving mIoU / geoIoU]: " + "  ".join(f"{k} {f(R[H][k]['miou'])}/{f(R[H][k]['miou_dyn'])}/{f(R[H][k]['iou_geo'])}" for k in KEYS))
print("per-step all-mIoU:", {k: [round(100 * v, 1) if v is not None else None for v in R["per_step_miou"][k]] for k in KEYS})
print("voxel agreement gwarp vs grid per step:", [round(x, 3) for x in R["agree_gwarp_vs_grid"]])
if a.out: json.dump(R, open(a.out, "w"))
