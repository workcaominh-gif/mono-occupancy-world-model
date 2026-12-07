#!/usr/bin/env python3
"""Inference half of the occupancy-forecaster demos (paper-style VAE + latent forecaster, wm_occ/). Writes per-scene pickles + metrics json; demo_wm_render.py makes the videos.
Mode 'gt'  : history = ground-truth occupancy (paper protocol).
Mode 'cam' : history = Stage B-fuse (frozen Stage A + learned fusion, front camera only) argmax labels placed into the 200x200x16 grid: front-wedge voxels get the predicted
             class (0 -> empty), every voxel OUTSIDE the wedge is labelled EMPTY (17; the VAE has no 'unknown' class and treats 0 as empty anyway). Zero-shot: the forecaster never saw these maps.
Inference path = forecast_eval.evaluate: encode (posterior mean, bf16) -> normalise -> forecast_model.prepare -> Forecaster -> de-normalise -> VAE decode -> argmax over classes 1..17.
run: CUDA_VISIBLE_DEVICES=0 python demo_wm_gen.py --forecaster X.pt --vae vae_used.pt --out DIR  (cwd = GaussianWorld, env.sh sourced)"""
import os, sys, pickle, json, argparse, time, numpy as np, torch
sys.path.insert(0, "/content/wm_occ")
ap = argparse.ArgumentParser(); ap.add_argument("--forecaster", required=True); ap.add_argument("--vae", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--scenes", default="scene-0916,scene-0796,scene-0103"); ap.add_argument("--modes", default="gt,cam"); ap.add_argument("--frac", type=float, default=0.15)
ap.add_argument("--stream-cfg", default="/content/wmFix/front/config_front_r50_stream.py"); ap.add_argument("--stagea-cfg", default="/content/wm0/front/config_front_cached.py")
ap.add_argument("--stagea", default="work/runs/front_r50_stageA/stageA/best.pth")
ap.add_argument("--fuse", default="work/runs/front_r50_stageB_fuse/FINAL_stageB.pth"); ap.add_argument("--max_kf", type=int, default=0); ap.add_argument("--ckpt-name", default="")
a = ap.parse_args(); torch.cuda.set_per_process_memory_fraction(a.frac); dev = torch.device("cuda"); os.makedirs(a.out, exist_ok=True)
from wm_eval_lib import DualConf, plan_warp
from forecast_model import Forecaster, prepare
from forecast_data import normalise
from forecast_eval import argmax_cls
from forecast_cache import load_vae
vae = load_vae(a.vae); ck = torch.load(a.forecaster, map_location="cpu"); model = Forecaster(**ck["cfg"]).to(dev).eval(); model.load_state_dict(ck["model"]); fstep = ck.get("step")
st = torch.load("/dev/shm/wm_latents/lat_stats.pt"); mean, std = st["mean"].to(dev), st["std"].to(dev)
meta = pickle.load(open("/dev/shm/wm_latents/meta_val.pkl", "rb")); LAB = np.load("/dev/shm/wm_latents/lab_val.npy", mmap_mode="r")
names = a.scenes.split(","); KS = (2, 4, 6); METH = ("model", "plan_warp", "copy_last")
print("forecaster step", fstep, flush=True)

def bev(lab):
    """(200,200,16) labels -> (200,200) uint8: class of the highest occupied (1..16) voxel of each column, 0 = empty column"""
    lab = lab.long(); occ = (lab >= 1) & (lab <= 16); zi = 15 - occ.flip(2).float().argmax(2)
    c = torch.gather(lab, 2, zi[..., None])[..., 0]; return torch.where(occ.any(2), c, torch.zeros_like(c)).to(torch.uint8).cpu().numpy()

@torch.no_grad()
def forecast(hist, P):
    """hist (4,200,200,16) uint8 cuda labels (frames t-3..t), P (10,4,4) lidar2global (frames t-3..t+6) -> {k: (200,200,16) predicted labels}"""
    with torch.autocast("cuda", dtype=torch.bfloat16):
        mu, _ = vae.encode(hist)
        lat = normalise(mu.float()[None], mean, std); Pt = torch.as_tensor(P, device=dev)[None]
        hist_w, base, pf = prepare(lat, Pt); pred = model(hist_w, base, pf)
        out = {}
        for k in KS: out[k] = argmax_cls(vae.decode(pred[:, k - 1].float() * std[None, :, None, None] + mean[None, :, None, None]))[0]
    return out

def cam_labels():
    """Stage B-fuse streaming over the whole scenes (2 Hz keyframes, carried state) -> {scene: list of (200,200,16) uint8 cuda labels}"""
    from mmengine import Config
    import front_lib, fuse_lib as FL, stageB_eval as SB
    from dataset import OPENOCC_DATASET, OPENOCC_DATAWRAPPER, custom_collate_fn
    from torch.utils.data import DataLoader
    torch.backends.cudnn.benchmark = False
    front_lib.install_cache("/content/cache", 0.5); cfg = Config.fromfile(a.stream_cfg); _, stageA, info = FL.load_frozen_stageA(a.stagea_cfg, a.stagea); print("stage A", info, flush=True)
    c = torch.load(a.fuse, map_location="cpu"); C = c["net"]["inp.weight"].shape[0]; net = FL.FuseNet(C=C).to(dev).eval(); net.load_state_dict(c["net"]); print("fuse step", c.get("step"), "C", C, flush=True)
    d = pickle.load(open(cfg.val_dataset_config.imageset, "rb")); srt = sorted(names); d["infos"] = {k: d["infos"][k] for k in srt}
    work = "/dev/shm/wmdemo/stream"; os.makedirs(work, exist_ok=True); pickle.dump(d, open(work + "/val_sub.pkl", "wb")); vdc = dict(cfg.val_dataset_config); vdc["imageset"] = work + "/val_sub.pkl"
    w = OPENOCC_DATAWRAPPER.build(cfg.val_wrapper_config, default_args={"in_dataset": OPENOCC_DATASET.build(vdc)})
    vl = DataLoader(w, batch_size=1, shuffle=False, num_workers=3, collate_fn=custom_collate_fn); box = FL.get_box(); res = {}
    with torch.no_grad():
        for sn, (imgs, metas, label) in zip(srt, vl):
            imgs, label = imgs.to(dev), label.to(dev); n, masks, l2g = FL.scene_meta(metas, label, dev); s = FL.Stream(); out = []
            for i in range(n):
                np.random.seed(1000 + i); torch.manual_seed(1000 + i)
                L = FL.stageA_logits(stageA, imgs, metas, label, i); Fb = FL.fuse_step(net, s, L, masks[i], l2g[i], box); Ff = FL.full_logits(L, Fb, box)
                p = Ff.argmax(0); p = torch.where(p == 0, torch.full_like(p, 17), p)
                out.append(torch.where(masks[i], p, torch.full_like(p, 17)).to(torch.uint8))        # outside the front wedge: EMPTY
            res[sn] = out; print("stage B-fuse scene", sn, n, "frames", flush=True)
    del stageA, net; torch.cuda.empty_cache(); return res, d["infos"]

def run(mode, camlab, infos):
    G = {m: {k: DualConf(dev) for k in KS} for m in METH}; scenes = []
    for sn in names:
        s = meta["scene"] == meta["scenes"].index(sn); idx = np.where(s)[0]; F = len(idx); P = meta["poses"][idx]
        if mode == "cam": assert len(camlab[sn]) == F, (len(camlab[sn]), F)
        src = lambda f: camlab[sn][f] if mode == "cam" else torch.from_numpy(np.asarray(LAB[idx[f]])).to(dev)
        R6 = {m: DualConf(dev) for m in METH}; recs = []; t0 = time.time()
        ts = list(range(3, F - 6)); ts = ts[:a.max_kf] if a.max_kf else ts
        for t in ts:
            hist = torch.stack([src(f) for f in range(t - 3, t + 1)]); Pw = P[t - 3:t + 7]; fc = forecast(hist, Pw); last = src(t)
            gts = {k: torch.from_numpy(np.asarray(LAB[idx[t + k]])).to(dev) for k in KS}; preds = {}
            for k in KS:
                preds[k] = {"model": fc[k], "copy_last": last, "plan_warp": plan_warp(last, P[t], P[t + k], dev)}
                for m in METH: G[m][k].add(preds[k][m], gts[k])
            for m in METH: R6[m].add(preds[6][m], gts[6])
            ip = infos[sn][t]["cams"]["CAM_FRONT"]["data_path"]; ip = ip if os.path.isabs(ip) else os.path.join(os.getcwd(), ip)
            recs.append(dict(t=t, cam=ip, gt_now=bev(torch.from_numpy(np.asarray(LAB[idx[t]])).to(dev)), in_now=bev(last),
                             fc=[bev(fc[k]) for k in KS], gt=[bev(gts[k]) for k in KS], cl6=bev(preds[6]["copy_last"]), pw6=bev(preds[6]["plan_warp"]),
                             run6={m: R6[m].result() for m in METH}))
            for r in recs[-1]["run6"].values(): r.pop("per_class_full", None)
        scenes.append(dict(name=sn, F=F, recs=recs)); print(mode, sn, len(recs), "keyframes %.0fs" % (time.time() - t0), flush=True)
    final = {m: {f"+{k * 0.5:g}s": {x: y for x, y in G[m][k].result().items() if x != "per_class_full"} for k in KS} for m in METH}
    pickle.dump(dict(mode=mode, step=fstep, ckpt=a.ckpt_name, scenes=scenes, final=final), open(f"{a.out}/{mode}.pkl", "wb")); json.dump(dict(mode=mode, forecaster_step=fstep, scenes=names, final=final), open(f"{a.out}/{mode}_metrics.json", "w"), indent=1)
    for m in METH:
        for h, v in final[m].items(): print(mode, f"{m:10s} {h}: full mIoU {v['full_miou']:.2f} IoU {v['full_iou']:.2f} | wedge mIoU {v['wedge_miou']:.2f} IoU {v['wedge_iou']:.2f}", flush=True)

modes = a.modes.split(",")
from mmengine import Config as _C
INFOS = pickle.load(open(_C.fromfile(a.stream_cfg).val_dataset_config.imageset, "rb"))["infos"]
if "gt" in modes: run("gt", None, INFOS)
if "cam" in modes:
    cl, infos = cam_labels(); run("cam", cl, infos)
