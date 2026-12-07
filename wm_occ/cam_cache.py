#!/usr/bin/env python3
"""Camera-map latent cache for the occupancy forecaster. For every keyframe of every train/val scene: run Stage B-fuse causally per scene
(frozen Stage A + fusion net, front camera only), place the argmax into the 200x200x16 grid (same placement as the demo gen.py: class 0 -> empty 17,
everything outside the per-frame front wedge -> empty 17), encode with the frozen VAE (posterior mean, bf16) and store fp16 latents
in the SAME frame order as the GT cache (meta_{split}.pkl), so lat_cam_{split}.npy[i] is the camera counterpart of lat_{split}.npy[i].
Also: lab_cam_val.npy (uint8 labels, val only; for camera copy-last / plan-warp baselines) and mask_ok_{split}.npy (per frame: per-frame wedge == static wedge file).
run (box): source /content/jobs/wmB/env.sh; cd /content/gw_work/GaussianWorld; PYTHONPATH=/content/gw_work/GaussianWorld:/content/wmFuse/front:/content/wmFuse:/content/wm_occ \
  CUDA_VISIBLE_DEVICES=0 python cam_cache.py --split val|train [--shard i --nshard n]"""
import os, sys, time, pickle, argparse, numpy as np, torch
sys.path.insert(0, "/content/wm_occ")
ap = argparse.ArgumentParser(); ap.add_argument("--split", required=True); ap.add_argument("--out", default="/dev/shm/wm_latents_cam"); ap.add_argument("--gt", default="/dev/shm/wm_latents")
ap.add_argument("--vae", default="work/runs/wm_occ/forecast/vae_used.pt"); ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshard", type=int, default=1)
ap.add_argument("--workers", type=int, default=3); ap.add_argument("--max_scenes", type=int, default=0); ap.add_argument("--log", default=None)
ap.add_argument("--stream-cfg", default="/content/wmFix/front/config_front_r50_stream.py"); ap.add_argument("--stagea-cfg", default="/content/wm0/front/config_front_cached.py")
ap.add_argument("--stagea", default="work/runs/front_r50_stageA/stageA/best.pth")
ap.add_argument("--fuse", default="work/runs/front_r50_stageB_fuse/FINAL_stageB.pth")
a = ap.parse_args(); dev = torch.device("cuda"); os.makedirs(a.out, exist_ok=True)
def log(*s):
    m = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in s); print(m, flush=True)
    if a.log: open(a.log, "a").write(m + "\n")
from forecast_cache import load_vae
from wm_eval_lib import wedge_mask
vae = load_vae(a.vae)
meta = pickle.load(open(f"{a.gt}/meta_{a.split}.pkl", "rb")); N = meta["N"]; scenes = meta["scenes"]
lp = f"{a.out}/lat_cam_{a.split}.npy"; mp = f"{a.out}/mask_ok_{a.split}.npy"; bp = f"{a.out}/lab_cam_{a.split}.npy"
def mk(p, dt, shape):
    if not os.path.exists(p):
        try: np.lib.format.open_memmap(p + ".part", "w+", dt, shape).flush(); os.replace(p + ".part", p)
        except FileExistsError: pass
    else: pass
mk(lp, np.float16, (N, 64, 50, 50)); mk(mp, np.uint8, (N,))
if a.split == "val": mk(bp, np.uint8, (N, 200, 200, 16))
while not (os.path.exists(lp) and os.path.exists(mp)): time.sleep(1)
LAT = np.load(lp, mmap_mode="r+"); MOK = np.load(mp, mmap_mode="r+"); LAB = np.load(bp, mmap_mode="r+") if a.split == "val" else None

from mmengine import Config
import front_lib, fuse_lib as FL
from dataset import OPENOCC_DATASET, OPENOCC_DATAWRAPPER, custom_collate_fn
from torch.utils.data import DataLoader
torch.backends.cudnn.benchmark = False
front_lib.install_cache("/content/cache", 0.5); cfg = Config.fromfile(a.stream_cfg); _, stageA, info = FL.load_frozen_stageA(a.stagea_cfg, a.stagea); log("stage A", info)
c = torch.load(a.fuse, map_location="cpu"); C = c["net"]["inp.weight"].shape[0]; net = FL.FuseNet(C=C).to(dev).eval(); net.load_state_dict(c["net"]); log("fuse step", c.get("step"), "C", C)
src = cfg.val_dataset_config.imageset if a.split == "val" else cfg.train_dataset_config.imageset
d = pickle.load(open(src, "rb")); order = [s for i, s in enumerate(scenes) if i % a.nshard == a.shard]
if a.max_scenes: order = order[:a.max_scenes]
d["infos"] = {k: d["infos"][k] for k in order}
work = f"/dev/shm/wm_latents_cam/work_{a.split}_{a.shard}"; os.makedirs(work, exist_ok=True); pickle.dump(d, open(work + "/sub.pkl", "wb"))
vdc = dict(cfg.val_dataset_config); vdc["imageset"] = work + "/sub.pkl"; vdc["num_frames"] = None
w = OPENOCC_DATAWRAPPER.build(cfg.val_wrapper_config, default_args={"in_dataset": OPENOCC_DATASET.build(vdc)})
vl = DataLoader(w, batch_size=1, shuffle=False, num_workers=a.workers, collate_fn=custom_collate_fn); box = FL.get_box()
stat = wedge_mask(dev); t0 = time.time(); nfr = 0
log(f"{a.split} shard {a.shard}/{a.nshard}: {len(order)} scenes")
with torch.no_grad():
    for si, (sn, (imgs, metas, label)) in enumerate(zip(order, vl)):
        imgs, label = imgs.to(dev), label.to(dev); n, masks, l2g = FL.scene_meta(metas, label, dev); s = FL.Stream(); out = []; ok = []
        gi = np.where(meta["scene"] == scenes.index(sn))[0]; assert len(gi) == n, (sn, len(gi), n)
        for i in range(n):
            np.random.seed(1000 + i); torch.manual_seed(1000 + i)
            L = FL.stageA_logits(stageA, imgs, metas, label, i); Fb = FL.fuse_step(net, s, L, masks[i], l2g[i], box); Ff = FL.full_logits(L, Fb, box)
            p = Ff.argmax(0); p = torch.where(p == 0, torch.full_like(p, 17), p)
            out.append(torch.where(masks[i], p, torch.full_like(p, 17)).to(torch.uint8)); ok.append(bool((masks[i].bool() == stat).all()))
        occ = torch.stack(out)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            mu = torch.cat([vae.encode(occ[j:j + 16])[0].float() for j in range(0, n, 16)])
        LAT[gi[0]:gi[0] + n] = mu.half().cpu().numpy(); MOK[gi[0]:gi[0] + n] = np.array(ok, np.uint8)
        if LAB is not None: LAB[gi[0]:gi[0] + n] = occ.cpu().numpy()
        nfr += n
        if si % 5 == 0: log(f"{a.split}[{a.shard}] scene {si + 1}/{len(order)} {sn} frames {nfr} {nfr / (time.time() - t0):.1f} fr/s eta {(len(order) - si - 1) * (time.time() - t0) / (si + 1) / 60:.0f} min")
LAT.flush(); MOK.flush(); open(f"{a.out}/DONE_{a.split}_{a.shard}", "w").write("ok")
log("done", a.split, a.shard, nfr, "frames", f"{time.time() - t0:.0f}s")
