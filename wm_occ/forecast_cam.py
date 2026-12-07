"""Camera-mode data + evaluation for the occupancy forecaster.
History = latents of the CAMERA maps (cam_cache.py: Stage B-fuse -> 200x200x16 grid -> VAE), targets = GROUND-TRUTH future latents / occupancy.
WinDataCam: lat = [camera latents of frames 0..3 | GT latents of frames 4..9]  (the forecaster only reads frames 0..3 as input; frames 4..9 are the MSE targets).
evaluate_cam: like forecast_eval.evaluate but copy-last / plan-warp are computed from the CAMERA map of the last history frame (val only: lab_cam_val.npy), targets are GT.
Also reports `nowcast` = camera map of frame t vs GT of frame t (the quality of the input itself)."""
import os, sys, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from forecast_data import WinData, normalise
from forecast_eval import KS, argmax_cls
from wm_eval_lib import DualConf, plan_warp
from forecast_model import prepare

class WinDataCam(WinData):
    def __init__(s, gt_root, cam_root, split, train=False, n_dec=1):
        super().__init__(gt_root, split, train, n_dec); s.cam_root = cam_root; s.cam = s.labc = None
    def _open(s):
        super()._open()
        if s.cam is None:
            s.cam = np.load(f"{s.cam_root}/lat_cam_{s.split}.npy", mmap_mode="r")
            p = f"{s.cam_root}/lab_cam_{s.split}.npy"; s.labc = np.load(p, mmap_mode="r") if os.path.exists(p) else None
    def get(s, i, all_labels=False):
        d = super().get(i, all_labels); o = int(s.w[i])
        d["lat"] = torch.cat([torch.from_numpy(np.asarray(s.cam[o:o + 4])), d["lat"][4:]])
        if all_labels and s.labc is not None: d["lab_cam"] = torch.from_numpy(np.asarray(s.labc[o + 3]))
        return d

@torch.no_grad()
def evaluate_cam(model, vae, ds, dev, stats, stride=8, bs=8, max_win=None, modes=("model", "copy_last", "plan_warp", "latent_warp", "vae_recon", "nowcast")):
    model.eval(); mean, std = stats[0].to(dev), stats[1].to(dev)
    acc = {m: {k: DualConf(dev) for k in (KS if m != "nowcast" else (0,))} for m in modes}
    sel = np.arange(0, len(ds), stride)[:max_win]; dec = lambda z: vae.decode(z.float())
    for i0 in range(0, len(sel), bs):
        items = [ds.get(int(j), all_labels=True) for j in sel[i0:i0 + bs]]
        lat = torch.stack([x["lat"] for x in items]).to(dev).float(); P = torch.stack([x["P"] for x in items]).to(dev)
        lab = torch.stack([x["lab"] for x in items]).to(dev); cam0 = torch.stack([x["lab_cam"] for x in items]).to(dev)   # cam0: camera map of the last history frame
        latn = normalise(lat, mean, std)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            hist_w, base, pf = prepare(latn, P); pred = model(hist_w, base, pf)
        acc["nowcast"][0].add(cam0, lab[:, 0])
        for kk in KS:
            gt = lab[:, kk]; j = kk - 1
            def put(m, z):
                with torch.autocast("cuda", dtype=torch.bfloat16): pr = argmax_cls(dec(z * std[None, :, None, None] + mean[None, :, None, None]))
                acc[m][kk].add(pr, gt)
            put("model", pred[:, j].float()); put("latent_warp", base[:, j].float()); put("vae_recon", latn[:, 3 + kk])
            acc["copy_last"][kk].add(cam0, gt)
            pw = torch.stack([plan_warp(cam0[b], P[b, 3].cpu().numpy(), P[b, 3 + kk].cpu().numpy(), dev) for b in range(len(items))]); acc["plan_warp"][kk].add(pw, gt)
    model.train()
    out = {}
    for m, dd in acc.items():
        for k, d in dd.items(): out.setdefault(m, {})[f"+{k * 0.5:g}s"] = {a: b for a, b in d.result().items() if a != "per_class_full"}
    return out

if __name__ == "__main__":      # zero-shot / any-checkpoint camera-mode eval:  python forecast_cam.py CKPT [--stride 1] [--out json]
    import json, argparse
    from forecast_model import Forecaster
    from forecast_cache import load_vae
    from forecast_eval import fmt
    ap = argparse.ArgumentParser(); ap.add_argument("ckpt"); ap.add_argument("--vae", default="work/runs/wm_occ/forecast/vae_used.pt")
    ap.add_argument("--data", default="/dev/shm/wm_latents"); ap.add_argument("--cam", default="/dev/shm/wm_latents_cam"); ap.add_argument("--stride", type=int, default=1); ap.add_argument("--out", default=None)
    a = ap.parse_args(); dev = torch.device("cuda"); vae = load_vae(a.vae); ck = torch.load(a.ckpt, map_location="cpu")
    model = Forecaster(**ck["cfg"]).to(dev); model.load_state_dict(ck["model"]); st = torch.load(f"{a.data}/lat_stats.pt")
    r = evaluate_cam(model, vae, WinDataCam(a.data, a.cam, "val"), dev, (st["mean"], st["std"]), stride=a.stride); print("step", ck.get("step")); print(fmt(r))
    if a.out: json.dump(dict(ckpt=a.ckpt, step=ck.get("step"), stride=a.stride, result=r), open(a.out, "w"), indent=1)
