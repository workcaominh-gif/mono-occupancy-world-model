"""Forecaster evaluation. Paper protocol: 4 GT history keyframes -> 6 future keyframes; report +1 s / +2 s / +3 s (steps 2, 4, 6) mIoU (classes 1..16) and
geometric IoU on the FULL 200x200x16 grid and on the front-wedge mask. Compared with copy-last, occupancy-space plan-warp (true future pose; wm_eval_lib.plan_warp),
latent plan-warp (== the forecaster at init) and the VAE-reconstruction upper bound (decode of the GT latent of the target frame).
  python forecast_eval.py CKPT [--vae CKPT] [--stride 1] [--out json]"""
import os, sys, json, argparse, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wm_eval_lib import DualConf, plan_warp
from forecast_model import Forecaster, prepare
from forecast_data import WinData, normalise

KS = (2, 4, 6)

def argmax_cls(logits): return logits[:, 1:].argmax(1) + 1          # classes 1..17 (0 = ignore never predicted)

@torch.no_grad()
def evaluate(model, vae, ds, dev, stats, stride=8, bs=8, modes=("model", "copy_last", "plan_warp", "latent_warp", "vae_recon"), max_win=None):
    model.eval(); mean, std = stats[0].to(dev), stats[1].to(dev)
    acc = {m: {k: DualConf(dev) for k in KS} for m in modes}
    sel = np.arange(0, len(ds), stride)[:max_win]
    dec = lambda z: vae.decode(z.float())
    for i0 in range(0, len(sel), bs):
        items = [ds.get(int(j), all_labels=True) for j in sel[i0:i0 + bs]]
        lat = torch.stack([x["lat"] for x in items]).to(dev).float(); P = torch.stack([x["P"] for x in items]).to(dev)
        lab = torch.stack([x["lab"] for x in items]).to(dev)         # (B,7,X,Y,Z): frame 3 (last history) then 6 future
        latn = normalise(lat, mean, std)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            hist_w, base, pf = prepare(latn, P)
            pred = model(hist_w, base, pf) if "model" in modes else None
        for kk in KS:
            gt = lab[:, kk]; j = kk - 1
            def put(m, z=None, pr=None):
                if m not in modes: return
                if pr is None:
                    with torch.autocast("cuda", dtype=torch.bfloat16): pr = argmax_cls(dec(z * std[None, :, None, None] + mean[None, :, None, None]))
                acc[m][kk].add(pr, gt)
            if pred is not None: put("model", pred[:, j].float())
            put("latent_warp", base[:, j].float()); put("vae_recon", latn[:, 3 + kk])
            if "copy_last" in modes: acc["copy_last"][kk].add(lab[:, 0], gt)
            if "plan_warp" in modes:
                pw = torch.stack([plan_warp(lab[b, 0], P[b, 3].cpu().numpy(), P[b, 3 + kk].cpu().numpy(), dev) for b in range(len(items))])
                acc["plan_warp"][kk].add(pw, gt)
    model.train()
    return {m: {f"+{k * 0.5:g}s": {a: b for a, b in d.result().items() if a != "per_class_full"} for k, d in dd.items()} for m, dd in acc.items()}

def fmt(r):
    out = []
    for m, d in r.items():
        for h, v in d.items(): out.append(f"{m:11s} {h}: full mIoU {v['full_miou']:.2f} IoU {v['full_iou']:.2f} | wedge mIoU {v['wedge_miou']:.2f} IoU {v['wedge_iou']:.2f}")
    return "\n".join(out)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("ckpt"); ap.add_argument("--vae", default=None); ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--data", default="/dev/shm/wm_latents"); ap.add_argument("--out", default=None); ap.add_argument("--stub", action="store_true"); ap.add_argument("--max_win", type=int, default=None)
    a = ap.parse_args(); dev = torch.device("cuda")
    from forecast_cache import load_vae
    vae = load_vae(a.vae, a.stub); ck = torch.load(a.ckpt, map_location="cpu")
    model = Forecaster(**ck["cfg"]).to(dev); model.load_state_dict(ck["model"])
    st = torch.load(f"{a.data}/lat_stats.pt"); ds = WinData(a.data, "val")
    r = evaluate(model, vae, ds, dev, (st["mean"], st["std"]), stride=a.stride, max_win=a.max_win); print(fmt(r))
    if a.out: json.dump(dict(ckpt=a.ckpt, step=ck.get("step"), stride=a.stride, result=r), open(a.out, "w"), indent=1)
