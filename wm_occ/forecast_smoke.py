"""Smoke test: (1) init output == latent plan-warp exactly, (2) warp sanity (identity / 1-cell shift), (3) fwd+bwd incl. decoded loss, params, s/iter, memory.
  CUDA_VISIBLE_DEVICES=1 python forecast_smoke.py --stub --gpu_frac 0.2"""
import os, sys, time, argparse, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from forecast_model import Forecaster, prepare, warp_latent
from forecast_cache import load_vae
ap = argparse.ArgumentParser(); ap.add_argument("--stub", action="store_true"); ap.add_argument("--vae", default=None); ap.add_argument("--gpu_frac", type=float, default=0.2)
ap.add_argument("--bs", type=int, default=4); ap.add_argument("--ckpt_act", action="store_true"); a = ap.parse_args()
dev = torch.device("cuda"); torch.cuda.set_per_process_memory_fraction(a.gpu_frac)
m = Forecaster().to(dev); m.use_ckpt = a.ckpt_act; print(f"params {sum(p.numel() for p in m.parameters()) / 1e6:.2f}M")
B = a.bs; lat = torch.randn(B, 10, 64, 50, 50, device=dev)
P = torch.eye(4, dtype=torch.float64, device=dev).repeat(B, 10, 1, 1)
for t in range(10): P[:, t, 0, 3] = 3.0 * t; P[:, t, 1, 3] = 0.5 * t; ang = 0.02 * t; P[:, t, 0, 0] = P[:, t, 1, 1] = torch.cos(torch.tensor(ang)); P[:, t, 0, 1] = -torch.sin(torch.tensor(ang)); P[:, t, 1, 0] = torch.sin(torch.tensor(ang))
I = torch.eye(4, dtype=torch.float64, device=dev).repeat(B, 1, 1); z = lat[:, 0]
print("warp identity max|diff|", float((warp_latent(z, I) - z).abs().max()))
T = I.clone(); T[:, 0, 3] = 2.0   # src x = dst x + 2 m -> out[i] = z[i+1] (one cell along x)
print("warp 1-cell shift max|diff| (interior)", float((warp_latent(z, T)[:, :, :-1] - z[:, :, 1:]).abs().max()))
hist_w, base, pf = prepare(lat, P)
with torch.no_grad(): out = m(hist_w, base, pf)
print("init out == latent plan-warp: max|diff|", float((out - base).abs().max()), "(must be 0)")
vae = load_vae(a.vae, a.stub, dev); [p.requires_grad_(False) for p in vae.parameters()]
opt = torch.optim.AdamW(m.parameters(), lr=1e-4); lab = torch.randint(0, 18, (B, 200, 200, 16), device=dev)
def it():
    with torch.autocast("cuda", dtype=torch.bfloat16):
        hw, bs_, pf_ = prepare(lat, P); pr = m(hw, bs_, pf_); mse = F.mse_loss(pr.float(), lat[:, 4:])
        lg = vae.decode(pr[:, 2].float()); ce = F.cross_entropy(lg.float(), lab, ignore_index=0)
    (mse + 0.5 * ce).backward(); opt.step(); opt.zero_grad(set_to_none=True); return float(mse), float(ce)
for _ in range(2): it()
torch.cuda.synchronize(); t0 = time.time(); n = 8
for _ in range(n): r = it()
torch.cuda.synchronize(); print(f"bs {B} ckpt_act {a.ckpt_act}: {(time.time() - t0) / n:.3f} s/iter, peak mem {torch.cuda.max_memory_allocated() / 2**30:.2f} GB, loss {r}")
