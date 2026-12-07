"""Train the occupancy scene VAE. Resumable (latest.pt). Keeps latest.pt + best.pt (+ nothing else).
python train_vae.py --iters 60000 --bs 8 --gpu 1"""
import os, sys, time, math, argparse, json, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wm_data import OccFrames
from wm_vae import OccVAE, recon_loss, kl_loss
from wm_eval_lib import DualConf

ap = argparse.ArgumentParser()
ap.add_argument("--iters", type=int, default=60000); ap.add_argument("--bs", type=int, default=8); ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--kl", type=float, default=5e-4); ap.add_argument("--warm", type=int, default=500); ap.add_argument("--eval_every", type=int, default=2000)
ap.add_argument("--workers", type=int, default=6); ap.add_argument("--gpu", type=int, default=0); ap.add_argument("--nval", type=int, default=300)
ap.add_argument("--out", default="work/runs/wm_occ/vae"); ap.add_argument("--log", default="/content/jobs/wm_vae.log")
ap.add_argument("--no_bf16", action="store_true")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True); os.makedirs(os.path.dirname(a.log), exist_ok=True)
dev = torch.device("cuda", 0)   # CUDA_VISIBLE_DEVICES selects the GPU
def log(*s):
    m = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in s); print(m, flush=True); open(a.log, "a").write(m + "\n")

torch.manual_seed(0); torch.backends.cudnn.benchmark = True
net = OccVAE().to(dev); npar = sum(p.numel() for p in net.parameters())
opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.01, betas=(0.9, 0.99))
step, best = 0, -1.0; lp = os.path.join(a.out, "latest.pt")
if os.path.exists(lp):
    ck = torch.load(lp, map_location=dev); net.load_state_dict(ck["net"]); opt.load_state_dict(ck["opt"]); step = ck["step"]; best = ck["best"]
    log(f"resumed from step {step} best {best:.2f}")
log(f"params {npar/1e6:.2f}M args {vars(a)}")
tr = OccFrames("train"); va = OccFrames("val", sub=a.nval)
dl = torch.utils.data.DataLoader(tr, batch_size=a.bs, shuffle=True, num_workers=a.workers, drop_last=True, persistent_workers=True, prefetch_factor=4)
vl = torch.utils.data.DataLoader(va, batch_size=a.bs, shuffle=False, num_workers=2)
amp = (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if not a.no_bf16 else (lambda: torch.autocast("cuda", enabled=False))

@torch.no_grad()
def evaluate():
    net.eval(); d = DualConf(dev)
    for occ, _ in vl:
        occ = occ.to(dev)
        with amp(): lg, _, _ = net(occ, sample=False)
        d.add(lg.argmax(1), occ)
    net.train(); return d.result()

def save(path):
    torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), step=step, best=best, args=vars(a)), path + ".tmp"); os.replace(path + ".tmp", path)

net.train(); t0 = time.time(); t_log = t0; agg = torch.zeros(4, device=dev); na = 0
while step < a.iters:
    for occ, _ in dl:
        if step >= a.iters: break
        lr = a.lr * min(1, (step + 1) / a.warm) * (0.5 * (1 + math.cos(math.pi * step / a.iters)) * 0.99 + 0.01)
        for g in opt.param_groups: g["lr"] = lr
        occ = occ.to(dev, non_blocking=True)
        with amp(): lg, mu, lv = net(occ)
        rl, ce, lov = recon_loss(lg, occ); kl = kl_loss(mu, lv); loss = rl + a.kl * kl
        if not torch.isfinite(loss): log("non-finite loss, skipping step", step); opt.zero_grad(set_to_none=True); step += 1; continue
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0); opt.step()
        agg += torch.stack([loss.detach(), ce, lov, kl.detach()]); na += 1; step += 1
        if step % 100 == 0:
            m = (agg / na).tolist(); agg.zero_(); na = 0; now = time.time()
            log(f"it {step} lr {lr:.2e} loss {m[0]:.4f} ce {m[1]:.4f} lov {m[2]:.4f} kl {m[3]:.3f} | {100/(now-t_log):.2f} it/s mem {torch.cuda.max_memory_allocated()/2**30:.1f}G"); t_log = now
        if step % a.eval_every == 0 or step == a.iters:
            r = evaluate()
            log(f"EVAL it {step} full mIoU {r['full_miou']:.2f} IoU {r['full_iou']:.2f} | wedge mIoU {r['wedge_miou']:.2f} IoU {r['wedge_iou']:.2f}")
            if r["full_miou"] > best: best = r["full_miou"]; save(os.path.join(a.out, "best.pt")); json.dump(dict(step=step, **r), open(os.path.join(a.out, "best.json"), "w"))
            save(lp)
        elif step % 500 == 0: save(lp)
log("done")
