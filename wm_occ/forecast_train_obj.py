"""OBJECT-AWARE fine-tune of the latent forecaster (moving objects were lost: forecaster blur + camera input). Based on forecast_train_cam.py; --cam none = GT-input mode.
Loss: w_mse*latent MSE + w_dec*(focal CE with w_dyn x weight on dynamic-class voxels + Lovasz sampled half from dynamic voxels) through the frozen decoder on n_dec future steps (default all 6, one checkpointed decode chunk per step).
(old docstring) CAMERA fine-tune of the latent forecaster (history = camera-map latents, targets = GT; decoded loss weighted up inside the front wedge; init from the GT-trained best.pt).
Based on forecast_train.py. Train the latent forecaster. Resumable, time-budgeted cosine (progress = elapsed/budget, elapsed persists across resumes), 1 or 2 GPUs (torchrun).
  1 GPU : CUDA_VISIBLE_DEVICES=1 python forecast_train.py --hours 4
  2 GPU : torchrun --nproc_per_node 2 forecast_train.py --hours 4
Loss = MSE on normalised latents (every future step) + w_dec * (CE + Lovasz) of the frozen decoder output on `n_dec` random future steps vs GT occupancy.
SIGTERM -> checkpoint then exit (queue uses it to switch 1 GPU -> 2 GPU). Ckpts: latest.pt / best.pt (best = full-grid mIoU at +3 s) in --out."""
import os, sys, time, math, json, signal, argparse, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from forecast_model import Forecaster, prepare
from forecast_data import WinData, normalise
from forecast_cache import load_vae
from forecast_eval import fmt
from forecast_cam import WinDataCam
from obj_measure import run as obj_run, scores, DYN
from wm_eval_lib import wedge_mask
from wm_vae import lovasz_softmax, CLS_W

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="/dev/shm/wm_latents"); ap.add_argument("--cam", default="none"); ap.add_argument("--init", default="work/runs/wm_occ/forecast/best.pt"); ap.add_argument("--w_wedge", type=float, default=1.0)
ap.add_argument("--out", default="work/runs/wm_occ/forecast_obj/gt")
ap.add_argument("--log", default="/content/jobs/wm_objects.log"); ap.add_argument("--vae", default=None); ap.add_argument("--stub", action="store_true")
ap.add_argument("--hours", type=float, default=4.0); ap.add_argument("--max_steps", type=int, default=0); ap.add_argument("--bs", type=int, default=8)
ap.add_argument("--lr", type=float, default=1.5e-4); ap.add_argument("--warm", type=int, default=200); ap.add_argument("--wd", type=float, default=0.05)
ap.add_argument("--w_dec", type=float, default=0.5); ap.add_argument("--n_dec", type=int, default=6)
ap.add_argument("--w_mse", type=float, default=0.3); ap.add_argument("--w_dyn", type=float, default=8.0); ap.add_argument("--focal", type=float, default=1.0); ap.add_argument("--eval_n", type=int, default=240); ap.add_argument("--nv", type=int, default=65536)
ap.add_argument("--dim", type=int, default=384); ap.add_argument("--depth", type=int, default=10); ap.add_argument("--heads", type=int, default=6)
ap.add_argument("--workers", type=int, default=4); ap.add_argument("--eval_stride", type=int, default=8); ap.add_argument("--eval_frac", type=float, default=1 / 6)
ap.add_argument("--gpu_frac", type=float, default=0.0); ap.add_argument("--ckpt_act", action="store_true"); ap.add_argument("--smoke_log", default=None)
a = ap.parse_args()

ddp = "RANK" in os.environ; rank = int(os.environ.get("RANK", 0)); world = int(os.environ.get("WORLD_SIZE", 1)); lrank = int(os.environ.get("LOCAL_RANK", 0))
torch.cuda.set_device(lrank); dev = torch.device("cuda", lrank)
if a.gpu_frac: torch.cuda.set_per_process_memory_fraction(a.gpu_frac, lrank)
if ddp:
    import torch.distributed as dist; dist.init_process_group("nccl")
os.makedirs(a.out, exist_ok=True); os.makedirs(os.path.dirname(a.log), exist_ok=True)
def log(*s):
    if rank: return
    m = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in s); print(m, flush=True); open(a.smoke_log or a.log, "a").write(m + "\n")
stop = {"term": False}; signal.signal(signal.SIGTERM, lambda *_: stop.__setitem__("term", True))
torch.manual_seed(rank + 1); np.random.seed(rank + 1); torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True

cfg = dict(C=64, D=a.dim, depth=a.depth, heads=a.heads); model = Forecaster(**cfg).to(dev); model.use_ckpt = a.ckpt_act
npar = sum(p.numel() for p in model.parameters())
vae = load_vae(a.vae, a.stub, dev); [p.requires_grad_(False) for p in vae.parameters()]
st = torch.load(f"{a.data}/lat_stats.pt"); mean, std = st["mean"].to(dev), st["std"].to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd, betas=(0.9, 0.95))
step, elapsed, best = 0, 0.0, -1.0; lp = f"{a.out}/latest.pt"; fresh = not os.path.exists(lp)
if fresh:
    ik = torch.load(a.init, map_location=dev); model.load_state_dict(ik["model"], strict=True); log(f"init from {a.init} (GT step {ik.get('step')})")
if os.path.exists(lp) and not a.smoke_log:
    ck = torch.load(lp, map_location=dev); model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); step, elapsed, best = ck["step"], ck["elapsed"], ck["best"]
    log(f"resumed step {step} elapsed {elapsed / 3600:.2f} h best {best:.2f}")
log(f"params {npar / 1e6:.2f}M world {world} bs/gpu {a.bs} args {vars(a)}")
net = torch.nn.parallel.DistributedDataParallel(model, device_ids=[lrank]) if ddp else model

CAM = a.cam != "none"
tr = WinDataCam(a.data, a.cam, "train", train=True, n_dec=a.n_dec) if CAM else WinData(a.data, "train", train=True, n_dec=a.n_dec); va = WinDataCam(a.data, a.cam, "val") if CAM else WinData(a.data, "val")
sampler = torch.utils.data.DistributedSampler(tr, world, rank, shuffle=True, drop_last=True) if ddp else None
dl = torch.utils.data.DataLoader(tr, batch_size=a.bs, shuffle=(sampler is None), sampler=sampler, num_workers=a.workers, drop_last=True, persistent_workers=a.workers > 0, prefetch_factor=4 if a.workers else None)
log(f"train windows {len(tr)} val windows {len(va)}")
budget = a.hours * 3600

def save(path):
    if rank: return
    torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), step=step, elapsed=elapsed, best=best, cfg=cfg, args=vars(a)), path + ".tmp"); os.replace(path + ".tmp", path)

def sync_scalar(x):
    t = torch.tensor([float(x)], device=dev, dtype=torch.float64)
    if ddp: dist.broadcast(t, 0)
    return float(t)

DYNLUT = torch.zeros(18, dtype=torch.bool, device=dev); DYNLUT[list(DYN)] = True
def _chunk(z, lb):
    """z (B,C,50,50) de-normalised latents of ONE future step, lb (B,X,Y,Z) labels -> (ce, lovasz). Run under checkpoint so logits are freed between steps."""
    lg = vae.decode(z); cw = lg.new_tensor(CLS_W, dtype=torch.float32); dyn = DYNLUT[lb]; wm = wedge_mask(dev)[None]
    vw = 1.0 + (a.w_dyn - 1.0) * dyn.float() + (a.w_wedge - 1.0) * wm.float()
    ce_u = F.cross_entropy(lg.float(), lb, ignore_index=0, reduction="none"); pt = torch.exp(-ce_u.detach())
    ce_v = ce_u * cw[lb] * (1 - pt) ** a.focal * vw; ce = ce_v.sum() / (cw[lb] * vw * (lb != 0)).sum().clamp(min=1e-6)
    lv = []
    for b in range(lg.shape[0]):
        f = lb[b].flatten(); sel = torch.randint(0, f.numel(), (a.nv // 2,), device=dev); di = torch.nonzero(dyn[b].flatten()).squeeze(1)
        sel2 = di[torch.randint(0, di.numel(), (a.nv // 2,), device=dev)] if di.numel() else torch.randint(0, f.numel(), (a.nv // 2,), device=dev)
        sel = torch.cat([sel, sel2]); sel = sel[f[sel] != 0]
        lv.append(lovasz_softmax(lg[b].flatten(1)[:, sel], f[sel], torch.ones_like(sel, dtype=torch.bool)))
    return torch.stack([ce, torch.stack(lv).mean()])

def dec_loss(pred, lab, ks):
    """pred (B,6,C,50,50) normalised latents; lab (B,n_dec,X,Y,Z) uint8; ks (B,n_dec) step indices. Per step: checkpointed decode + object-weighted CE + Lovasz."""
    B, nd = ks.shape; out = 0
    for j in range(nd):
        z = torch.stack([pred[b, ks[b, j]] for b in range(B)]).float() * std[None, :, None, None] + mean[None, :, None, None]
        out = out + torch.utils.checkpoint.checkpoint(_chunk, z, lab[:, j].long(), use_reentrant=False)
    out = out / nd; return out[0], out[1]

def do_eval(tag):
    global best
    if rank == 0:
        t0 = time.time(); r = obj_run("cam" if CAM else "gt", None, va, dev, vae, (mean.cpu(), std.cpu()), a.eval_n, 4, False, model=model, only_model=True)["model"]
        reg = "wedge" if CAM else "full"; txt = []; sc = {}
        for h, v in r.items():
            for rg in ("full", "wedge"): sc[(h, rg)] = scores(v[rg])
            txt.append(f"{h}: full mIoU {sc[(h, 'full')]['miou']:.2f} IoU {sc[(h, 'full')]['iou']:.2f} MOVING {sc[(h, 'full')]['moving']:.2f} | wedge mIoU {sc[(h, 'wedge')]['miou']:.2f} IoU {sc[(h, 'wedge')]['iou']:.2f} MOVING {sc[(h, 'wedge')]['moving']:.2f}")
        log(f"EVAL {tag} step {step} ({time.time() - t0:.0f}s)\n" + "\n".join(txt)); s3 = sc[("+3s", reg)]; score = 0.5 * (s3["miou"] + s3["moving"])
        json.dump(dict(step=step, result=r), open(f"{a.out}/last_eval.json", "w"))
        if score > best: best = score; save(f"{a.out}/best.pt"); log(f"new best {reg} +3s (mIoU+moving)/2 {score:.2f}")
    if ddp: dist.barrier()

if fresh: do_eval("ZERO-SHOT (init)")
net.train(); agg = torch.zeros(4, device=dev); na = 0; t_log = t_it = time.time(); t_seg = time.time(); next_eval = (math.floor(elapsed / (budget * a.eval_frac)) + 1) * budget * a.eval_frac
p_prog = elapsed / budget; done = False; last_save = time.time(); epoch = 0
while not done:
    if sampler: sampler.set_epoch(epoch)
    epoch += 1
    for b in dl:
        if step % 10 == 0:                       # synchronised stop / progress decision
            el = sync_scalar(elapsed + (time.time() - t_seg)); flag = sync_scalar(stop["term"] or (a.max_steps and step >= a.max_steps) or el >= budget)
            p_prog = max(el / budget, step / a.max_steps if a.max_steps else 0)
            if flag: done = True; elapsed = el; break
        lr = a.lr * min(1, (step + 1) / a.warm) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(p_prog, 1.0))))
        for g in opt.param_groups: g["lr"] = lr
        lat = normalise(b["lat"].to(dev, non_blocking=True).float(), mean, std); P = b["P"].to(dev); lab = b["lab"].to(dev); ks = b["ks"].to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            hist_w, base, pf = prepare(lat, P); pred = net(hist_w, base, pf)
            mse = F.mse_loss(pred.float(), lat[:, 4:]); ce, lv = dec_loss(pred, lab, ks)
        loss = a.w_mse * mse + a.w_dec * (ce + lv)
        if not torch.isfinite(loss): log("non-finite loss at", step); opt.zero_grad(set_to_none=True); step += 1; continue
        opt.zero_grad(set_to_none=True); loss.backward(); gn = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        agg += torch.stack([loss.detach(), mse.detach(), ce.detach(), lv.detach()]); na += 1; step += 1
        if step % 50 == 0:
            m = (agg / na).tolist(); agg.zero_(); na = 0; now = time.time()
            log(f"it {step} lr {lr:.2e} loss {m[0]:.4f} mse {m[1]:.4f} ce {m[2]:.4f} lov {m[3]:.4f} gn {float(gn):.2f} | {(now - t_log) / 50:.3f} s/it prog {p_prog:.3f} mem {torch.cuda.max_memory_allocated() / 2**30:.1f}G"); t_log = now
        el_now = elapsed + (time.time() - t_seg)
        if step % 10 == 0 and sync_scalar(el_now >= next_eval) and not a.smoke_log:
            elapsed = el_now; t_seg = time.time(); do_eval("periodic"); save(lp); next_eval += budget * a.eval_frac; t_seg = time.time(); elapsed = el_now
        elif time.time() - last_save > 900 and step % 10 == 0 and not a.smoke_log:
            elapsed = el_now; save(lp); last_save = time.time()
elapsed = elapsed if done else elapsed
if not a.smoke_log: save(lp)
if stop["term"]: log("SIGTERM: checkpoint saved, exiting for restart"); sys.exit(0)
if a.smoke_log is None or True:
    do_eval("final")
    if rank == 0 and not a.smoke_log: open(f"{a.out}/FORECAST_DONE", "w").write(f"step {step} best {best:.2f}\n")
log("done")
