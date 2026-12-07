"""Stage B-fuse trainer (single GPU). Frozen Stage A + small learned temporal fusion (fuse_lib.FuseNet). cwd = GaussianWorld repo (venv python, env.sh).
  python run_fuse.py STREAM_CONFIG STAGEA_CKPT WORK --frames N [--T 8] [--drive DIR] [--resume] [--eval-every 6000] [--ckpt-every 1000] [--eval-scenes 20]
Clips of T consecutive keyframes, per-frame occupancy loss (10*CE + Lovasz) on the fused logits, truncated BPTT over the clip (--tbptt), history dropout --hist-drop,
only FuseNet trains (AdamW lr 1e-3, wd 0.01, cosine). Steps / ckpt / eval counters are in FRAMES."""
import os, sys, time, json, glob, shutil, random, argparse, numpy as np, torch
sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mmengine import Config
import front_lib, fuse_lib as FL
from timm.scheduler import CosineLRScheduler
p = argparse.ArgumentParser(); p.add_argument("config"); p.add_argument("stagea_ckpt"); p.add_argument("work")
p.add_argument("--stagea-config", default="/content/wm0/front/config_front_cached.py"); p.add_argument("--frames", type=int, default=60000); p.add_argument("--T", type=int, default=8)
p.add_argument("--lr", type=float, default=1e-3); p.add_argument("--wd", type=float, default=0.01); p.add_argument("--warmup", type=int, default=50, help="optimizer updates"); p.add_argument("--accum", type=int, default=1, help="clips per optimizer update")
p.add_argument("--hist-drop", type=float, default=0.1); p.add_argument("--tbptt", type=int, default=0, help="detach the state every N frames (0 = backprop through the whole clip)"); p.add_argument("--no-ckpt-act", action="store_true", help="disable activation checkpointing of the fusion net")
p.add_argument("--C", type=int, default=48); p.add_argument("--clip-grad", type=float, default=5.0)
p.add_argument("--drive", default=""); p.add_argument("--resume", action="store_true"); p.add_argument("--ckpt-every", type=int, default=1000); p.add_argument("--keep", type=int, default=3)
p.add_argument("--eval-every", type=int, default=0, help="frames; 0 = never"); p.add_argument("--eval-scenes", type=int, default=20); p.add_argument("--eval-at-start", action="store_true")
p.add_argument("--cache", default="/content/cache"); p.add_argument("--scale", type=float, default=0.5); p.add_argument("--workers", type=int, default=3); p.add_argument("--gpu-frac", type=float, default=0.0)
p.add_argument("--profile-sec", type=float, default=0.0); p.add_argument("--seed", type=int, default=0)
a = p.parse_args()
if a.gpu_frac: torch.cuda.set_per_process_memory_fraction(a.gpu_frac)
torch.backends.cudnn.benchmark = False; torch.manual_seed(a.seed); np.random.seed(a.seed); random.seed(a.seed)
dev = torch.device("cuda"); os.makedirs(a.work, exist_ok=True); DR = a.drive
if DR: os.makedirs(DR, exist_ok=True)
def log(*s):
    m = " ".join(str(x) for x in s); print(m, flush=True); open(a.work + "/log.txt", "a").write(m + "\n")
log("ARGS", vars(a)); log("ENV", {k: v for k, v in os.environ.items() if k.startswith("FRONT_")})
front_lib.install_cache(a.cache, a.scale)
cfg_s = Config.fromfile(a.config)                      # stream config: data only (poses, wedge masks, sequences)
_, stageA, info = FL.load_frozen_stageA(a.stagea_config, a.stagea_ckpt); log("STAGE A (frozen)", info)
box = FL.get_box(); log("box", box)
net = FL.FuseNet(C=a.C).to(dev); log(f"FuseNet trainable {FL.nparams(net) / 1e6:.3f}M params")
opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.wd)
total_upd = max(1, a.frames // (a.T * a.accum)); sched = CosineLRScheduler(opt, t_initial=total_upd, lr_min=a.lr * 0.02, warmup_t=a.warmup, warmup_lr_init=1e-5, t_in_epochs=False)
cls_w = torch.tensor(FL.CLS_W, device=dev)
step = 0; upd = 0; best = -1.0; ck = a.work + "/latest.pth"
if a.resume:
    for cand in ([DR + "/latest.pth"] if DR else []) + [ck]:
        if os.path.exists(cand):
            c = torch.load(cand, map_location="cpu"); net.load_state_dict(c["net"]); opt.load_state_dict(c["opt"]); step = c["step"]; upd = c["upd"]; best = c.get("best", -1.0); sched.step_update(upd); log("RESUMED", cand, "step", step, "upd", upd, "best", best); break
def save():
    d = dict(net=net.state_dict(), opt=opt.state_dict(), step=step, upd=upd, best=best, C=a.C)
    torch.save(d, ck + ".tmp"); os.replace(ck + ".tmp", ck)
    if DR:
        shutil.copy(ck, DR + "/latest.pth.tmp"); os.replace(DR + "/latest.pth.tmp", DR + "/latest.pth"); torch.save(dict(net=net.state_dict(), step=step, C=a.C), f"{DR}/step_{step}.pth")
        for f in sorted(glob.glob(DR + "/step_*.pth"), key=lambda f: int(f.split("_")[-1][:-4]))[:-a.keep]: os.remove(f)
def do_eval():
    global best
    vl = FL.make_stream_loader(cfg_s, a.eval_scenes, a.work + "/evalwork", min(a.workers, 3)); t0 = time.time()
    R = FL.stream_eval(stageA, net, vl, dev, box, log=lambda *s: None); net.train(); h = FL.headline(R); m = h["fuse"]["miou"]
    if DR: open(DR + "/evals.jsonl", "a").write(json.dumps(dict(step=step, mIoU_pts=m, headline=h, time=time.time())) + "\n")
    json.dump(R, open(f"{a.work}/eval_step{step}.json", "w"), default=float)
    if m > best:
        best = m
        if DR: torch.save(dict(net=net.state_dict(), step=step, C=a.C, mIoU_pts=m), DR + "/best.pth")
    log(f"EVALSUM step {step} fuse {m:.2f} | single {h['single']['miou']:.2f} | " + " ".join(f"{k} {v['miou']:.2f}" for k, v in h.items() if k.startswith("ema")) + f" | flicker " + " ".join(f"{k} {v['flicker']}" for k, v in h.items()) + f" | best {best:.2f} ({time.time() - t0:.0f}s)")
    save()
if a.eval_at_start and step == 0: do_eval()

nsamp = max(1, (a.frames - step) // a.T); tl = FL.make_train_loader(cfg_s, a.T, nsamp, a.workers)
log(f"trainable {FL.nparams(net) / 1e6:.3f}M | frames {a.frames} T {a.T} accum {a.accum} total updates {total_upd} | clips {nsamp}")
net.train(); opt.zero_grad(set_to_none=True); losses = []; lossesA = []; nclip = 0; t0 = time.time(); last_log = step; next_ck = (step // a.ckpt_every + 1) * a.ckpt_every
next_ev = (step // a.eval_every + 1) * a.eval_every if a.eval_every else None; gn = torch.tensor(0.0); tstart = time.time(); nonfinite = 0
for imgs, metas, label in tl:
    if step >= a.frames: break
    imgs, label = imgs.to(dev, non_blocking=True), label.to(dev, non_blocking=True); n, masks, l2g = FL.scene_meta(metas, label, dev)
    st = FL.Stream(); ltot = 0.0; cl = 0.0; cA = 0.0; nl = 0
    for i in range(n):
        with torch.no_grad():
            L = FL.stageA_logits(stageA, imgs, metas, label, i)
        drop = i > 0 and random.random() < a.hist_drop
        if drop: st.reset()
        if a.tbptt and i % a.tbptt == 0 and st.S is not None: st.S = st.S.detach()
        Fb = FL.fuse_step(net, st, L, masks[i], l2g[i], box, ckpt=not a.no_ckpt_act)
        lab = label[0, i].long()[box]; loss = FL.fuse_loss(Fb, lab, cls_w)
        with torch.no_grad(): lA = FL.fuse_loss(L[(slice(None),) + box], lab, cls_w)
        if not torch.isfinite(loss): nonfinite += 1; log("NONFINITE", step, i); st.reset(); continue
        ltot = ltot + loss; cl += float(loss); cA += float(lA); nl += 1
    if nl == 0 or not torch.is_tensor(ltot) or not ltot.requires_grad: continue      # clip of 1 frame / all history dropped: nothing to learn
    (ltot / nl / a.accum).backward(); losses.append(cl / nl); lossesA.append(cA / nl); step += n; nclip += 1
    if nclip % a.accum == 0:
        gn = torch.nn.utils.clip_grad_norm_(net.parameters(), a.clip_grad)
        if torch.isfinite(gn): opt.step()
        opt.zero_grad(set_to_none=True); upd += 1; sched.step_update(upd)
    if step // 50 != (step - n) // 50 or nclip == 1:
        torch.cuda.synchronize(); dt = (time.time() - t0) / max(1, step - last_log); t0 = time.time(); last_log = step
        log(f"step {step}/{a.frames} loss {np.mean(losses[-10:]):.4f} lossA(StageA) {np.mean(lossesA[-10:]):.4f} gn {float(gn):.3f} lr {opt.param_groups[0]['lr']:.2e} s/frame {dt:.3f} upd {upd}/{total_upd} mem_max {torch.cuda.max_memory_allocated() / 1e9:.2f}GB")
    if a.profile_sec and time.time() - tstart > a.profile_sec: log("PROFILE time limit"); break
    if step >= next_ck: next_ck += a.ckpt_every; save(); log("CKPT", step)
    if next_ev and step >= next_ev: next_ev += a.eval_every; do_eval(); t0 = time.time(); last_log = step; net.train()
if step >= a.frames or not a.profile_sec:
    save(); do_eval() if a.eval_every else None
    open(a.work + "/STAGE_DONE", "w").write(json.dumps(dict(step=step, best=best)))
    if DR: open(DR + "/STAGE_DONE", "w").write(json.dumps(dict(step=step, best=best)))
log("DONE step", step, f"{time.time() - tstart:.0f}s")
