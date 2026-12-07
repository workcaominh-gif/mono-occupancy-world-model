"""Stage B: streaming fine-tune (front-only world model). cwd = GaussianWorld repo (venv python). Warm start = stage A best.pth.
 run_stream.py CONFIG WORK --warm STAGE_A_BEST --cache DIR --drive DRIVE_DIR --frames TOTAL_FRAMES [--resume]
Official recipe (train_stream.py): per scene sample of T consecutive keyframes, per frame forward+backward+step with history detached;
history dropped with prob p after each frame (T = min(38, scene len) always; p schedule 0.2/0.1/0.05/0.033/0 over 1/6,1/6,1/6,1/6,1/3 of frames); perception (backbone+neck) frozen."""
import sys, os, time, json, argparse, glob, pickle, shutil, random, numpy as np, torch
sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mmengine import Config
import front_lib
from utils.iou_eval import IOUEvalBatch
from timm.scheduler import CosineLRScheduler
from torch.utils.data import DataLoader, RandomSampler
p = argparse.ArgumentParser()
p.add_argument("config"); p.add_argument("work"); p.add_argument("--warm", required=True); p.add_argument("--cache", required=True); p.add_argument("--scale", type=float, default=0.5)
p.add_argument("--drive", default=""); p.add_argument("--frames", type=int, default=28000); p.add_argument("--lr", type=float, default=2e-4); p.add_argument("--warmup", type=int, default=1000)
p.add_argument("--eval-every", type=int, default=1500); p.add_argument("--eval-scenes", type=int, default=20); p.add_argument("--patience", type=int, default=3); p.add_argument("--min-gain", type=float, default=0.3)
p.add_argument("--ckpt-every", type=int, default=0); p.add_argument("--keep", type=int, default=2); p.add_argument("--workers", type=int, default=6); p.add_argument("--resume", action="store_true"); p.add_argument("--profile", type=int, default=0)
p.add_argument("--ckpt-keep-every", type=int, default=0, help="ckpts/: keep every Nth-step snapshot forever (0 = keep all), plus the newest 3")
p.add_argument("--no-full-eval", action="store_true", help="old (a)-only eval"); p.add_argument("--eval-min", type=int, default=2000, help="floor for --eval-every")
p.add_argument("--ddp", type=int, default=1, help="N ranks under torchrun: every rank streams its OWN scene sequence, gradients are averaged over ranks every frame-update (global frames/update = N). --frames/--warmup/--eval-every/--ckpt-every stay in GLOBAL frames. Rank 0 logs/evals/saves.")
p.add_argument("--scenes-per-step", type=int, default=1, help="K independent scene streams (separate histories, interleaved frame by frame in this process); gradients of the K frame-losses are averaged and ONE optimizer step is taken per K frame-updates (official recipe: 8 scenes per step). --frames/--warmup/--eval-every/--ckpt-every stay in frames seen. Default 1 = unchanged.")
a = p.parse_args()
K = max(1, a.scenes_per_step)
CAM_DROP = float(os.environ.get("FRONT_CAM_DROP", "0") or 0)   # opt-in (default OFF): learned camera dropout, see the training loop
W = int(os.environ.get("WORLD_SIZE", "1")); RANK = int(os.environ.get("RANK", "0")); MAIN = RANK == 0
if a.ddp > 1 or W > 1:
    assert a.ddp == W, f"--ddp {a.ddp} but WORLD_SIZE {W} (launch with torchrun --nproc_per_node={a.ddp})"
    import datetime, torch.distributed as dist
    SMOKE1 = os.environ.get("FRONT_DDP_SMOKE_1GPU") == "1"   # logic smoke only: both ranks share ONE gpu (gloo backend); never used for real runs
    torch.cuda.set_device(0 if SMOKE1 else int(os.environ.get("LOCAL_RANK", RANK))); dist.init_process_group("gloo" if SMOKE1 else "nccl", timeout=datetime.timedelta(hours=3))   # rank 0 evals for minutes while the others wait at the next all-reduce
torch.manual_seed(int(time.time()) % 100000 + 7919 * RANK); np.random.seed((int(time.time()) + 104729 * RANK) % 2**31); random.seed(int(time.time()) + 15485863 * RANK)   # different scene streams per rank
a.eval_every = max(a.eval_every, a.eval_min)   # 20-scene stream eval is ~800 frames (~3-4 min): 2 evals in the 4000-frame window
torch.backends.cudnn.benchmark = True; torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
if os.environ.get("GPU_FRAC"): torch.cuda.set_per_process_memory_fraction(float(os.environ["GPU_FRAC"]))   # smoke tests next to a training run
cfg = Config.fromfile(a.config); os.makedirs(a.work, exist_ok=True)
from model import build_model
from dataset import OPENOCC_DATASET, OPENOCC_DATAWRAPPER, custom_collate_fn
from loss import GPD_LOSS
loss_func = GPD_LOSS.build(cfg.loss).cuda()
def log(*s):
    if not MAIN: return
    m = " ".join(str(x) for x in s); print(m, flush=True); open(a.work + "/log.txt", "a").write(m + "\n")
log("cache", front_lib.install_cache(a.cache, a.scale)["n"])
import stream_eval_lib
log("ENV", {k: v for k, v in os.environ.items() if k.startswith("FRONT_")})
def subset_pkl(src, n, dst):
    d = pickle.load(open(src, "rb")); ks = sorted(d["infos"])[:n]; d["infos"] = {k: d["infos"][k] for k in ks}; pickle.dump(d, open(dst, "wb")); return dst
def loader(dc, wc, train, nsamp=None, T=None):
    dc = dict(dc); 
    if T: dc["num_frames"] = T
    w = OPENOCC_DATAWRAPPER.build(wc, default_args={'in_dataset': OPENOCC_DATASET.build(dc)})
    nw = a.workers if train else 3
    return DataLoader(w, batch_size=1, sampler=RandomSampler(w, replacement=True, num_samples=nsamp) if train else None, shuffle=False, num_workers=nw,
                      collate_fn=custom_collate_fn, pin_memory=True, persistent_workers=False, prefetch_factor=2)
# model + warm start (stage A best: full model incl. backbone; future_decoder has only non-persistent buffers)
model = build_model(cfg.model)
c = torch.load(a.warm, map_location="cpu"); sdw = c.get("model", c.get("state_dict", c)); sdw = {k.replace("module.", "", 1): v for k, v in sdw.items()}
msd = model.state_dict(); sdw = {k: v for k, v in sdw.items() if k in msd and msd[k].shape == v.shape}
NEW_MODS = ("future_decoder.hist_gate.", "future_decoder.reseed_keep.", "cam_missing")   # FRONT_HIST_GATE / FRONT_RESEED_FRAC modules: may be absent in the warm checkpoint (keep their init); every other key stays strict
_new_missing = [k for k in msd if k not in sdw and k.startswith(NEW_MODS)]
_miss = [k for k in msd if k not in sdw and not k.startswith("future_decoder") and not k.startswith(NEW_MODS)]
log("WARM", a.warm, "step", c.get("step"), model.load_state_dict(sdw, strict=False), "n_loaded", len(sdw), "of", len(msd), "| new modules left at init:", len(_new_missing), _new_missing[:3])
assert not _miss, ("warm checkpoint misses model keys", _miss[:10])
for n, q in model.named_parameters():
    if n.startswith("backbone") or n.startswith("neck") or n == "lifter.anchor": q.requires_grad_(False)   # official freeze_perception=True, anchor_grad=False
model = model.cuda()
if W > 1:
    for t_ in list(model.parameters()) + list(model.buffers()): dist.broadcast(t_.data, 0)   # identical start on every rank
vl = None
if MAIN:
    sub = subset_pkl(cfg.val_dataset_config.imageset, a.eval_scenes, a.work + "/val_sub.pkl"); vdc = dict(cfg.val_dataset_config); vdc["imageset"] = sub
    vl = loader(vdc, cfg.val_wrapper_config, False)
params = [q for q in model.parameters() if q.requires_grad]
opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01)
KS = K * W   # frames seen per optimizer step
sched = CosineLRScheduler(opt, t_initial=max(1, a.frames // KS), lr_min=a.lr * 0.1, warmup_t=max(1, a.warmup // KS), warmup_lr_init=1e-6, t_in_epochs=False)
# (T, p_drop, share of total frames): official train_stream.py = whole scene (T=38 cap) in every phase, only the history dropout changes
PH = [(38, 0.2, 1/6), (38, 0.1, 1/6), (38, 0.05, 1/6), (38, 0.033, 1/6), (38, 0.0, 1/3)]
if os.environ.get("FRONT_LEN_CURRICULUM") == "1": PH = [(5, 0.2, 1/6), (10, 0.1, 1/6), (20, 0.05, 1/6), (30, 0.033, 1/6), (38, 0.0, 1/3)]   # opt-in (paper's T=5->10->20->30->38 schedule; the released code does not use it)
bounds = np.cumsum([int(f * a.frames) for _, _, f in PH]); bounds[-1] = a.frames
# EMA of the weights (FRONT_EMA=<decay per optimizer step (= per frame)>, default OFF). Same mechanism as run_front.py: eval / best.pth / step snapshots use the EMA, latest.pth also carries raw weights + EMA for resume.
EMA_D = float(os.environ.get("FRONT_EMA", "0") or 0); ema = None; ema_n = 0; _msd = None; _ef = _mf = _ok = None
def ema_setup(src=None):
    global ema, _msd, _ef, _mf, ema_n, _ok
    _msd = model.state_dict()      # tensors share storage with the live params/buffers
    ema = {k: (src[k] if src is not None and k in src else v).detach().clone().to(v.device) for k, v in _msd.items()}; ema_n = 0
    fk = [k for k, v in _msd.items() if v.is_floating_point()]; _ef = [ema[k] for k in fk]; _mf = [_msd[k] for k in fk]; _ok = [k for k in _msd if k not in set(fk)]
@torch.no_grad()
def ema_update():
    global ema_n
    ema_n += 1; d = min(EMA_D, (1 + ema_n) / (10 + ema_n))     # warm-up so the first updates are a plain running average
    torch._foreach_mul_(_ef, d); torch._foreach_add_(_ef, _mf, alpha=1 - d)
    for k in _ok: ema[k].copy_(_msd[k])
@torch.no_grad()
def swap_in(sd):
    bk = {k: v.clone() for k, v in _msd.items()}
    for k, v in _msd.items(): v.copy_(sd[k])
    return bk
def snap():
    return dict(model=(ema if ema is not None else model.state_dict()), step=step)
step = 0; best = -1.0; bad = 0; hist = []; DR = a.drive; ck = a.work + "/latest.pth"
if DR: os.makedirs(DR, exist_ok=True)
if a.resume:
    for cand in ([DR + "/latest.pth"] if DR else []) + [ck]:
        if os.path.exists(cand):
            c = torch.load(cand, map_location="cpu"); _rm = {k: v for k, v in c["model"].items()}
            _nm = [k for k in msd if k not in _rm and k.startswith(NEW_MODS)]; _rm.update({k: v for k, v in model.state_dict().items() if k in _nm})   # resume from a ckpt made before the new modules existed: they keep their init
            model.load_state_dict(_rm)
            try: opt.load_state_dict(c["opt"])
            except ValueError as e: assert _nm, e; log("RESUME: optimizer state does not cover the new modules -> fresh AdamW state (moments reset)")
            step = c["step"]; best, bad, hist = c["best"], c["bad"], c["hist"]; sched.step_update(step // KS); log("RESUMED", cand, step, best, bad)
            if EMA_D > 0: ema_setup(c.get("ema")); ema_n = c.get("ema_n", 0) if c.get("ema") is not None else 0; log("EMA", EMA_D, "restored" if c.get("ema") is not None else "re-initialised", "ema_n", ema_n)
            break
if EMA_D > 0 and ema is None: ema_setup(); log("EMA", EMA_D, "initialised from the warm-start weights")
log("TRAINABLE", len(params), "tensors; lifter.anchor trainable:", any(n == "lifter.anchor" and q.requires_grad for n, q in model.named_parameters()), [n for n, q in model.named_parameters() if q.requires_grad][:6], "...")
log(f"trainable {sum(q.numel() for q in params)/1e6:.1f}M frames {a.frames} phases {PH} scenes-per-step {K} ranks {W}")
log(f"CAM_DROP p={CAM_DROP} ({'ON: per clip with prob p, camera blacked out for a random run of 1-6 consecutive keyframes (never frame 0), fed through front_lib.blackout_step = the blackout-eval path; loss on those frames = the normal occupancy loss' if CAM_DROP > 0 else 'OFF'}) | CAM_MISSING_EMB {'ON (model.cam_missing zero-init, %s)' % list(model.cam_missing.shape) if hasattr(model, 'cam_missing') else 'OFF'}")
def save():
    if not MAIN: return
    d = dict(model=model.state_dict(), opt=opt.state_dict(), step=step, best=best, bad=bad, hist=hist)
    if ema is not None: d["ema"] = ema; d["ema_n"] = ema_n
    torch.save(d, ck + ".tmp"); os.replace(ck + ".tmp", ck)
    if DR:
        shutil.copy(ck, DR + "/latest.pth.tmp"); os.replace(DR + "/latest.pth.tmp", DR + "/latest.pth"); torch.save(snap(), f"{DR}/step_{step}.pth")
        for f in sorted(glob.glob(DR + "/step_*.pth"), key=lambda f: int(f.split("_")[-1][:-4]))[:-a.keep]: os.remove(f)
@torch.no_grad()
def evaluate():
    model.eval(); sem = IOUEvalBatch(18, bs=2, ignore=[0]); geo = IOUEvalBatch(2, bs=2, ignore=[]); t0 = time.time(); n = 0
    for imgs, metas, label in vl:
        imgs, label = imgs.cuda(), label.cuda(); hist_a = None
        for i in range(imgs.shape[1]):
            out = model(imgs=imgs[:, i], metas=metas[0][i], label=label[:, i:i+1], history_anchor=hist_a); hist_a = out["history_anchor"]
            pr = out["ce_input"].argmax(1).long(); lb = out["ce_label"].long(); m = metas[0][i][0]["front_mask"]; m = torch.as_tensor(m[out["front_box"]] if out.get("front_box") is not None else m).cuda().flatten()   # FRONT_CROP: box only
            pr, lb = pr.flatten(1)[:, m].cpu(), lb.flatten(1)[:, m].cpu(); sem.addBatch(pr, lb); geo.addBatch(((pr > 0) & (pr < 17)).long(), ((lb > 0) & (lb < 17)).long()); n += 1
    s = sem.getIoU(); g = geo.getIoU()
    return dict(frames=n, mIoU=[float(x) for x in s[:, 1:17].mean(-1)], IoU=[float(x) for x in g[:, 1]], per_class_last=[float(x) for x in s[-1, 1:17]], seconds=time.time() - t0)
def do_eval():
    global best, bad
    if not MAIN: return False
    bk = swap_in(ema) if ema is not None else None      # model selection / best.pth / snapshots use the EMA weights
    try:
        if a.no_full_eval: r = evaluate()
        else:
            r = stream_eval_lib.full_eval(model, vl, IOUEvalBatch, max_scenes=None, log=log)
            for l in stream_eval_lib.summarize(r): log(l)
    finally:
        if bk is not None: swap_in(bk)
    m = r["mIoU"][-1]; pts = 100 * m if m <= 1.5 else m
    if DR: open(DR + "/evals.jsonl", "a").write(json.dumps(dict(step=step, mIoU_pts=pts, ema=EMA_D, **r, time=time.time())) + "\n")
    bad = 0 if pts > best + a.min_gain else bad + 1
    if pts > best:
        best = pts
        if DR: torch.save(dict(model=model.state_dict(), step=step, mIoU_pts=pts), DR + "/best.pth")
    hist.append(pts); log(f"EVALSUM stream step {step} mIoU_pts {pts:.2f} IoU {r['IoU'][-1]:.4f} best {best:.2f} bad {bad}/{a.patience} ({r['seconds']:.0f}s)"); save()
    return bad >= a.patience
def sync_grads(ok, nfr=0):
    """average the gradients of the ranks that produced a finite loss (a rank without a frame / with a non-finite loss contributes nothing). Returns the number of contributing ranks."""
    buf = torch.cat([(q.grad if q.grad is not None else torch.zeros_like(q)).flatten() for q in params] + [torch.tensor([1.0 if ok else 0.0, float(nfr)], device="cuda")])
    if not ok: buf[:-2].zero_()
    dist.all_reduce(buf); n_ok = int(round(float(buf[-2]))); sync_grads.frames = int(round(float(buf[-1])))   # total frames of this update over all ranks (ranks with shorter scenes contribute fewer) -> `step` stays identical on every rank
    if n_ok > 0:
        buf[:-2] /= n_ok; o = 0
        for q in params:
            k = q.numel(); q.grad = buf[o:o + k].view_as(q).clone(); o += k
    return n_ok
bo_losses = []; nbo_losses = []; stop = False; nonfinite = 0; t0 = time.time(); next_eval = (step // a.eval_every + 1) * a.eval_every; losses = []
next_ckpt = (step // a.ckpt_every + 1) * a.ckpt_every if a.ckpt_every else None; nupd = 0; ev_t = 0.0
for ph, (T, pd, _) in enumerate(PH):
    lo = bounds[ph - 1] if ph else 0
    if step >= bounds[ph] or stop: continue
    nsamp = max(1, int((bounds[ph] - max(step, lo)) / T / W)); tl = loader(cfg.train_dataset_config, cfg.train_wrapper_config, True, nsamp, T)
    log(f"PHASE {ph}: T={T} p_drop={pd} samples/rank={nsamp} ranks={W}")
    def groups(it, k):   # K scenes per optimizer step (K=1: one scene per group = the old loop)
        buf = []
        for x in it:
            buf.append(x)
            if len(buf) == k: yield buf; buf = []
        if buf: yield buf
    for grp in groups(tl, K):
        grp = [(im.cuda(non_blocking=True), mt, lb.cuda(non_blocking=True)) for im, mt, lb in grp]; hs = [None] * len(grp); model.train(); model.backbone.eval()
        n_locs = [g[0].shape[1] for g in grp]; n_loc = max(n_locs); n_it = n_loc
        blk = []   # FRONT_CAM_DROP: per clip, with prob p, one run of 1-6 consecutive blacked-out keyframes starting at frame >= 1 (frame 0 has no memory and always sees the camera)
        for nk_ in n_locs:
            if CAM_DROP > 0 and nk_ > 1 and random.random() < CAM_DROP: s0 = random.randint(1, nk_ - 1); blk.append(set(range(s0, min(nk_, s0 + random.randint(1, 6)))))
            else: blk.append(set())
        if W > 1: nt = torch.tensor([n_loc], device="cuda"); dist.all_reduce(nt, op=dist.ReduceOp.MAX); n_it = int(nt)   # ranks must run the same number of all-reduces
        for i in range(n_it):
            act = [k for k in range(len(grp)) if i < n_locs[k]]; lsum = 0.0; n_ok_loc = 0
            opt.zero_grad(set_to_none=True)
            for k in act:   # one frame of every active stream; history detached, so each backward frees its graph before the next stream (gradients accumulate, scaled to an average)
                imgs, metas, label = grp[k]
                is_bo = i in blk[k] and hs[k] is not None   # (a history dropped by the p_drop reset above has nothing to carry -> that frame stays a normal camera frame)
                if is_bo: out = front_lib.blackout_step(model, metas[0][i], label[:, i:i+1], hs[k])   # no images; loss below is against THIS frame's label
                else: out = model(imgs=imgs[:, i], metas=metas[0][i], label=label[:, i:i+1], history_anchor=hs[k])
                hs[k] = out["history_anchor"]
                if not is_bo and random.random() < pd: hs[k] = None
                loss, ld = loss_func(out)
                (bo_losses if is_bo else nbo_losses).append(float(loss)) if torch.isfinite(loss) else None
                if not torch.isfinite(loss): nonfinite += 1; log("NONFINITE", step); hs[k] = None; continue
                (loss / len(act)).backward(); lsum += float(loss); n_ok_loc += 1
            loss = (lsum / n_ok_loc) if n_ok_loc else None; nfr = max(1, len(act))   # frames seen by this update (per rank)
            if W > 1: n_ok = sync_grads(loss is not None, len(act)); nfr_all = sync_grads.frames   # identical on all ranks
            else: n_ok = 1 if loss is not None else 0; nfr_all = nfr
            if n_ok == 0: step += max(1, nfr_all); sched.step_update(step // KS); continue
            gn = torch.nn.utils.clip_grad_norm_(params, 35)
            if torch.isfinite(gn): opt.step()
            if ema is not None: ema_update()
            step += max(1, nfr_all); nupd += 1; sched.step_update(step // KS)
            if loss is not None: losses.append(float(loss))
            if nupd % 50 == 0 or nupd == 1:
                torch.cuda.synchronize(); dt = (time.time() - t0) / (50 if nupd > 1 else 1); t0 = time.time()
                log(f"step {step}/{a.frames} T={T} loss {np.mean(losses[-50:]):.4f} gn {float(gn):.2f} lr {opt.param_groups[0]['lr']:.2e} s/frame {dt / (W * nfr):.3f} s/update {dt:.3f} ranks {W} K {K} mem {torch.cuda.max_memory_allocated()/1e9:.1f}GB" + (f" | camdrop: blackout frames {len(bo_losses)} loss {np.mean(bo_losses[-50:]) if bo_losses else float('nan'):.3f} vs camera frames {len(nbo_losses)} loss {np.mean(nbo_losses[-200:]) if nbo_losses else float('nan'):.3f}" if CAM_DROP > 0 else ""))
            if a.profile and step >= a.profile: sys.exit(0)
            if next_ckpt is not None and step >= next_ckpt:
                next_ckpt += a.ckpt_every
                if DR and MAIN:
                    os.makedirs(DR + "/ckpts", exist_ok=True); torch.save(snap(), DR + f"/ckpts/step_{step}.pth.tmp"); os.replace(DR + f"/ckpts/step_{step}.pth.tmp", DR + f"/ckpts/step_{step}.pth"); save(); log("CKPT", step)
                    if a.ckpt_keep_every:
                        cks = sorted(glob.glob(DR + "/ckpts/step_*.pth"), key=lambda f: int(f.split("_")[-1][:-4]))
                        for f in cks[:-3]:
                            if int(f.split("_")[-1][:-4]) % a.ckpt_keep_every: os.remove(f)
            if step >= next_eval:
                next_eval += a.eval_every
                es = do_eval() if MAIN else False
                if W > 1: fl = torch.tensor([1 if es else 0], device="cuda"); dist.broadcast(fl, 0); es = bool(fl.item())
                if es: log("EARLY STOP"); stop = True; break
                model.train(); model.backbone.eval(); t0 = time.time()
        if stop: break
if not stop and (not hist or step % a.eval_every != 0): do_eval()
if W > 1: dist.barrier()
if DR and MAIN: torch.save(snap(), DR + "/final.pth")      # last-step weights (EMA if on), besides best.pth (best streaming mIoU)
for d in ((a.work, DR) if MAIN else ()):
    if d: open(d + "/STAGE_DONE", "w").write(json.dumps(dict(step=step, best=best, early_stop=stop)))
