"""run_six.py = run_front.py (train mode) with 6-camera sampling: items are (keyframe, camera) pairs (sixcam_lib.py), CAM_FRONT >= 1/3 of the samples,
 a CAM_FRONT-only final stretch (--front-only-last), per-camera loss logging and a cheap side-camera eval for information. Everything else is run_front.py.
---- original run_front.py doc ----
Single-GPU train / eval / 6-cam reference for the front-only model. cwd = GaussianWorld repo (venv python).
 train: run_front.py train CONFIG WORK --max-steps N [--eval-scenes 20] [--resume]
 ref  : run_front.py ref OFFICIAL_EVAL_CONFIG CKPT_BASE VAL_PKL_FULL --eval-scenes 20     (released 6-cam R101, front-frustum metric)"""
import os
if os.environ.get("FRONT_TF32") == "1": os.environ["SPCONV_ALLOW_TF32"] = "1"   # spconv fp32 convs on TF32 tensor cores (read when spconv is first imported -> must precede every other import)
import sys, time, json, argparse, glob, pickle, numpy as np, torch
sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mmengine import Config
import front_lib, sixcam_lib
from utils.iou_eval import IOUEvalBatch
from timm.scheduler import CosineLRScheduler
p = argparse.ArgumentParser()
p.add_argument("mode"); p.add_argument("config"); p.add_argument("work"); p.add_argument("extra", nargs="*")
p.add_argument("--max-steps", type=int, default=0); p.add_argument("--epochs", type=int, default=1)
p.add_argument("--eval-scenes", type=int, default=20); p.add_argument("--resume", action="store_true")
p.add_argument("--warm", default="work/ckpt/ckpt_base.pth")
p.add_argument("--lr", type=float, default=4e-4); p.add_argument("--warmup", type=int, default=500)
p.add_argument("--cache", default=""); p.add_argument("--scale", type=float, default=0.5); p.add_argument("--workers", type=int, default=10)
p.add_argument("--drive", default=""); p.add_argument("--eval-every", type=int, default=1500); p.add_argument("--patience", type=int, default=3)
p.add_argument("--min-gain", type=float, default=0.3, help="mIoU points; stop after `patience` evals each gaining less than this over the best (--patience 0 disables early stopping)")
p.add_argument("--ckpt-every", type=int, default=0, help="also write a permanent model-only snapshot DR/ckpts/step_N.pth every N steps (+ resumable latest)"); p.add_argument("--accum", type=int, default=1, help="gradient accumulation: optimizer step every N images (effective batch N); step/log/eval/ckpt counters stay in images")
p.add_argument("--init-from", default="", help="model-only weights (dict key model) loaded after warm-start; fresh optimizer/schedule; ignored when a latest.pth is resumed")
p.add_argument("--ckpt-keep-every", type=int, default=0, help="prune DR/ckpts/step_N.pth unless N is a multiple of this (0 = keep all)")
p.add_argument("--front-only-last", type=int, default=0, help="the last N samples of the run are CAM_FRONT-only"); p.add_argument("--side-cam", type=int, default=1, help="cam id (sixcam_lib.CAMS) of the info-only side eval"); p.add_argument("--side-scenes", type=int, default=5)
p.add_argument("--ddp", type=int, default=1, help="data-parallel ranks; launch with torchrun --nproc_per_node=N (N == --ddp). --accum stays the GLOBAL images per optimizer update (per-rank accumulation = accum/N)")
p.add_argument("--stop-at", type=int, default=0, help="stop (after the eval at that step) when step >= N, while --max-steps still defines the cosine total (branch experiments)"); p.add_argument("--bs", type=int, default=1); p.add_argument("--keep", type=int, default=2); p.add_argument("--profile", type=int, default=0); p.add_argument("--amp-all", action="store_true")
a = p.parse_args()
if os.environ.get("GPU_FRAC"): torch.cuda.set_per_process_memory_fraction(float(os.environ["GPU_FRAC"]))   # smoke tests next to a running job
torch.backends.cudnn.benchmark = True; torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True   # (torch matmul/cudnn TF32 were already ON in this trainer; FRONT_TF32=1 adds spconv)
if os.environ.get("FRONT_TF32") == "1": torch.set_float32_matmul_precision("high")
# ---- data parallel (opt-in: --ddp N under torchrun). step/total/eval/ckpt/sched/EMA stay in GLOBAL images / global updates.
import datetime, contextlib, torch.distributed as dist
W = 1; RANK = 0; DDP_ON = a.ddp > 1
if DDP_ON:
    W = int(os.environ["WORLD_SIZE"]); RANK = int(os.environ["RANK"]); LRANK = int(os.environ.get("LOCAL_RANK", RANK))
    assert W == a.ddp, f"--ddp {a.ddp} but torchrun world size {W}"
    ngpu = torch.cuda.device_count(); shared = ngpu < W        # fewer GPUs than ranks -> ranks share cuda devices (NCCL refuses that) -> gloo
    backend = os.environ.get("FRONT_DDP_BACKEND", "gloo" if shared else "nccl")
    torch.cuda.set_device(LRANK % ngpu)
    if shared: os.environ["LOCAL_RANK"] = "0"     # mmengine's logger indexes CUDA_VISIBLE_DEVICES by LOCAL_RANK (IndexError when ranks share one GPU)
    dist.init_process_group(backend, timeout=datetime.timedelta(minutes=120))   # rank 0 evaluates for minutes while the others wait
    assert a.accum % W == 0, "--accum (global images per update) must be divisible by --ddp"
    torch.manual_seed(1000 + RANK)     # per-rank augmentation streams (model init is overwritten by DDP's rank-0 broadcast / the checkpoint)
IS0 = RANK == 0
ACC_G = max(1, a.accum); ACC_R = ACC_G // W      # global images per update / micro-steps per rank per update
cfg = Config.fromfile(a.config); os.makedirs(a.work, exist_ok=True)
if a.mode != 'ref': cfg.train_loader_config['num_workers'] = a.workers; cfg.val_loader_config['num_workers'] = 4 if IS0 else 0; cfg.train_loader_config['batch_size'] = a.bs
import shutil
from model import build_model
from dataset import build_dataloader
from loss import GPD_LOSS
if os.environ.get("FRONT_LOSS_V2") == "1":   # branch B: extra losses on the front wedge (label 0 = ignore also covers everything outside the wedge)
    cfg.loss.loss_cfgs.append(dict(type="FrontBinaryLovasz", weight=1.0, empty_idx=17, ignore_label=0))
    cfg.loss.loss_cfgs.append(dict(type="Sem_Scal_Loss", weight=1.0, ignore_label=0, sem_cls_range=[1, 17], input_dict={"pred": "ce_input", "ssc_target": "ce_label"}))
    cfg.loss.loss_cfgs.append(dict(type="Geo_Scal_Loss", weight=1.0, ignore_label=0, empty_idx=17, input_dict={"pred": "ce_input", "ssc_target": "ce_label"}))
if os.environ.get("FRONT_RETURN_ALL") == "1": cfg.model.encoder.return_layer_idx = [0, 1, 2, 3]   # supervise every refine block (F=4 layers) instead of [2, 3]
loss_func = GPD_LOSS.build(cfg.loss).cuda()
TOTAL_FOR_SAMPLER = a.max_steps
def make_loaders(cfg, wl=None):
    from dataset import OPENOCC_DATASET, OPENOCC_DATAWRAPPER, custom_collate_fn
    from torch.utils.data import DataLoader
    from torch.utils.data.distributed import DistributedSampler
    out = []
    for dc, wc, lc in ((cfg.train_dataset_config, cfg.train_wrapper_config, cfg.train_loader_config), (cfg.val_dataset_config, cfg.val_wrapper_config, cfg.val_loader_config)):
        w = OPENOCC_DATAWRAPPER.build(wc, default_args={'in_dataset': OPENOCC_DATASET.build(dc)})
        nw = lc['num_workers']
        smp = sixcam_lib.SixSampler(len(w) // len(dc.get('cams', [0] * 6)), W, RANK, seed=0, total=TOTAL_FOR_SAMPLER, front_last=a.front_only_last, ncam=len(dc['cams'])) if lc['shuffle'] else None   # same seed on all ranks -> disjoint shards
        out.append(DataLoader(w, batch_size=lc['batch_size'], shuffle=lc['shuffle'] and smp is None, sampler=smp, num_workers=nw, collate_fn=custom_collate_fn, pin_memory=True,
                              persistent_workers=nw > 0, prefetch_factor=4 if nw > 0 else None, drop_last=lc['shuffle']))
    return out
def log(*s):
    if not IS0: return
    m = " ".join(str(x) for x in s); print(m, flush=True); open(a.work + "/log.txt", "a").write(m + "\n")

def subset_pkl(src, n, dst):
    d = pickle.load(open(src, "rb")); ks = sorted(d["infos"])[:n]; d["infos"] = {k: d["infos"][k] for k in ks}
    pickle.dump(d, open(dst, "wb")); return dst

@torch.no_grad()
def evaluate(model, loader, tag):
    model.eval(); sem = geo = None; t0 = time.time(); n = 0
    for imgs, metas, label in loader:
        imgs, label = imgs.cuda(), label.cuda()
        out = model(imgs=imgs, metas=metas, label=label, test_mode=True)
        pr = out["ce_input"].argmax(1).long(); lb = out["ce_label"].long()      # (2,200,200,16)
        if sem is None: nl = pr.shape[0]; sem = IOUEvalBatch(18, bs=nl, ignore=[0]); geo = IOUEvalBatch(2, bs=nl, ignore=[])    # one row per returned encoder layer (last = final)
        mm_ = metas[0]["front_mask"]; mm_ = mm_[out["front_box"]] if out.get("front_box") is not None else mm_     # FRONT_CROP: outputs are the box only
        m = torch.as_tensor(mm_).cuda().flatten()
        pr, lb = pr.flatten(1)[:, m].cpu(), lb.flatten(1)[:, m].cpu()
        sem.addBatch(pr, lb); geo.addBatch(((pr > 0) & (pr < 17)).long(), ((lb > 0) & (lb < 17)).long()); n += 1
    s = sem.getIoU(); g = geo.getIoU()
    res = dict(tag=tag, frames=n, mIoU=[float(x) for x in s[:, 1:17].mean(-1)], IoU=[float(x) for x in g[:, 1]],
               per_class_last=[float(x) for x in s[-1, 1:17]], seconds=time.time() - t0)
    log("EVAL", json.dumps(res)); json.dump(res, open(f"{a.work}/eval_{tag}.json", "w")); return res

if a.mode == "ref":      # released 6-camera R101 base ckpt (official base_eval config, single frame), scored ONLY on the CAM_FRONT frustum voxels. No training.
    from utils.load_save_util import revise_ckpt
    ckpt, vpkl = a.extra[0], a.extra[1]          # vpkl = 20-scene 6-cam val pkl with local paths
    cfg.val_dataset_config.imageset = vpkl; cfg.val_dataset_config.num_frames = 1
    from dataset import OPENOCC_DATASET, OPENOCC_DATAWRAPPER, custom_collate_fn
    from torch.utils.data import DataLoader
    ds = OPENOCC_DATASET.build(cfg.val_dataset_config); w = OPENOCC_DATAWRAPPER.build(cfg.val_wrapper_config, default_args={'in_dataset': ds})
    vl = DataLoader(w, batch_size=1, shuffle=False, num_workers=6, collate_fn=custom_collate_fn, pin_memory=True)
    cams = list(next(iter(ds.nusc_infos.values()))[0]["cams"].keys()); ci = cams.index("CAM_FRONT"); log("cams", cams, "front idx", ci)
    model = build_model(cfg.model); sd = torch.load(ckpt, map_location="cpu"); sd = sd.get("state_dict", sd)
    sd = {k.replace("module.", "", 1): v for k, v in sd.items()}; r_ = model.load_state_dict(sd, strict=False); log("load missing", len(r_.missing_keys), "unexpected", len(r_.unexpected_keys), r_.missing_keys[:5]); model = model.cuda().eval()
    sem = geo = None; n = 0; t0 = time.time()
    with torch.no_grad():
        for imgs, metas, label in vl:
            imgs, label = imgs.cuda(), label.cuda()
            for i in range(imgs.shape[1]):
                mt = metas[0][i]
                m = front_lib.frustum_mask(np.array(mt[0]['lidar2img'][0])[ci], mt[0]['img_aug_matrix'][0, ci], tuple(imgs.shape[-2:]))
                out = model(imgs=imgs[:, i], metas=mt, label=label[:, i:i+1], history_anchor=None)
                pr = out["ce_input"].argmax(1).long(); lb = out["ce_label"].long(); mm = torch.as_tensor(m).cuda().flatten()
                pr, lb = pr.flatten(1)[:, mm].cpu(), lb.flatten(1)[:, mm].cpu()
                if sem is None: sem = IOUEvalBatch(18, bs=pr.shape[0], ignore=[0]); geo = IOUEvalBatch(2, bs=pr.shape[0], ignore=[])
                sem.addBatch(pr, lb); geo.addBatch(((pr > 0) & (pr < 17)).long(), ((lb > 0) & (lb < 17)).long()); n += 1
    s_ = sem.getIoU(); g_ = geo.getIoU()
    res = dict(tag="ref_6cam_r101_front_frustum", scenes=a.eval_scenes, frames=n, mIoU=[float(x) for x in s_[:, 1:17].mean(-1)], IoU=[float(x) for x in g_[:, 1]],
               per_class_last=[float(x) for x in s_[-1, 1:17]], seconds=time.time() - t0, note="released ckpt_base.pth, official single-frame eval, 6 cams in, voxels outside CAM_FRONT frustum not scored")
    log("EVAL", json.dumps(res)); json.dump(res, open(a.work + "/ref20.json", "w"), indent=1); sys.exit(0)

# ---------------- front model, stage A (single frame) ----------------
if a.cache:
    log("cache", front_lib.install_cache(a.cache, a.scale)["n"], "images, scale", a.scale)
    assert cfg.train_wrapper_config.resize_lim == [1.0, 1.0] or list(cfg.train_wrapper_config.resize_lim) == [1.0, 1.0], "cached images are pre-resized: use resize_lim=[1,1]"
if IS0: subset_pkl(cfg.val_dataset_config.imageset, a.eval_scenes, a.work + "/val_sub.pkl")
if DDP_ON: dist.barrier()
sub = a.work + "/val_sub.pkl"
if os.environ.get("FRONT_BACKBONE_INIT"): cfg.model.backbone.init_cfg = None   # backbone comes from FRONT_BACKBONE_INIT below: skip the ImageNet download
model = build_model(cfg.model)
sd = torch.load(a.warm, map_location="cpu"); sd = sd.get("state_dict", sd); sd = {k.replace("module.", "", 1): v for k, v in sd.items()}
msd = model.state_dict(); ok, skipped = {}, {}
for k, v in sd.items():
    if k.startswith('backbone.'): skipped[k] = 'backbone_not_warmstarted'
    elif k in msd and msd[k].shape == v.shape: ok[k] = v
    else: skipped[k] = "missing_in_model" if k not in msd else f"shape {tuple(v.shape)} vs {tuple(msd[k].shape)}"
log("WARMSTART loaded", len(ok), "skipped", len(skipped), "model keys not in ckpt (non-backbone):", len([k for k in msd if k not in ok and not k.startswith("backbone.")]))
model.load_state_dict(ok, strict=False)
if os.environ.get("FRONT_BACKBONE_INIT"):   # A/B backbone start (e.g. FlashOcc R50): plain mmdet ResNet-50 keys, strict
    bsd = torch.load(os.environ["FRONT_BACKBONE_INIT"], map_location="cpu"); bsd = bsd.get("state_dict", bsd)
    log("BACKBONE_INIT", os.environ["FRONT_BACKBONE_INIT"], model.backbone.load_state_dict(bsd, strict=True))
if a.init_from:   # model weights only, strict where shapes match; fresh optimizer + schedule
    ic = torch.load(a.init_from, map_location="cpu"); isd = ic.get("model", ic.get("state_dict", ic)); isd = {k.replace("module.", "", 1): v for k, v in isd.items()}
    msd = model.state_dict(); ok2 = {k: v for k, v in isd.items() if k in msd and msd[k].shape == v.shape}
    bad_shape = [k for k, v in isd.items() if k in msd and msd[k].shape != v.shape]
    r2 = model.load_state_dict(ok2, strict=False)
    log("INIT_FROM", a.init_from, "ckpt step", ic.get("step"), "loaded", len(ok2), "of", len(isd), "shape-mismatch", len(bad_shape), "unexpected(not in model)", len([k for k in isd if k not in msd]), "missing(model keys not in ckpt)", len(r2.missing_keys), r2.missing_keys[:5])
model = model.cuda()
USE_SCALER = os.environ.get("FRONT_AMP", "bf16") == "fp16"; scaler = torch.cuda.amp.GradScaler(enabled=USE_SCALER); log("AMP", os.environ.get("FRONT_AMP", "bf16"), "scaler", USE_SCALER)
cfg.val_dataset_config.imageset = sub
tl, vl = make_loaders(cfg)
# info-only side-camera eval (rank 0): same val scenes subset logic, own camera wedge
vl_side = None
if IS0 and a.side_scenes > 0:
    from dataset import OPENOCC_DATASET, OPENOCC_DATAWRAPPER, custom_collate_fn
    from torch.utils.data import DataLoader
    import copy
    sdc = copy.deepcopy(cfg.val_dataset_config); sdc['imageset'] = subset_pkl(cfg.val_dataset_config.imageset, a.side_scenes, a.work + "/val_side.pkl"); sdc['cams'] = [a.side_cam]
    sw = OPENOCC_DATAWRAPPER.build(cfg.val_wrapper_config, default_args={'in_dataset': OPENOCC_DATASET.build(sdc)})
    vl_side = DataLoader(sw, batch_size=1, shuffle=False, num_workers=2, collate_fn=custom_collate_fn, pin_memory=True)
    log("side eval:", sixcam_lib.CAMS[a.side_cam], len(sw), "frames")
n_per_epoch = len(tl) * W   # global images per epoch
total = a.max_steps if a.max_steps else n_per_epoch * a.epochs
ACC = ACC_G; total_upd = -(-total // ACC)   # optimizer updates; cosine + warmup are in updates
bb = [q for n, q in model.named_parameters() if q.requires_grad and n.startswith("backbone")]; rest = [q for n, q in model.named_parameters() if q.requires_grad and not n.startswith("backbone")]
FUSED = os.environ.get("FRONT_FUSED_ADAMW") == "1"
opt = torch.optim.AdamW([dict(params=rest, lr=a.lr), dict(params=bb, lr=a.lr * 0.1)], weight_decay=0.01, **(dict(fused=True) if FUSED else {}))
# 4 EMA of the weights (FRONT_EMA=<decay per optimizer update>, default OFF)
EMA_D = float(os.environ.get("FRONT_EMA", "0") or 0); ema = None; ema_n = 0; _msd = None; _ef = _mf = None
def ema_setup(src=None):
    global ema, _msd, _ef, _mf, ema_n
    _msd = model.state_dict()      # tensors share storage with the live params/buffers
    ema = {k: (src[k] if src is not None and k in src else v).detach().clone().to(v.device) for k, v in _msd.items()}; ema_n = 0
    fk = [k for k, v in _msd.items() if v.is_floating_point()]; _ef = [ema[k] for k in fk]; _mf = [_msd[k] for k in fk]; _ok = [k for k in _msd if k not in set(fk)]
    globals()["_ok"] = _ok
@torch.no_grad()
def ema_update():
    global ema_n
    ema_n += 1; d = min(EMA_D, (1 + ema_n) / (10 + ema_n))     # warm-up so the first updates are a plain running average
    torch._foreach_mul_(_ef, d); torch._foreach_add_(_ef, _mf, alpha=1 - d)
    for k in _ok: ema[k].copy_(_msd[k])
@torch.no_grad()
def swap_in(sd):
    """load sd (name->tensor) into the live model, return a backup of the live weights"""
    bk = {k: v.clone() for k, v in _msd.items()}
    for k, v in _msd.items(): v.copy_(sd[k])
    return bk
sched = CosineLRScheduler(opt, t_initial=total_upd, lr_min=a.lr * 0.1, warmup_t=a.warmup, warmup_lr_init=1e-6, t_in_epochs=False)
step = 0; best = -1.0; bad = 0; hist = []
DR = a.drive; ck = a.work + "/latest.pth"
if DR: os.makedirs(DR, exist_ok=True)
if a.resume:
    for cand in ([DR + "/latest.pth"] if DR else []) + [ck]:
        if os.path.exists(cand):
            c = torch.load(cand, map_location="cpu"); model.load_state_dict(c["model"]); opt.load_state_dict(c["opt"]); step = c["step"]
            if FUSED:   # torch 2.0 fused AdamW wants the per-param 'step' as a float tensor on the param's device; a state loaded from an unfused run has it on CPU
                for q_, st_ in opt.state.items():
                    if "step" in st_: st_["step"] = torch.as_tensor(st_["step"], dtype=torch.float32, device=q_.device)
            assert step % ACC == 0 or step >= total, "checkpoint not on an accumulation boundary"
            best, bad, hist = c.get("best", -1.0), c.get("bad", 0), c.get("hist", [])
            if os.environ.get("FRONT_RESET_BEST") == "1": best, bad, hist = -1.0, 0, []    # branch runs: best.pth/evals judge the branch only
            sched.step_update(step // ACC); log("RESUMED", cand, "step", step, "best", best, "bad", bad)
            if EMA_D > 0:
                ema_setup(c.get("ema")); ema_n = c.get("ema_n", 0) if c.get("ema") is not None else 0
                log("EMA", EMA_D, "restored from checkpoint" if c.get("ema") is not None else "initialised from current weights (checkpoint had none)", "ema_n", ema_n)
            del c; break
if EMA_D > 0 and ema is None: ema_setup(); log("EMA", EMA_D, "initialised from current weights")
if FUSED: log("FUSED_ADAMW on")
log(f"params trainable {sum(q.numel() for q in model.parameters() if q.requires_grad)/1e6:.1f}M, anchors {cfg.model.lifter.num_anchor}, steps/epoch {n_per_epoch}, total steps(images) {total}, accum {ACC}, total updates {total_upd}, warmup updates {a.warmup}")

def snap(extra_raw=False):
    """model-only snapshot read by demo/eval scripts under key 'model': the EMA weights when EMA is on (raw weights then under 'model_raw' only if extra_raw, to halve the Drive footprint)."""
    d = dict(model=(ema if ema is not None else model.state_dict()), step=step)
    if ema is not None and extra_raw: d["model_raw"] = model.state_dict()
    return d
def save(tag):
    d = dict(model=model.state_dict(), opt=opt.state_dict(), step=step, best=best, bad=bad, hist=hist)
    if ema is not None: d["ema"] = ema; d["ema_n"] = ema_n
    torch.save(d, ck + ".tmp"); os.replace(ck + ".tmp", ck)
    if DR:
        shutil.copy(ck, DR + "/latest.pth.tmp"); os.replace(DR + "/latest.pth.tmp", DR + "/latest.pth")
        torch.save(snap(), f"{DR}/step_{step}.pth")
        old = sorted(glob.glob(DR + "/step_*.pth"), key=lambda f: int(f.split("_")[-1][:-4]))
        for f in old[:-a.keep]: os.remove(f)
def do_eval():
    global best, bad
    r = evaluate(model, vl, f"step{step}"); m = r["mIoU"][-1]; pts = 100 * m if m <= 1.5 else m; raw_pts = pts
    if ema is not None:      # also score the EMA weights; model selection / best.pth / snapshots use the EMA
        bk = swap_in(ema)
        try: r = evaluate(model, vl, f"step{step}_ema")
        finally: swap_in(bk)
        m = r["mIoU"][-1]; pts = 100 * m if m <= 1.5 else m
    if vl_side is not None:      # info only (EMA weights if EMA is on): never used for model selection
        try:
            bk2 = swap_in(ema) if ema is not None else None
            try: rs = evaluate(model, vl_side, f"step{step}_{'ema_' if ema is not None else ''}side{a.side_cam}")
            finally:
                if bk2 is not None: swap_in(bk2)
            if DR: open(DR + "/side_evals.jsonl", "a").write(json.dumps(dict(step=step, cam=sixcam_lib.CAMS[a.side_cam], mIoU=rs["mIoU"], IoU=rs["IoU"], frames=rs["frames"])) + "\n")
            log(f"SIDEEVAL step {step} {sixcam_lib.CAMS[a.side_cam]} mIoU(last layer) {rs['mIoU'][-1]:.4f} IoU {rs['IoU'][-1]:.4f}")
        except Exception as e: log("SIDEEVAL failed", repr(e))
    if DR: open(DR + "/evals.jsonl", "a").write(json.dumps(dict(step=step, mIoU_pts=pts, mIoU=r["mIoU"], IoU=r["IoU"], per_class_last=r["per_class_last"], time=time.time(), **(dict(mIoU_pts_raw=raw_pts, ema=EMA_D) if ema is not None else {}))) + "\n")
    if pts > best + a.min_gain: bad = 0
    else: bad += 1
    if pts > best:
        best = pts
        if DR: shutil.copy(f"{a.work}/latest.pth", DR + "/best.pth.tmp") if False else torch.save(dict(snap(True), mIoU_pts=pts), DR + "/best.pth")
    hist.append(pts); log(f"EVALSUM step {step} mIoU_pts {pts:.2f}" + (f" (raw {raw_pts:.2f}, ema {EMA_D})" if ema is not None else "") + f" best {best:.2f} bad {bad}/{a.patience}")
    if os.environ.get("FRONT_TRAIN_AFTER_EVAL") == "1": model.train(); model.backbone.train()    # evaluate() leaves the net in eval mode: restore training mode (dropout) for the following steps
    save("eval"); return a.patience > 0 and bad >= a.patience

if a.profile:   # time data / forward / backward separately
    model.train(); model.backbone.train(); it = iter(tl); td = tf = tb = 0.0; n = 0
    for i in range(a.profile + 5):
        torch.cuda.synchronize(); t0 = time.time(); imgs, metas, label = next(it); t1 = time.time()
        imgs, label = imgs.cuda(non_blocking=True), label.cuda(non_blocking=True)
        out = model(imgs=imgs, metas=metas, label=label); loss, ld = loss_func(out); torch.cuda.synchronize(); t2 = time.time()
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 35); opt.step(); torch.cuda.synchronize(); t3 = time.time()
        if i >= 5: td += t1 - t0; tf += t2 - t1; tb += t3 - t2; n += 1
    log(f"PROFILE n={n} data_wait {td/n:.3f}s fwd+loss {tf/n:.3f}s bwd+opt {tb/n:.3f}s total {(td+tf+tb)/n:.3f}s/sample mem {torch.cuda.max_memory_allocated()/1e9:.1f}GB workers {a.workers}")
    sys.exit(0)

dmodel = model
if DDP_ON:
    from torch.nn.parallel import DistributedDataParallel as DDP
    dmodel = DDP(model, device_ids=[torch.cuda.current_device()], broadcast_buffers=False, find_unused_parameters=os.environ.get("FRONT_DDP_FUP", "1") == "1")   # also syncs rank-0 params at construction
    log(f"DDP world {W} backend {dist.get_backend()} per-rank accum {ACC_R} (global {ACC_G} images/update), gpus visible {torch.cuda.device_count()}")
def wsum():   # cheap cross-rank sync check: sum of all params in fp64
    return float(sum(p.detach().double().sum() for p in model.parameters()))
def fwd_bwd(imgs, metas, label):
    out = dmodel(imgs=imgs, metas=metas, label=label); loss, ld = loss_func(out); return loss, ld

torch.cuda.reset_peak_memory_stats(); losses = []; camloss = {}; t0 = time.time(); nonfinite = 0; stop = False; gn = torch.tensor(0.0); pending = 0; bad_micro = False; last_log = step; epoch = step // max(1, n_per_epoch)
opt.zero_grad(set_to_none=True)
LOGT = os.environ.get("FRONT_LOG_TERMS", os.environ.get("FRONT_LOSS_V2", "0")) == "1"; lds = []
while step < total and not stop:
    model.train(); model.backbone.train()
    tl.sampler.set_epoch(epoch, step)
    epoch += 1
    for imgs, metas, label in tl:
        imgs, label = imgs.cuda(non_blocking=True), label.cuda(non_blocking=True)
        nxt = step + W; last_micro = nxt % ACC_G == 0 or nxt >= total       # this micro-step completes an update -> allreduce only now
        with (dmodel.no_sync() if DDP_ON and not last_micro else contextlib.nullcontext()):
            loss, ld = fwd_bwd(imgs, metas, label)
            if LOGT: lds.append(ld)
            if not torch.isfinite(loss) and not DDP_ON:
                nonfinite += 1; log("NONFINITE loss at", step); bad_micro = True
                if nonfinite > 20: raise SystemExit("too many NaN")
            else:   # DDP: every rank must run backward (collective); a non-finite loss gives non-finite grads -> the (allreduced) grad-norm check below skips the update on all ranks
                if not torch.isfinite(loss): nonfinite += 1; log("NONFINITE loss at", step, "(rank-local; update will be skipped)")
                scaler.scale(loss / ACC_R).backward(); losses.append(float(loss)); camloss.setdefault(metas[0]['cam_id'], []).append(float(loss))
        step += W; pending += 1
        if step % ACC == 0 or step >= total:     # update boundary (also flushes the final partial group)
            if pending and not (bad_micro and pending == 1):
                scaler.unscale_(opt); gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 35)
                if not torch.isfinite(gn) and not USE_SCALER:
                    nonfinite += 1; log("NONFINITE grad at", step); opt.zero_grad(set_to_none=True)
                else:
                    scaler.step(opt)
                    if ema is not None: ema_update()
                scaler.update()
            opt.zero_grad(set_to_none=True); pending = 0; bad_micro = False
            sched.step_update(-(-step // ACC))
            boundary = True
        else: boundary = False
        if step // 50 != (step - W) // 50 or step == W:
            torch.cuda.synchronize(); dt = (time.time() - t0) / max(1, step - last_log); t0 = time.time(); last_log = step    # seconds per GLOBAL image
            ddp_s = f" img/s total {1/dt:.2f} per-rank {1/(dt*W):.2f}" + (f" wsum {wsum():.6f}" if os.environ.get("FRONT_DDP_CHECK") == "1" else "")
            log("camloss(rank0,last50) " + " ".join(f"{sixcam_lib.CAMS[k][4:]}:{np.mean(v[-50:]):.3f}({len(v)})" for k, v in sorted(camloss.items())) + f" | step {step}") if step % 1000 < W else None
            log(f"step {step}/{total} loss {np.mean(losses[-50:]) if losses else float('nan'):.4f} gn {float(gn):.2f} lr {opt.param_groups[0]['lr']:.2e} s/step {dt:.3f} upd {step // ACC}/{total_upd} mem_max {torch.cuda.max_memory_allocated()/1e9:.1f}GB" + (ddp_s if DDP_ON else "") + (" terms " + " ".join(f"{k}={np.mean([d[k] for d in lds[-50:]]):.4f}" for k in lds[-1]) if LOGT and lds else ""))
            if DDP_ON and os.environ.get("FRONT_DDP_CHECK") == "1":   # verification: weights identical across ranks
                ws = torch.tensor([wsum()], dtype=torch.float64, device="cuda"); g = [torch.zeros_like(ws) for _ in range(W)]; dist.all_gather(g, ws)
                print(f"[rank {RANK}] step {step} wsum {float(ws):.9f} all-ranks-equal {all(float(x) == float(g[0]) for x in g)}", flush=True)
        if boundary and a.ckpt_every and step % a.ckpt_every == 0 and DR and IS0:
            os.makedirs(DR + "/ckpts", exist_ok=True); torch.save(snap(), DR + f"/ckpts/step_{step}.pth.tmp"); os.replace(DR + f"/ckpts/step_{step}.pth.tmp", DR + f"/ckpts/step_{step}.pth"); save("ckpt"); log("CKPT", step)
            if a.ckpt_keep_every:
                for f in glob.glob(DR + "/ckpts/step_*.pth"):
                    n_ = int(f.split("_")[-1][:-4])
                    if n_ % a.ckpt_keep_every and n_ != step: os.remove(f)
        if boundary and (step % a.eval_every == 0 or step >= total or (a.stop_at and step >= a.stop_at)):
            flag = [False]
            if IS0: flag[0] = bool(do_eval())          # rank 0 evaluates (un-wrapped model, no collectives); the others wait here (timeout 120 min)
            if DDP_ON: dist.broadcast_object_list(flag, src=0)
            if flag[0]: log("EARLY STOP: %d evals without >%.1f pts gain" % (a.patience, a.min_gain)); stop = True
            if a.stop_at and step >= a.stop_at: stop = True
            t0 = time.time(); last_log = step
        if step >= total or stop: break
log("CAMLOSS_SUMMARY(rank0, whole run)", json.dumps({sixcam_lib.CAMS[k]: dict(n=len(v), mean=round(float(np.mean(v)), 4), finite=bool(np.isfinite(v).all())) for k, v in sorted(camloss.items())}))
if IS0: open(a.work + "/STAGE_DONE", "w").write(json.dumps(dict(step=step, best=best, early_stop=stop)))
if DR and IS0: open(DR + "/STAGE_DONE", "w").write(json.dumps(dict(step=step, best=best, early_stop=stop)))
if DDP_ON: dist.barrier(); dist.destroy_process_group()
