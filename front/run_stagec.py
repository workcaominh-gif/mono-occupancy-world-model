"""Stage C trainer: action-conditioned forecast (1/2/3 s occupancy) + path head + brake head on top of the FROZEN Stage B streaming model.
cwd = GaussianWorld repo (venv python), like run_stream.py:
  python run_stagec.py [CONFIG] --init-from STAGE_B_CKPT --cache DIR --out OUTDIR [--drive DIR] --steps N --lr 2e-4 --ckpt-every 500
STAGE_B_CKPT = run_stream.py best.pth / final.pth / ckpts/step_N.pth. The whole Stage B network (backbone, neck, lifter, encoder, head) is frozen;
only the Stage C module (dynamics block, plan encoder, path head, brake head) is trained, from scratch (zero-init output = plain ego-warp).
One optimizer step = one (scene window, keyframe t) position, accumulated over --accum positions. Causality: see stagec_lib docstring (future
poses are only the forecast head's plan input; targets are future labels)."""
import sys, os, time, json, argparse, shutil, glob, random, math, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
HERE = os.path.dirname(os.path.abspath(__file__))
p = argparse.ArgumentParser()
p.add_argument("config", nargs="?", default=os.path.join(HERE, "config_front_r50_stream.py"))
p.add_argument("--init-from", required=True, help="Stage B checkpoint (frozen)"); p.add_argument("--out", required=True)
p.add_argument("--cache", required=True); p.add_argument("--scale", type=float, default=0.5); p.add_argument("--drive", default="")
p.add_argument("--steps", type=int, default=6000, help="optimizer steps (each = --accum keyframe positions)"); p.add_argument("--lr", type=float, default=2e-4)
p.add_argument("--warmup", type=int, default=200); p.add_argument("--accum", type=int, default=4)
p.add_argument("--ckpt-every", type=int, default=500); p.add_argument("--keep", type=int, default=3); p.add_argument("--workers", type=int, default=4)
p.add_argument("--window", type=int, default=20, help="frames per training window (needs >= WARM+7)"); p.add_argument("--pos-per-window", type=int, default=4, help="keyframes t trained per window")
p.add_argument("--w-occ", type=float, default=1.0); p.add_argument("--w-path", type=float, default=0.1); p.add_argument("--w-brake", type=float, default=0.5)
p.add_argument("--brake-thr", type=float, default=1.5, help="m/s^2 decel threshold of the OLD brake_decel label (kept for comparison)")
p.add_argument("--brake-label", default="onset", choices=["onset", "any", "strong", "decel"], help="which brake label the head learns: onset = pedal goes down within (t+0.5, t+2] s given it is up now (primary), any / strong = pedal pressed (>= thr / >= strong thr) in the window, decel = old speed-derived label")
p.add_argument("--brake-pw", default="auto", help="BCE pos_weight: a number, or 'auto' = (1-r)/r from the measured train positive rate r, clipped to [1, 50]")
p.add_argument("--can-dir", default=None, help="extracted nuScenes CAN bus expansion dir (scene-XXXX_vehicle_monitor.json ...); default STAGEC_CAN_DIR env or /content/work/stagec_brake/can/can_bus")
p.add_argument("--resume", action="store_true"); p.add_argument("--max-minutes", type=float, default=0, help="stop (and save) after this wall time, 0 = off")
a = p.parse_args()
torch.manual_seed(int(time.time()) % 100000); np.random.seed(int(time.time()) % 2**31); random.seed(int(time.time()))
torch.backends.cudnn.benchmark = True; torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
if os.environ.get("GPU_FRAC"): torch.cuda.set_per_process_memory_fraction(float(os.environ["GPU_FRAC"]))
os.makedirs(a.out, exist_ok=True)
def log(*s):
    m = " ".join(str(x) for x in s); print(m, flush=True); open(a.out + "/log.txt", "a").write(m + "\n")
import front_lib, stagec_lib as S
from mmengine import Config
from loss import GPD_LOSS
cfg = Config.fromfile(a.config); loss_func = GPD_LOSS.build(cfg.loss).cuda()
log("cache", front_lib.install_cache(a.cache, a.scale)["n"]); log("ARGS", vars(a))
model, b_step = S.load_stage_b(cfg, a.init_from); log("STAGE B", a.init_from, "step", b_step, "(frozen)")
anc_dim = model.future_decoder.anchor_prior.shape[-1]; feat_dim = model.future_decoder.instance_feature_prior.shape[-1]
sc = S.StageC(anc_dim=anc_dim, feat_dim=feat_dim).cuda()
BK = "brake_" + a.brake_label; assert a.can_dir is None or os.path.isdir(a.can_dir), a.can_dir
if a.can_dir: os.environ["STAGEC_CAN_DIR"] = a.can_dir
assert S.can_dir_default(), "no CAN bus dir found (pass --can-dir / set STAGEC_CAN_DIR)"
if a.brake_pw == "auto":
    stf = a.out + "/label_stats_train.json"
    if os.path.exists(stf): st = json.load(open(stf))
    else: st = S.scene_stats(cfg.train_dataset_config.imageset); json.dump(st, open(stf, "w"), indent=1)
    r = st[BK]["rate"]; a.brake_pw = float(min(50.0, max(1.0, (1 - r) / max(r, 1e-6))))
    log(f"brake label {BK}: train positive rate {r:.4f} over {st[BK]['n_valid']} valid positions; {st['n_no_can']} of {st['n_scenes']} scenes without CAN masked ({st['no_can_positions']} positions) -> pos_weight {a.brake_pw:.2f}")
else: a.brake_pw = float(a.brake_pw)
log(f"StageC params {sum(q.numel() for q in sc.parameters())/1e6:.2f}M anc_dim {anc_dim} feat_dim {feat_dim}")
opt = torch.optim.AdamW(sc.parameters(), lr=a.lr, weight_decay=0.01)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1.0, (i + 1) / max(1, a.warmup)) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, i / max(1, a.steps))))))
step = 0; ck = a.out + "/latest.pth"
def save(path=None):
    d = dict(stagec=sc.state_dict(), opt=opt.state_dict(), step=step, init_from=a.init_from, anc_dim=anc_dim, feat_dim=feat_dim, args=vars(a))
    torch.save(d, (path or ck) + ".tmp"); os.replace((path or ck) + ".tmp", path or ck)
    if a.drive and path is None: os.makedirs(a.drive, exist_ok=True); shutil.copy(ck, a.drive + "/latest.pth")
if a.resume and os.path.exists(ck):
    c = torch.load(ck, map_location="cpu"); sc.load_state_dict(c["stagec"]); opt.load_state_dict(c["opt"]); step = c["step"]
    for _ in range(step): sched.step()
    log("RESUMED", step)
assert a.window >= S.WARM + S.NPLAN + 2, "window too short"
nwin = max(1, (a.steps - step) * a.accum // a.pos_per_window + 8)
loader = S.make_loader(cfg, True, num_frames=a.window, nsamp=nwin, workers=a.workers)
dev = torch.device("cuda"); t0 = time.time(); tstart = time.time(); acc_n = 0; run = dict(occ=[], p1=[], p2=[], p3=[], path=[], brake=[], brake_pos=[], tot=[]); src_seen = set(); nonfinite = 0
sc.train(); opt.zero_grad(set_to_none=True)
def position(imgs, metas, label, l2g, tg, t, out):
    """loss for keyframe t. Plan (FUTURE poses) feeds ONLY the forecast; path/brake see state + past-only ego state."""
    global nonfinite
    j = tg["t"].index(t); anc, feat = S.state_of(out)
    ego = S.to_t(tg["ego"][j], dev); plan = S.to_t(tg["plan"][j], dev); steps = S.plan_steps(l2g, t, dev)
    fa = sc.forecast(anc, feat, plan, ego, steps); lo = []
    for h in range(len(S.HK)):
        idx = t + S.HK[h]; o = S.decode_future(model.head, fa[h], label[:, idx], metas[0][idx][0]["front_mask"])
        l, _ = loss_func(o); lo.append(l)
    occ = sum(lo) / len(lo)
    if os.environ.get("SC_DIAG"):
        with torch.no_grad():
            o0 = S.decode_future(model.head, anc.detach(), label[:, t], metas[0][t][0]["front_mask"]); l0, _ = loss_func(o0)
            lb_, _ = loss_func({k: v for k, v in out.items()}); log(f"DIAG stageB-own loss {float(lb_):.3f} ce_input {tuple(out['ce_input'].shape)} box {out.get('front_box') is not None} mine {tuple(o0['ce_input'].shape)}")
            log(f"DIAG t={t} nowcast_loss {float(l0):.3f} forecast_losses {[round(float(x),3) for x in lo]}")
    pp, bl = sc.decide(anc, feat, ego)
    lp = F.l1_loss(pp, S.to_t(tg["path"][j], dev)); yb = tg[BK][j]          # -1 = ignored (no CAN data / pedal already down / no sample): no brake loss, no gradient
    lb = F.binary_cross_entropy_with_logits(bl, torch.tensor([float(yb)], device=dev), pos_weight=torch.tensor(a.brake_pw, device=dev)) if yb >= 0 else bl.sum() * 0.0
    tot = a.w_occ * occ + a.w_path * lp + a.w_brake * lb
    if not torch.isfinite(tot): nonfinite += 1; log("NONFINITE t", t); return None
    (tot / a.accum).backward()
    for k, v in (("occ", occ), ("p1", lo[0]), ("p2", lo[1]), ("p3", lo[2]), ("path", lp), ("tot", tot)): run[k].append(float(v))
    if yb >= 0: run["brake"].append(float(lb)); run["brake_pos"].append(float(yb))
    return True
done = False
for imgs, metas, label in loader:
    if done: break
    imgs, label = imgs.cuda(non_blocking=True), label.cuda(non_blocking=True)
    l2g, tg = S.scene_targets_from_metas(metas[0], a.brake_thr, a.can_dir); src_seen.add(tg["source"])
    cand = tg["t"]
    if not cand: continue
    pick = set(random.sample(cand, min(a.pos_per_window, len(cand))))
    for i, out in S.stream_states(model, imgs, metas[0], label):                    # frozen Stage B, frames <= i only
        if i not in pick: continue
        ok = position(imgs, metas, label, l2g, tg, i, out); acc_n += 1 if ok else 0
        if acc_n >= a.accum:
            gn = torch.nn.utils.clip_grad_norm_(sc.parameters(), 10.0)
            if torch.isfinite(gn): opt.step()
            opt.zero_grad(set_to_none=True); sched.step(); step += 1; acc_n = 0
            if step % 20 == 0 or step == 1:
                dt = (time.time() - t0) / (20 if step > 1 else 1); t0 = time.time()
                m = {k: float(np.mean(v[-80:])) for k, v in run.items() if v}
                log(f"step {step}/{a.steps} loss {m['tot']:.4f} occ {m['occ']:.4f} (1s {m['p1']:.3f} 2s {m['p2']:.3f} 3s {m['p3']:.3f}) path_L1 {m['path']:.3f}m brake_bce {m.get('brake', float('nan')):.3f} (pos frac {m.get('brake_pos', float('nan')):.2f}, n {len(run['brake'])}) gn {float(gn):.2f} lr {opt.param_groups[0]['lr']:.2e} s/step {dt:.2f} mem {torch.cuda.max_memory_allocated()/1e9:.1f}GB speed_src {sorted(src_seen)}")
            if a.ckpt_every and step % a.ckpt_every == 0:
                os.makedirs(a.out + "/ckpts", exist_ok=True); save(a.out + f"/ckpts/step_{step}.pth"); save(); log("CKPT", step)
                for f in sorted(glob.glob(a.out + "/ckpts/step_*.pth"), key=lambda f: int(f.split("_")[-1][:-4]))[:-a.keep]: os.remove(f)
                if a.drive: os.makedirs(a.drive + "/ckpts", exist_ok=True); shutil.copy(a.out + f"/ckpts/step_{step}.pth", a.drive + f"/ckpts/step_{step}.pth")
            if step >= a.steps or (a.max_minutes and (time.time() - tstart) / 60 > a.max_minutes): done = True; break
save(); save(a.out + "/final.pth")
if a.drive: os.makedirs(a.drive, exist_ok=True); shutil.copy(a.out + "/final.pth", a.drive + "/final.pth")
open(a.out + "/STAGE_DONE", "w").write(json.dumps(dict(step=step, speed_source=sorted(src_seen), nonfinite=nonfinite)))
log("DONE", step, "speed source(s):", sorted(src_seen))
