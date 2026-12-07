"""Stage C on Stage B-fuse trainer (single GPU). cwd = GaussianWorld repo (venv python, env.sh).
  python run_stagec_fuse.py STREAM_CONFIG --stagea-ckpt A.pth --fuse-ckpt FUSE.pth --out WORK [--drive DIR] --steps N [--stop-at M] [--resume]
Frozen Stage A + frozen FuseNet give the causal fused-logit state F_t. Trainable: StageCFuse (action-conditioned 3D dynamics + path head + brake head).
One optimizer step = --accum keyframe positions; windows of --window keyframes, --pos-per-window positions per window (Stage A runs only up to the last picked t).
Loss = w_occ*mean_h(10*CE+Lovasz at +1/2/3 s) + w_path*L1(metres) + w_brake*BCE(pos_weight). --stop-at: save + exit (no STAGE_DONE) when step >= M (midpoint eval)."""
import os, sys, time, json, glob, shutil, random, math, argparse, numpy as np, torch, torch.nn.functional as Fn
sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
p = argparse.ArgumentParser(); p.add_argument("config"); p.add_argument("--stagea-ckpt", required=True); p.add_argument("--fuse-ckpt", required=True); p.add_argument("--out", required=True)
p.add_argument("--stagea-config", default="/content/wm0/front/config_front_cached.py"); p.add_argument("--drive", default=""); p.add_argument("--cache", default="/content/cache"); p.add_argument("--scale", type=float, default=0.5)
p.add_argument("--steps", type=int, default=6000); p.add_argument("--stop-at", type=int, default=0); p.add_argument("--lr", type=float, default=5e-4); p.add_argument("--warmup", type=int, default=100); p.add_argument("--accum", type=int, default=4)
p.add_argument("--ckpt-every", type=int, default=250); p.add_argument("--keep", type=int, default=3); p.add_argument("--workers", type=int, default=3)
p.add_argument("--window", type=int, default=14); p.add_argument("--pos-per-window", type=int, default=4)
p.add_argument("--w-occ", type=float, default=0.2); p.add_argument("--w-path", type=float, default=0.2); p.add_argument("--w-brake", type=float, default=0.5)
p.add_argument("--brake-label", default="onset", choices=["onset", "any", "strong", "decel"]); p.add_argument("--brake-pw", default="auto"); p.add_argument("--can-dir", default=None); p.add_argument("--brake-thr", type=float, default=1.5)
p.add_argument("--C", type=int, default=32); p.add_argument("--no-ckpt-act", action="store_true"); p.add_argument("--gpu-frac", type=float, default=0.0)
p.add_argument("--gate", action="store_true", help="C3: gated warp/copy forecast"); p.add_argument("--nv-w", type=float, default=2.0); p.add_argument("--w-geo", type=float, default=0.5)
p.add_argument("--resume", action="store_true"); p.add_argument("--max-minutes", type=float, default=0); p.add_argument("--seed", type=int, default=0); p.add_argument("--init-ckpt", default="", help="smoke only: nothing")
a = p.parse_args()
if a.gpu_frac: torch.cuda.set_per_process_memory_fraction(a.gpu_frac)
torch.backends.cudnn.benchmark = False; torch.manual_seed(a.seed + int(time.time()) % 1000); np.random.seed(a.seed + int(time.time()) % 1000); random.seed(a.seed + int(time.time()))
dev = torch.device("cuda"); os.makedirs(a.out, exist_ok=True)
def log(*s):
    m = " ".join(str(x) for x in s); print(m, flush=True); open(a.out + "/log.txt", "a").write(m + "\n")
import front_lib, fuse_lib as FL, stagec_lib as S, stagec_fuse_lib as CF
from mmengine import Config
log("ARGS", vars(a)); front_lib.install_cache(a.cache, a.scale); cfg = Config.fromfile(a.config)
stageA, fuse, info = CF.load_stack(cfg, a.stagea_ckpt, a.stagea_config, a.fuse_ckpt, dev); log("STATE", info); box = FL.get_box(); cls_w = torch.tensor(FL.CLS_W, device=dev)
BK = "brake_" + a.brake_label
if a.can_dir: os.environ["STAGEC_CAN_DIR"] = a.can_dir
assert S.can_dir_default(), "no CAN dir (--can-dir / STAGEC_CAN_DIR)"
if a.brake_pw == "auto":
    stf = a.out + "/label_stats_train.json"
    st = json.load(open(stf)) if os.path.exists(stf) else S.scene_stats(cfg.train_dataset_config.imageset)
    if not os.path.exists(stf): json.dump(st, open(stf, "w"), indent=1)
    r = st[BK]["rate"]; a.brake_pw = float(min(50.0, max(1.0, (1 - r) / max(r, 1e-6))))
    log(f"brake {BK}: train rate {r:.4f} over {st[BK]['n_valid']} valid positions; {st['n_no_can']}/{st['n_scenes']} scenes without CAN masked -> pos_weight {a.brake_pw:.2f}")
else: a.brake_pw = float(a.brake_pw)
sc = CF.StageCFuse(C=a.C, gate=a.gate).to(dev); log(f"StageCFuse trainable {CF.nparams(sc) / 1e6:.3f}M params")
opt = torch.optim.AdamW(sc.parameters(), lr=a.lr, weight_decay=0.01)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1.0, (i + 1) / max(1, a.warmup)) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1.0, i / max(1, a.steps))))))
step = 0; ck = a.out + "/latest.pth"
def save(path=None):
    d = dict(net=sc.state_dict(), opt=opt.state_dict(), step=step, C=a.C, gate=a.gate, fuse_ckpt=a.fuse_ckpt, stagea_ckpt=a.stagea_ckpt, args=vars(a)); tgt = path or ck
    torch.save(d, tgt + ".tmp"); os.replace(tgt + ".tmp", tgt)
    if a.drive and path is None: os.makedirs(a.drive, exist_ok=True); shutil.copy(ck, a.drive + "/latest.pth.tmp"); os.replace(a.drive + "/latest.pth.tmp", a.drive + "/latest.pth")
if a.resume:
    for cand in ([a.drive + "/latest.pth"] if a.drive else []) + [ck]:
        if os.path.exists(cand):
            c = torch.load(cand, map_location="cpu"); sc.load_state_dict(c["net"]); opt.load_state_dict(c["opt"]); step = c["step"]
            for _ in range(step): sched.step()
            log("RESUMED", cand, step); break
assert a.window >= S.WARM + S.NPLAN + 2, "window too short"
nwin = max(1, (a.steps - step) * a.accum // a.pos_per_window + 8); loader = CF.make_loader(cfg, True, a.window, nwin, a.workers)
run = dict(occ=[], p1=[], p2=[], p3=[], path=[], brake=[], brake_pos=[], tot=[], lA=[]); acc_n = 0; t0 = time.time(); tstart = time.time(); nonfinite = 0; src_seen = set(); done = False; stop = a.stop_at or a.steps
sc.train(); opt.zero_grad(set_to_none=True)
def position(i, Fb, masks, l2g, tg, label):
    global nonfinite
    j = tg["t"].index(i); Fm = CF.mask_state(Fb, masks[i][box]); ego = S.to_t(tg["ego"][j], dev); plan = S.to_t(tg["plan"][j], dev)
    fa = sc.forecast(Fm, CF.plan_poses_list(l2g, i), plan, ego, box, learned=True, ckpt=not a.no_ckpt_act, src_mask=masks[i][box], tgt_masks=[masks[i + k][box] for k in S.HK]); lo = []
    for h, k in enumerate(S.HK):
        idx = i + k; lab = torch.where(masks[idx][box], label[0, idx].long()[box], 0); lo.append(CF.occ_loss(fa[h], lab, cls_w, sc.nv[h], a.nv_w, a.w_geo) if a.gate else FL.fuse_loss(fa[h], lab, cls_w))
    occ = sum(lo) / len(lo); pp, bl = sc.decide(Fm, ego, box)
    lp = Fn.l1_loss(pp, S.to_t(tg["path"][j], dev)); yb = tg[BK][j]
    lb = Fn.binary_cross_entropy_with_logits(bl, torch.tensor([float(yb)], device=dev), pos_weight=torch.tensor(a.brake_pw, device=dev)) if yb >= 0 else bl.sum() * 0.0
    tot = a.w_occ * occ + a.w_path * lp + a.w_brake * lb
    if not torch.isfinite(tot): nonfinite += 1; log("NONFINITE t", i); return False
    (tot / a.accum).backward()
    for k_, v in (("occ", occ), ("p1", lo[0]), ("p2", lo[1]), ("p3", lo[2]), ("path", lp), ("tot", tot)): run[k_].append(float(v))
    if yb >= 0: run["brake"].append(float(lb)); run["brake_pos"].append(float(yb))
    return True
for imgs, metas, label in loader:
    if done: break
    imgs, label = imgs.to(dev, non_blocking=True), label.to(dev, non_blocking=True); n, masks, l2g, tg = CF.clip_inputs(metas, label, dev, a.brake_thr, a.can_dir); src_seen.add(tg["source"])
    if not tg["t"]: continue
    pick = set(random.sample(tg["t"], min(a.pos_per_window, len(tg["t"]))))
    for i, Fb in CF.run_states(stageA, fuse, imgs, metas, label, masks, l2g, max(pick), box, pick):
        acc_n += 1 if position(i, Fb, masks, l2g, tg, label) else 0
        if acc_n >= a.accum:
            gn = torch.nn.utils.clip_grad_norm_(sc.parameters(), 10.0)
            if torch.isfinite(gn): opt.step()
            opt.zero_grad(set_to_none=True); sched.step(); step += 1; acc_n = 0
            if step % 10 == 0 or step == 1:
                dt = (time.time() - t0) / (10 if step > 1 else 1); t0 = time.time(); m = {k_: float(np.mean(v[-40:])) for k_, v in run.items() if v}
                log(f"step {step}/{a.steps} loss {m['tot']:.4f} occ {m['occ']:.3f} (1s {m['p1']:.3f} 2s {m['p2']:.3f} 3s {m['p3']:.3f}) path_L1 {m['path']:.3f}m brake_bce {m.get('brake', float('nan')):.3f} (pos {m.get('brake_pos', float('nan')):.2f}, n {len(run['brake'])}) gn {float(gn):.2f} lr {opt.param_groups[0]['lr']:.2e} s/step {dt:.2f} mem {torch.cuda.max_memory_allocated() / 1e9:.1f}GB")
            if a.ckpt_every and step % a.ckpt_every == 0:
                os.makedirs(a.out + "/ckpts", exist_ok=True); save(a.out + f"/ckpts/step_{step}.pth"); save(); log("CKPT", step)
                for f in sorted(glob.glob(a.out + "/ckpts/step_*.pth"), key=lambda f: int(f.split("_")[-1][:-4]))[:-a.keep]: os.remove(f)
                if a.drive: os.makedirs(a.drive + "/ckpts", exist_ok=True); shutil.copy(a.out + f"/ckpts/step_{step}.pth", a.drive + f"/ckpts/step_{step}.pth")
            if step >= stop or (a.max_minutes and (time.time() - tstart) / 60 > a.max_minutes): done = True; break
save(); save(a.out + "/final.pth")
if a.drive: os.makedirs(a.drive, exist_ok=True); shutil.copy(a.out + "/final.pth", a.drive + "/final.pth")
if step >= a.steps:
    open(a.out + "/STAGE_DONE", "w").write(json.dumps(dict(step=step, speed_source=sorted(src_seen), nonfinite=nonfinite)))
    if a.drive: open(a.drive + "/STAGE_DONE", "w").write(json.dumps(dict(step=step)))
log("DONE", step, "speed source(s):", sorted(src_seen), "stopped early" if step < a.steps else "")
