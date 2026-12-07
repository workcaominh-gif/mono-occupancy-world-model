"""Stage B evaluation suite (tests T1-T6 of docs/stageB_eval_answers_2026-11-27.md section C). NO blackout.
Standalone, cwd = GaussianWorld repo, same env as run_stream (venv python, env.sh, FRONT_LEN_CURRICULUM=0 FRONT_RESEED_FRAC=0 FRONT_HIST_GATE=0):
  python stageB_eval.py CONFIG CKPT --scenes 20 --out out.json [--tests t1,t2,t3,t4,t5,t6,recon] [--official N] [--gpu-frac 0.15]
Conventions: same frames, same front-wedge mask (labels 0 outside = ignored), classes 1..16 for mIoU (+ geometric IoU), history reset at scene start,
confusion counts pooled before IoU, scene-level paired bootstrap 95% CI for the headline deltas.
Variants (all scored on the identical frame list of the first --scenes val scenes, every frame once):
  stream = whole-scene streaming; single = history reset every frame (K=1); k2,k4,k8 = reset every K frames; nowarp = streaming with identity pose
  (both poses of every frame set to the current one -> the ego warp is a no-op); ema{a} = ego-warped EMA of the single-frame class probabilities (T4).
Warp convention: labels/predictions are in the LiDAR frame of their own frame; t-1 is PULLED into t: source voxel = inv(l2g_{t-1}) @ l2g_t @ centre_t
(= the push T = inv(l2g_t) @ l2g_{t-1} applied backwards, nearest neighbour, no holes). Valid region R_t = wedge_t AND warped wedge_{t-1} AND in range."""
import os, sys, json, time, math, pickle, argparse, numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__))
for p_ in (os.getcwd(), HERE, os.path.dirname(HERE)):
    if p_ not in sys.path: sys.path.insert(0, p_)
import stream_eval_lib as L
from stream_eval_lib import EMPTY, GRID, VOX, PC_MIN, BINS, BIN_NAMES, cmat, stats, _pred, _centres

MOV = list(range(1, 11))               # barrier bicycle bus car constr. motorcycle pedestrian cone trailer truck
STATIC = list(range(11, 17))           # driveable other-flat sidewalk terrain manmade vegetation
KS = (2, 4, 8); ALPHAS = (0.25, 0.5, 0.75); HS = (0, 1, 2, 4, 8, 16, 20); TGT = 25
_ST = {}

def tabs(dev):
    if dev not in _ST:
        st = torch.zeros(18, dtype=torch.bool, device=dev); st[STATIC] = True; mv = torch.zeros(18, dtype=torch.bool, device=dev); mv[MOV] = True; _ST[dev] = (st, mv)
    return _ST[dev]

def pull_idx(l2g_prev, l2g_cur, dev):
    """flat index into the t-1 grid for every voxel of the t grid + in-range flag"""
    T = np.linalg.inv(np.asarray(l2g_prev, np.float64)) @ np.asarray(l2g_cur, np.float64)
    c = _centres(dev); R = torch.as_tensor(T[:3, :3], dtype=torch.float32, device=dev); t = torch.as_tensor(T[:3, 3], dtype=torch.float32, device=dev)
    ix = torch.floor((c @ R.T + t - torch.as_tensor(PC_MIN, device=dev)) / VOX).long(); g = torch.as_tensor(GRID, device=dev)
    ok = ((ix >= 0) & (ix < g)).all(1); flat = (ix[:, 0] * GRID[1] + ix[:, 1]) * GRID[2] + ix[:, 2]
    return flat.clamp(0, int(np.prod(GRID)) - 1), ok

def warp(x, fi, fill):
    flat, ok = fi
    return torch.where(ok, x.reshape(-1)[flat], torch.full_like(x.reshape(-1), fill)).reshape(x.shape)

def pair_counts(Pt, Pw, Lt, Lw, R, with_ghost=True):
    """counts for one consecutive pair: [flick_n, flick_d, stcv_n, stcv_d, st_inter, st_union, ghost_n, ghost_d]"""
    st, mv = tabs(Pt.device); occ = lambda x: (x > 0) & (x < 17)
    Lt_, Lw_, Pt_, Pw_ = Lt.long(), Lw.long(), Pt.long(), Pw.long()
    static = R & (Lt_ == Lw_) & st[Lt_]
    den = static & (occ(Lt_) | occ(Pt_) | occ(Pw_))
    both = R & occ(Pt_) & occ(Pw_)
    A = R & st[Pt_]; B = R & st[Pw_]
    ghost = R & mv[Lw_] & (Lt_ == EMPTY)
    v = [(den & (Pt_ != Pw_)).sum(), den.sum(), (both & (Pt_ != Pw_)).sum(), both.sum(), (A & B).sum(), (A | B).sum(), (ghost & occ(Pt_)).sum() if with_ghost else 0, ghost.sum() if with_ghost else 0]
    return torch.stack([torch.as_tensor(x, device=Pt.device, dtype=torch.float64) for x in v])

def cm_stats(cm):
    s = stats(cm); pc = s["per_class"]; mv = [x for x in pc[:10] if x is not None]; s["miou_mov"] = float(np.mean(mv)) if mv else None; return s

def flick_summary(c):
    c = c.cpu().numpy(); d = lambda a, b: float(a / b) if b > 0 else None
    return dict(flicker=d(c[0], c[1]), mSTCV=d(c[2], c[3]), static_tIoU=d(c[4], c[5]), ghost_rate=d(c[6], c[7]), n=[float(x) for x in c])

def boot_delta(cmA, cmB, B=2000, seed=0):
    """scene-level paired bootstrap of metric(A)-metric(B); cmA/cmB: (S,18,18) numpy per-scene confusion"""
    rng = np.random.RandomState(seed); S = len(cmA); out = {"miou": [], "miou_mov": [], "iou_geo": []}
    for _ in range(B):
        ix = rng.randint(0, S, S); a = cm_stats(cmA[ix].sum(0)); b = cm_stats(cmB[ix].sum(0))
        for k in out: out[k].append(100 * (a[k] - b[k]))
    pt = {k: 100 * (cm_stats(cmA.sum(0))[k] - cm_stats(cmB.sum(0))[k]) for k in out}
    return {k: dict(delta=pt[k], lo=float(np.percentile(v, 2.5)), hi=float(np.percentile(v, 97.5))) for k, v in out.items()}

class Acc:
    """per-variant accumulators: pooled cm by frame-index bin, per-scene cm, pair counts"""
    def __init__(s, dev):
        z = lambda: torch.zeros(18, 18, dtype=torch.long, device=dev)
        s.bins = [z() for _ in BINS]; s.scene = []; s.pair = torch.zeros(8, dtype=torch.float64, device=dev); s.cur = z()
    def add(s, pr, lb, i):
        c = cmat(pr, lb); s.bins[[b for b, (lo, hi) in enumerate(BINS) if lo <= i < hi][0]] += c; s.cur += c
    def end_scene(s):
        s.scene.append(s.cur.cpu().numpy()); s.cur = torch.zeros_like(s.cur)
    def total(s): return sum(s.bins)

def load_model(config, ckpt, workers_cfg=None):
    from mmengine import Config
    from model import build_model
    cfg = Config.fromfile(config); model = build_model(cfg.model); c = torch.load(ckpt, map_location="cpu"); sd = c.get("model", c.get("state_dict", c)); sd = {k.replace("module.", "", 1): v for k, v in sd.items()}
    msd = model.state_dict(); r = model.load_state_dict({k: v for k, v in sd.items() if k in msd and msd[k].shape == v.shape}, strict=False)
    info = dict(step=c.get("step"), missing=[k for k in r.missing_keys][:8], n_missing=len(r.missing_keys), unexpected=len(r.unexpected_keys), shape_skipped=len([k for k in sd if k in msd and msd[k].shape != sd[k].shape]))
    return cfg, model.cuda().eval(), info

def make_loader(cfg, nscenes, work, workers):
    from dataset import OPENOCC_DATASET, OPENOCC_DATAWRAPPER, custom_collate_fn
    from torch.utils.data import DataLoader
    d = pickle.load(open(cfg.val_dataset_config.imageset, "rb")); d["infos"] = {k: d["infos"][k] for k in sorted(d["infos"])[:nscenes]}; os.makedirs(work, exist_ok=True)
    pickle.dump(d, open(work + "/val_sub.pkl", "wb")); vdc = dict(cfg.val_dataset_config); vdc["imageset"] = work + "/val_sub.pkl"
    w = OPENOCC_DATAWRAPPER.build(cfg.val_wrapper_config, default_args={'in_dataset': OPENOCC_DATASET.build(vdc)})
    return DataLoader(w, batch_size=1, shuffle=False, num_workers=workers, collate_fn=custom_collate_fn)

@torch.no_grad()
def run_recon(a, ckpt, nscenes, work):
    """Stage A checkpoint through its OWN single-frame path (FrontSegmentor, FrontWrapper, test_mode) on the same val scenes; pooled cm -> numbers."""
    import front_lib
    cfg, model, info = load_model(a.stagea_config, ckpt); front_lib.install_cache(a.cache, a.scale)
    vl = make_loader(cfg, nscenes, work + "/native", 2); dev = torch.device("cuda"); cm = torch.zeros(18, 18, dtype=torch.long, device=dev); n = 0
    for imgs, metas, label in vl:
        imgs, label = imgs.cuda(), label.cuda()
        out = model(imgs=imgs, metas=metas, label=label, test_mode=True)
        pr = out["ce_input"].argmax(1).long()[-1]; lb = out["ce_label"].long()[-1]
        mm = metas[0]["front_mask"]; mm = mm[out["front_box"]] if out.get("front_box") is not None else mm; m = torch.as_tensor(mm).cuda().flatten()
        cm += cmat(pr.flatten()[m], lb.flatten()[m]); n += 1
    s = cm_stats(cm); return dict(frames=n, miou=s["miou"], iou_geo=s["iou_geo"], miou_mov=s["miou_mov"], load=info, config=a.stagea_config)

@torch.no_grad()
def main():
    p = argparse.ArgumentParser(); p.add_argument("config"); p.add_argument("ckpt"); p.add_argument("--scenes", type=int, default=20); p.add_argument("--out", required=True)
    p.add_argument("--tests", default="t1,t2,t3,t5,t6"); p.add_argument("--official", type=int, default=0, help="N scenes for the official 30-frame-window protocol (0 = off; slow)")
    p.add_argument("--sweep-scenes", type=int, default=10); p.add_argument("--cache", default="/content/cache"); p.add_argument("--scale", type=float, default=0.5)
    p.add_argument("--work", default="/dev/shm/stageB_eval"); p.add_argument("--gpu-frac", type=float, default=0.15); p.add_argument("--workers", type=int, default=3)
    p.add_argument("--stagea-config", default="/content/wm0/front/config_front_cached.py"); p.add_argument("--boot", type=int, default=2000); p.add_argument("--native", action="store_true", help="checkpoint is a single-frame Stage A model: build it from --stagea-config (its own FrontSegmentor), run it per frame with no history; stream/reset/no-warp variants are identical by construction and skipped"); p.add_argument("--recon-scenes", type=int, default=0)
    a = p.parse_args(); tests = set(a.tests.split(","))
    if a.gpu_frac: torch.cuda.set_per_process_memory_fraction(a.gpu_frac)
    torch.backends.cudnn.benchmark = False
    import front_lib
    t0 = time.time(); res = dict(config=a.config, ckpt=a.ckpt, scenes=a.scenes, tests=sorted(tests)); dev = torch.device("cuda")
    if "recon" in tests: res["recon_native_stageA"] = run_recon(a, a.ckpt, a.recon_scenes or a.scenes, a.work); print("recon", res["recon_native_stageA"], flush=True)
    names = (["single"] if a.native else ["stream", "single"] + (["k2", "k4", "k8", "nowarp"] if "t3" in tests else [])) + ([f"ema{x}" for x in ALPHAS] if "t4" in tests else [])
    if tests <= {"recon"}: json.dump(res, open(a.out, "w"), indent=1); return
    cfg, model, info = load_model(a.stagea_config if a.native else a.config, a.ckpt); res["load"] = info; print("load", info, flush=True)
    if a.native:
        from mmengine import Config; cfg = Config.fromfile(a.config)       # data (stream wrapper: poses, wedge masks, sequences) from the stream config; the model stays the native Stage A one
    front_lib.install_cache(a.cache, a.scale); vl = make_loader(cfg, a.scenes, a.work + "/stream", a.workers)
    acc = {n: Acc(dev) for n in names}; gt_pair = torch.zeros(8, dtype=torch.float64, device=dev); sweep = {H: torch.zeros(18, 18, dtype=torch.long, device=dev) for H in HS}; sweep_n = 0
    off = {"stream": torch.zeros(18, 18, dtype=torch.long, device=dev), "single": torch.zeros(18, 18, dtype=torch.long, device=dev)}; off_n = 0; nfr = 0; nsc = 0; lens = []
    for imgs, metas, label in vl:
        nsc += 1; imgs, label = imgs.cuda(), label.cuda(); n = imgs.shape[1]; lens.append(n)
        masks = [torch.as_tensor(metas[0][i][0]["front_mask"], device=dev) for i in range(n)]; l2g = [np.array(metas[0][i][0]["lidar2global"][1]) if "lidar2global" in metas[0][i][0] else None for i in range(n)]
        if n > 1 and l2g[0] is None: l2g[0] = np.array(metas[0][1][0]["lidar2global"][0])      # frame 0 carries no pose pair; frame 1's pair = [pose_0, pose_1]
        labs = [label[0, i].long() for i in range(n)]
        def fwd(i, h, nowarp=False):
            m = metas[0][i]
            if nowarp and i > 0:
                m = [dict(m[0])]; m[0]["lidar2global"] = [np.array(l2g[i]), np.array(l2g[i])]
            np.random.seed(1000 + i); torch.manual_seed(1000 + i)
            if a.native: return dict(model(imgs=imgs[:, i], metas=m, label=label[:, i:i + 1], test_mode=True), history_anchor=None)
            return model(imgs=imgs[:, i], metas=m, label=label[:, i:i + 1], history_anchor=h)
        preds = {}; Q = {x: None for x in ALPHAS}; Qprev_mask = None
        for nm in names:
            if nm.startswith("ema"): continue
            K = {"stream": 0, "single": 1, "k2": 2, "k4": 4, "k8": 8, "nowarp": 0}[nm]; h = None; pl = []
            for i in range(n):
                if K and i % K == 0: h = None
                out = fwd(i, h, nowarp=nm == "nowarp"); h = out["history_anchor"]; pr = _pred(out, masks[i]); pl.append(pr); acc[nm].add(pr, labs[i], i)
                if nm == "single" and "t4" in tests:   # ego-warped EMA of the single-frame class probabilities
                    P = torch.softmax(out["ce_input"][-1].float(), 0)
                    if out.get("front_box") is not None: pass       # (crop is off for the stage B configs; if on, _pred already uncropped the argmax only)
                    fi = pull_idx(l2g[i - 1], l2g[i], dev) if i > 0 else None
                    for al in ALPHAS:
                        if i == 0: Q[al] = P
                        else:
                            ok = (fi[1] & masks[i - 1].reshape(-1)[fi[0]]).reshape(GRID)       # source voxel exists and was inside the previous wedge
                            Wq = torch.stack([warp(Q[al][c], fi, 0.0) for c in range(18)])
                            Q[al] = torch.where(ok[None], al * P + (1 - al) * Wq, P)
                        e = f"ema{al}"; pe = torch.where(masks[i], Q[al].argmax(0), torch.full_like(labs[i], EMPTY)).to(torch.uint8); preds.setdefault(e, []).append(pe); acc[e].add(pe, labs[i], i)
            preds[nm] = pl
        nfr += n
        for nm in acc: acc[nm].end_scene()
        for i in range(1, n):          # T5 / T6 pair counts for every variant + GT reference
            fi = pull_idx(l2g[i - 1], l2g[i], dev); R = masks[i] & warp(masks[i - 1], fi, False) & fi[1].reshape(GRID); Lw = warp(labs[i - 1], fi, 0)
            gt_pair += pair_counts(labs[i], Lw, labs[i], Lw, R, with_ghost=False)
            for nm in preds: acc[nm].pair += pair_counts(preds[nm][i], warp(preds[nm][i - 1], fi, EMPTY), labs[i], Lw, R)
        if a.official and nsc <= a.official and "t1" in tests and not a.native:    # official protocol: all stride-1 30-frame windows, reset per window, every frame scored; single weighted by window multiplicity
            W_ = 30
            if n >= W_:
                mult = [min(i, n - W_) - max(0, i - W_ + 1) + 1 for i in range(n)]
                for j in range(n - W_ + 1):
                    h = None
                    for i in range(j, j + W_):
                        out = fwd(i, h); h = out["history_anchor"]; off["stream"] += cmat(_pred(out, masks[i]), labs[i])
                for i in range(n): off["single"] += mult[i] * cmat(preds["single"][i], labs[i])
                off_n += 1
        if "t2" in tests and nsc <= a.sweep_scenes and n > TGT and not a.native:       # fixed target frame, history length H
            for H in HS:
                h = None
                for i in range(TGT - H, TGT + 1):
                    out = fwd(i, h); h = out["history_anchor"]
                sweep[H] += cmat(_pred(out, masks[TGT]), labs[TGT])
            sweep_n += 1
        print(f"scene {nsc}/{a.scenes} frames {n} t={time.time() - t0:.0f}s", flush=True)
    R_ = dict(frames=nfr, scenes=nsc, scene_lengths=lens, seconds=time.time() - t0, variants={}, gt_reference=flick_summary(gt_pair))
    for nm in names:
        A_ = acc[nm]; R_["variants"][nm] = dict(all=cm_stats(A_.total()), bins={BIN_NAMES[b]: cm_stats(A_.bins[b]) for b in range(len(BINS))}, **flick_summary(A_.pair))
    sg = np.stack(acc["single"].scene); st = sg if a.native else np.stack(acc["stream"].scene)
    if a.native: R_["variants"]["stream"] = R_["variants"]["single"]; R_["note"] = "native single-frame Stage A: stream == single by construction"
    R_["boot_stream_minus_single"] = boot_delta(st, sg, a.boot)
    for nm in names:
        if nm not in ("stream", "single"): R_.setdefault("boot_vs_single", {})[nm] = boot_delta(np.stack(acc[nm].scene), sg, a.boot)
    if "nowarp" in acc: R_["boot_stream_minus_nowarp"] = boot_delta(st, np.stack(acc["nowarp"].scene), a.boot)
    if "ema0.5" in acc and not a.native: R_["boot_stream_minus_ema0.5"] = boot_delta(st, np.stack(acc["ema0.5"].scene), a.boot)
    if "t2" in tests and sweep_n: R_["history_sweep"] = dict(target=TGT, scenes=sweep_n, per_H={str(H): cm_stats(sweep[H]) for H in HS})
    if off_n: R_["official"] = dict(scenes=off_n, stream=cm_stats(off["stream"]), single_weighted=cm_stats(off["single"]))
    res["result"] = R_; json.dump(res, open(a.out, "w"), indent=1, default=float)
    s = R_["variants"]; print("DONE", {k: round(100 * v["all"]["miou"], 2) for k, v in s.items()}, f"{time.time() - t0:.0f}s", flush=True)

if __name__ == "__main__":
    main()
