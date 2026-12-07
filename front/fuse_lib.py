"""Stage B-fuse: a small LEARNED temporal fusion on top of a FROZEN single-frame Stage A (front camera).
 Stage A (FrontSegmentor, config_front_cached.py) runs under no_grad and gives the per-voxel class logits L_t (18 classes, 200x200x16).
 State S_{t-1} = the fused logits of the previous frame (front-box crop only). It is warped into frame t with
 T = inv(l2g_t) @ l2g_{t-1} (pull form: source = inv(l2g_{t-1}) @ l2g_t @ centre_t, nearest, exactly stageB_eval.pull_idx) and a validity mask V
 (source inside the box AND inside the previous wedge).
 FuseNet(L_t, W(S), V, ego motion, voxel coords) -> residual dL + gate g;   F_t = L_t + g * dL;   S_t = F_t.
 The last conv is zero-initialised => dL == 0 exactly => F_t == L_t bit-exact at init (= Stage A, 20.38 mIoU). Only FuseNet trains.
 Outside the crop box F_t = L_t (the wedge lies inside the box). Frame 0 / dropped history: F_t = L_t (net not run)."""
import os, sys, time, json, math, numpy as np, torch, torch.nn as nn, torch.nn.functional as Fn
from torch.utils.checkpoint import checkpoint
HERE = os.path.dirname(os.path.abspath(__file__))
for p_ in (os.getcwd(), HERE, os.path.dirname(HERE)):
    if p_ not in sys.path: sys.path.insert(0, p_)
import stream_eval_lib as SL
from stream_eval_lib import EMPTY, GRID, VOX, PC_MIN, BINS, BIN_NAMES, cmat, _centres
import stageB_eval as SB

NC = 18
CLS_W = [1.01552756, 1.06897009, 1.30013094, 1.07253735, 0.94637502, 1.10087012, 1.26960524, 1.06258364, 1.189019, 1.06217292, 1.00595144, 0.85706115,
         1.03923299, 0.90867526, 0.8936431, 0.85486129, 0.8527829, 0.5]      # CELoss cls_weight of the Stage A config (weight 10), + Lovasz (weight 1), label 0 ignored, label 17 (empty) not in Lovasz

# ------------------------------------------------------------------ net
class Block(nn.Module):
    def __init__(s, C, dil):
        super().__init__()
        s.n1 = nn.GroupNorm(8, C); s.c1 = nn.Conv3d(C, C, 3, padding=dil, dilation=dil); s.n2 = nn.GroupNorm(8, C); s.c2 = nn.Conv3d(C, C, 3, padding=1)
    def forward(s, x): return x + s.c2(Fn.silu(s.n2(s.c1(Fn.silu(s.n1(x))))))

class FuseNet(nn.Module):
    """inputs (all batch 1, box crop): L (1,18,X,Y,Z) logits, Sw (1,18,..) warped previous fused logits, V (1,1,..) validity, ego (1,2) = [distance/5 m, yaw rad*5], coords (1,3,..)
    -> fused logits (1,18,..). ~0.5M params for C=48, 4 blocks."""
    def __init__(s, C=48, dils=(1, 2, 4, 1)):
        super().__init__()
        s.inp = nn.Conv3d(2 * NC + 1 + 2 + 3, C, 1); s.blocks = nn.ModuleList([Block(C, d) for d in dils]); s.nout = nn.GroupNorm(8, C); s.out = nn.Conv3d(C, NC + 1, 1)
        nn.init.zeros_(s.out.weight); nn.init.zeros_(s.out.bias)           # dL == 0 exactly at init (gate = sigmoid(0) = .5 but multiplies 0)
    def forward(s, L, Sw, V, ego, coords):
        X = L.shape[2:]
        x = torch.cat([torch.softmax(L, 1), torch.softmax(Sw, 1) * V, V, ego[:, :, None, None, None].expand(-1, -1, *X), coords], 1)
        h = s.inp(x)
        for b in s.blocks: h = b(h)
        o = s.out(Fn.silu(s.nout(h)))
        return L + torch.sigmoid(o[:, NC:]) * o[:, :NC]

def nparams(m): return sum(p.numel() for p in m.parameters() if p.requires_grad)

# ------------------------------------------------------------------ geometry (box crop)
_BX = {}
def box_info(box, dev):
    k = (tuple((s_.start, s_.stop) for s_ in box), str(dev))
    if k not in _BX:
        c = _centres(dev).reshape(*GRID, 3)[box]; dims = [s.stop - s.start for s in box]
        lo = torch.tensor([s.start for s in box], device=dev); dm = torch.tensor(dims, device=dev)
        co = (c / 50.0).permute(3, 0, 1, 2)[None].contiguous(); co[:, 2] = (c[..., 2] + 5.0) / 8.0 * 2 - 1       # x,y in [-1,1] (50 m), z in [-1,1]
        _BX[k] = (c.reshape(-1, 3), lo, dm, dims, co)
    return _BX[k]

def pull_box(l2g_prev, l2g_cur, box, dev):
    """flat index into the t-1 BOX grid for every voxel of the t box + in-box flag (same maths as stageB_eval.pull_idx, restricted to the crop)"""
    T = np.linalg.inv(np.asarray(l2g_prev, np.float64)) @ np.asarray(l2g_cur, np.float64)
    c, lo, dm, dims, _ = box_info(box, dev)
    R = torch.as_tensor(T[:3, :3], dtype=torch.float32, device=dev); t = torch.as_tensor(T[:3, 3], dtype=torch.float32, device=dev)
    ix = torch.floor((c @ R.T + t - torch.as_tensor(PC_MIN, device=dev)) / VOX).long() - lo
    ok = ((ix >= 0) & (ix < dm)).all(1); flat = (ix[:, 0] * dims[1] + ix[:, 1]) * dims[2] + ix[:, 2]
    return flat.clamp(0, int(np.prod(dims)) - 1), ok

def ego_feat(l2g_prev, l2g_cur, dev):
    T = np.linalg.inv(np.asarray(l2g_prev, np.float64)) @ np.asarray(l2g_cur, np.float64)
    return torch.tensor([[float(np.linalg.norm(T[:3, 3])) / 5.0, float(math.atan2(T[1, 0], T[0, 0])) * 5.0]], dtype=torch.float32, device=dev)

class Stream:
    """per-scene streaming state of the fusion: S (18,X,Y,Z) previous fused logits (box), previous wedge (box), previous pose"""
    def __init__(s): s.S = None; s.mask = None; s.l2g = None
    def reset(s): s.S = None; s.mask = None; s.l2g = None

def fuse_step(net, st, L, mask, l2g, box, ckpt=False, drop=False):
    """L (18,200,200,16) Stage A logits of this frame, mask (200,200,16) bool wedge, l2g (4,4) pose. Returns fused box logits Fb (18,X,Y,Z) (graph kept if net is training) and updates the state."""
    dev = L.device; Lb = L[(slice(None),) + box]
    if st.S is None or drop: Fb = Lb
    else:
        flat, ok = pull_box(st.l2g, l2g, box, dev); X = Lb.shape[1:]
        v = ok & st.mask.reshape(-1)[flat]
        Sw = (st.S.reshape(NC, -1)[:, flat] * v[None]).reshape(1, NC, *X); V = v.float().reshape(1, 1, *X)
        args = (Lb[None], Sw, V, ego_feat(st.l2g, l2g, dev), box_info(box, dev)[4])
        Fb = (checkpoint(net, *args, use_reentrant=False) if ckpt else net(*args))[0]
    st.S = Fb; st.mask = mask[box]; st.l2g = l2g
    return Fb

def full_logits(L, Fb, box):
    F = L.clone(); F[(slice(None),) + box] = Fb.detach(); return F

# ------------------------------------------------------------------ loss (Stage A's: 10*CE(weighted, ignore 0) + Lovasz(non-empty voxels), on the front-wedge voxels, label 0 = ignored)
def fuse_loss(Fb, lab_box, cls_w):
    m = lab_box != 0
    if not bool(m.any()): return Fb.sum() * 0.0
    x = Fb.permute(1, 2, 3, 0)[m].float(); y = lab_box[m].long()
    ce = Fn.cross_entropy(x, y, weight=cls_w)
    ne = y != EMPTY
    from utils.lovasz_losses import lovasz_softmax_flat
    lov = lovasz_softmax_flat(torch.softmax(x[ne], 1), y[ne]) if bool(ne.any()) else x.sum() * 0.0
    return 10.0 * ce + lov

# ------------------------------------------------------------------ data
def scene_meta(metas, label, dev):
    n = len(metas[0]); masks = [torch.as_tensor(metas[0][i][0]["front_mask"], device=dev) for i in range(n)]
    l2g = [np.array(metas[0][i][0]["lidar2global"][1]) if "lidar2global" in metas[0][i][0] else None for i in range(n)]
    if n > 1 and l2g[0] is None: l2g[0] = np.array(metas[0][1][0]["lidar2global"][0])      # frame 0 carries no pose pair; frame 1's pair = [pose_0, pose_1]
    return n, masks, l2g

def stageA_logits(model, imgs, metas, label, i):
    out = model(imgs=imgs[:, i], metas=metas[0][i], label=label[:, i:i + 1], test_mode=True)
    if out.get("front_box") is not None:
        import front_lib; front_lib.uncrop(out)
    return out["ce_input"][-1].float()

def get_box():
    import front_lib; return front_lib.crop_box()

def load_frozen_stageA(config, ckpt):
    cfg, model, info = SB.load_model(config, ckpt)
    for p in model.parameters(): p.requires_grad_(False)
    return cfg, model.eval(), info

# ------------------------------------------------------------------ whole-scene streaming eval (stageB_eval conventions: every frame once, same mask, classes 1..16, pooled confusion, bins, flicker pair counts)
@torch.no_grad()
def stream_eval(stageA, net, loader, dev, box, alphas=(0.75,), nscenes=None, log=print, boot=0, check_equal=False):
    net.eval(); names = ["single", "fuse"] + [f"ema{a}" for a in alphas]; acc = {n: SB.Acc(dev) for n in names}; gt_pair = torch.zeros(8, dtype=torch.float64, device=dev)
    nfr = 0; nsc = 0; t0 = time.time(); ndiff = 0; maxdiff = 0.0; lens = []
    for imgs, metas, label in loader:
        nsc += 1; imgs, label = imgs.to(dev), label.to(dev); n, masks, l2g = scene_meta(metas, label, dev); lens.append(n); labs = [label[0, i].long() for i in range(n)]
        st = Stream(); Q = {a: None for a in alphas}; preds = {nm: [] for nm in names}
        for i in range(n):
            np.random.seed(1000 + i); torch.manual_seed(1000 + i)
            L = stageA_logits(stageA, imgs, metas, label, i)
            pe = lambda lg: torch.where(masks[i], lg.argmax(0), torch.full_like(labs[i], EMPTY)).to(torch.uint8)
            ps = pe(L); Fb = fuse_step(net, st, L, masks[i], l2g[i], box); Ff = full_logits(L, Fb, box); pf = pe(Ff)
            if check_equal: ndiff += int((ps != pf).sum()); maxdiff = max(maxdiff, float((Ff - L).abs().max()))
            P = torch.softmax(L, 0); out_p = {"single": ps, "fuse": pf}
            fi = SB.pull_idx(l2g[i - 1], l2g[i], dev) if i > 0 else None
            for al in alphas:
                if i == 0: Q[al] = P
                else:
                    ok = (fi[1] & masks[i - 1].reshape(-1)[fi[0]]).reshape(GRID)
                    Wq = torch.where(fi[1][None], Q[al].reshape(NC, -1)[:, fi[0]], torch.zeros((), device=dev)).reshape(NC, *GRID)
                    Q[al] = torch.where(ok[None], al * P + (1 - al) * Wq, P)
                out_p[f"ema{al}"] = pe(Q[al])
            for nm in names: preds[nm].append(out_p[nm]); acc[nm].add(out_p[nm], labs[i], i)
        nfr += n
        for nm in names: acc[nm].end_scene()
        for i in range(1, n):
            fi = SB.pull_idx(l2g[i - 1], l2g[i], dev); R = masks[i] & SB.warp(masks[i - 1], fi, False) & fi[1].reshape(GRID); Lw = SB.warp(labs[i - 1], fi, 0)
            gt_pair += SB.pair_counts(labs[i], Lw, labs[i], Lw, R, with_ghost=False)
            for nm in names: acc[nm].pair += SB.pair_counts(preds[nm][i], SB.warp(preds[nm][i - 1], fi, EMPTY), labs[i], Lw, R)
        log(f"eval scene {nsc} frames {n} t={time.time() - t0:.0f}s")
        if nscenes and nsc >= nscenes: break
    R_ = dict(frames=nfr, scenes=nsc, scene_lengths=lens, seconds=time.time() - t0, variants={}, gt_reference=SB.flick_summary(gt_pair))
    for nm in names:
        A_ = acc[nm]; R_["variants"][nm] = dict(all=SB.cm_stats(A_.total()), bins={BIN_NAMES[b]: SB.cm_stats(A_.bins[b]) for b in range(len(BINS))}, **SB.flick_summary(A_.pair))
    if check_equal: R_["fuse_vs_single"] = dict(pred_diff_voxels=ndiff, max_abs_logit_diff=maxdiff)
    if boot:
        sg = np.stack(acc["single"].scene)
        for nm in names:
            if nm != "single": R_.setdefault("boot_vs_single", {})[nm] = SB.boot_delta(np.stack(acc[nm].scene), sg, boot)
        for nm in names:
            if nm.startswith("ema"): R_.setdefault("boot_fuse_minus_ema", {})[nm] = SB.boot_delta(np.stack(acc["fuse"].scene), np.stack(acc[nm].scene), boot)
    return R_

def headline(R_):
    return {k: dict(miou=round(100 * v["all"]["miou"], 2), iou=round(100 * v["all"]["iou_geo"], 2), flicker=None if v["flicker"] is None else round(v["flicker"], 4), mSTCV=None if v["mSTCV"] is None else round(v["mSTCV"], 4)) for k, v in R_["variants"].items()}

def make_stream_loader(cfg, nscenes, work, workers):
    return SB.make_loader(cfg, nscenes, work, workers)

def make_train_loader(cfg, T, nsamp, workers, flip=False):
    """T consecutive keyframes per sample, random scene/window (like run_stream.loader). flip aug OFF by default: a per-clip mirror would need the poses mirrored too."""
    from dataset import OPENOCC_DATASET, OPENOCC_DATAWRAPPER, custom_collate_fn
    from torch.utils.data import DataLoader, RandomSampler
    dc = dict(cfg.train_dataset_config); dc["num_frames"] = T; wc = dict(cfg.train_wrapper_config); wc["flip"] = flip
    w = OPENOCC_DATAWRAPPER.build(wc, default_args={'in_dataset': OPENOCC_DATASET.build(dc)})
    return DataLoader(w, batch_size=1, sampler=RandomSampler(w, replacement=True, num_samples=nsamp), num_workers=workers, collate_fn=custom_collate_fn, pin_memory=True, persistent_workers=False, prefetch_factor=2 if workers else None)
