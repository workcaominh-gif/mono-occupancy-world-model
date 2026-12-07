"""Stage C on top of Stage B-fuse: action-conditioned forecast (+1/+2/+3 s occupancy) + path head + brake head, all reading the FUSED LOGITS F_t.

STATE. Frozen Stage A (FrontSegmentor) -> logits L_t; frozen FuseNet (fuse_lib) fuses L_t with the ego-warped previous fused logits -> F_t (18 x box).
F_t is run causally over the clip (frames <= t, no grad) and is the world state at t. Outside the front wedge of frame t the state is replaced by
the 'empty' logit vector E (so the baselines, which only see the wedge, and the model see the same thing).

FORECAST (the ONLY consumer of the future ego plan). For k = 2, 4, 6 keyframes (1, 2, 3 s):
  base_h = nearest warp of the state F_t by the TRUE planned ego motion t -> t+k (same index maths as fuse_lib.pull_box; source outside the box -> E)
  W_h    = base_0 for h = 0, else one-step warp of the previous prediction P_{h-1} by the plan segment (rolled step by step)
  r_h    = DynNet(softmax(W_h), validity, coords | FiLM(action embedding of plan + past ego state + horizon))   [zero-init last conv]
  c_h    = warp(c_{h-1}) + r_h (residual carried along),   P_h = base_h + c_h        => untrained: P_h == plan-warp of F_t EXACTLY.
Loss: Stage A's 10*CE(weighted) + Lovasz vs the future keyframe's label inside that keyframe's front wedge (fuse_lib.fuse_loss).

PATH / BRAKE heads read ONLY F_t (+ past-only ego state incl. pedal now): a strided 3D conv trunk -> tokens -> K learned queries (ego-conditioned)
cross-attend -> MLP. No plan input. Brake label = pedal ONSET (stagec_lib), scenes without CAN / pedal already down are masked (-1).

CAUSALITY: F_t uses images <= t. ego state uses poses/pedal <= t. The plan (true future poses) goes into the forecast only; labels are targets only.
"""
import os, sys, time, json, math, numpy as np, torch, torch.nn as nn, torch.nn.functional as Fn
from torch.utils.checkpoint import checkpoint
HERE = os.path.dirname(os.path.abspath(__file__))
for p_ in (os.getcwd(), HERE, os.path.dirname(HERE)):
    if p_ not in sys.path: sys.path.insert(0, p_)
import stagec_lib as S
import fuse_lib as FL
from fuse_lib import NC, EMPTY

E_LOGIT = 8.0       # logit of the 'empty' class in the fill vector (all other classes 0) => argmax == EMPTY

def empty_vec(dev):
    e = torch.zeros(NC, device=dev); e[EMPTY] = E_LOGIT; return e

def mask_state(Fb, mask_box):
    """state logits outside the front wedge -> E (what a baseline that only sees the wedge-masked prediction sees)"""
    return torch.where(mask_box[None], Fb, empty_vec(Fb.device)[:, None, None, None])

def warp_box(P, flat, ok, fill):
    """P (C,X,Y,Z) box tensor; flat/ok from fuse_lib.pull_box; fill (C,) vector or scalar. nearest."""
    out = P.reshape(P.shape[0], -1)[:, flat]; f = fill[:, None] if torch.is_tensor(fill) else fill
    return torch.where(ok[None], out, f).reshape(P.shape)

def warp_grid_box(G, flat, ok, fill=EMPTY):
    return torch.where(ok, G.reshape(-1)[flat], torch.full_like(G.reshape(-1), fill)).reshape(G.shape)

# ------------------------------------------------------------------ nets
class ActionEnc(nn.Module):
    """plan (6x4 FUTURE poses) + this step's segment + past-only ego state + horizon -> d-vector. Same maths as stagec_lib.StageC.action."""
    def __init__(s, d=128):
        super().__init__(); s.plan_enc = S.MLP(S.NPLAN * 4 + 8 + S.EGO_DIM, 2 * d, d); s.hor = nn.Embedding(len(S.HK), d); s.act_norm = nn.LayerNorm(d)
    action = S.StageC.action
    _ps = staticmethod(S.StageC._ps)

class DynNet(nn.Module):
    """3D conv dynamics block, FiLM-conditioned on the action embedding; predicts a residual on the warped logits. Zero-init output."""
    def __init__(s, C=32, dils=(1, 2, 4), act_dim=128):
        super().__init__()
        s.inp = nn.Conv3d(NC + 1 + 3, C, 1); s.film = nn.Linear(act_dim, 2 * C); nn.init.zeros_(s.film.weight); nn.init.zeros_(s.film.bias)
        s.blocks = nn.ModuleList([FL.Block(C, d) for d in dils]); s.nout = nn.GroupNorm(8, C); s.out = nn.Conv3d(C, NC, 1); nn.init.zeros_(s.out.weight); nn.init.zeros_(s.out.bias)
    def forward(s, W, V, coords, act):
        h = s.inp(torch.cat([torch.softmax(W, 1), V, coords], 1)); g, b = s.film(act).chunk(2, -1)
        h = h * (1 + g[:, :, None, None, None]) + b[:, :, None, None, None]
        for blk in s.blocks: h = blk(h)
        return s.out(Fn.silu(s.nout(h)))

class GateDynNet(nn.Module):
    """C3: dynamics block with the context to FILL newly visible area. Inputs: softmax of the rolled warp W, the direct plan-warp, the UNWARPED state (copy-last),
    warp-validity V, newly-visible mask NV (target wedge minus warped-source coverage), coords. Outputs a residual (zero-init) and a per-voxel gate logit.
    gate = out_g(h) + gscale*(2V-1): out_g zero-init, so at init g ~ 1 where the warp is valid and ~ 0 where it is not (INIT only; training moves it)."""
    def __init__(s, C=32, dils=(1, 2, 4), act_dim=128, gscale=12.0):
        super().__init__()
        s.inp = nn.Conv3d(3 * NC + 2 + 3, C, 1); s.film = nn.Linear(act_dim, 2 * C); nn.init.zeros_(s.film.weight); nn.init.zeros_(s.film.bias)
        s.blocks = nn.ModuleList([FL.Block(C, d) for d in dils]); s.nout = nn.GroupNorm(8, C)
        s.out = nn.Conv3d(C, NC + 1, 1); nn.init.zeros_(s.out.weight); nn.init.zeros_(s.out.bias); s.gscale = nn.Parameter(torch.tensor(float(gscale)))
    def forward(s, W, base, copy, V, NV, coords, act):
        h = s.inp(torch.cat([torch.softmax(W, 1), torch.softmax(base, 1), torch.softmax(copy, 1), V, NV, coords], 1)); g, b = s.film(act).chunk(2, -1)
        h = h * (1 + g[:, :, None, None, None]) + b[:, :, None, None, None]
        for blk in s.blocks: h = blk(h)
        o = s.out(Fn.silu(s.nout(h)))
        return o[:, :NC], o[:, NC:] + s.gscale * (2 * V - 1)

class StageCFuse(nn.Module):
    def __init__(s, C=32, d=128, K=8, trunk=(32, 64, 64), gate=False):
        super().__init__()
        s.gate = gate; s.nv = []
        s.act = ActionEnc(d); s.dyn = GateDynNet(C, act_dim=d) if gate else DynNet(C, act_dim=d)
        L = []; ci = NC + 3
        for co in trunk: L += [nn.Conv3d(ci, co, 3, stride=2, padding=1), nn.GroupNorm(8, co), nn.SiLU()]; ci = co
        s.trunk = nn.Sequential(*L); n_in = trunk[-1] + 3
        s.pool_path = S.AttnPool(n_in, d, K); s.pool_brake = S.AttnPool(n_in, d, K)
        s.path_head = S.MLP(K * d, 2 * d, S.NPLAN * 2); s.brake_head = S.MLP(K * d, d, 1)
        nn.init.zeros_(s.path_head.net[-1].weight); nn.init.zeros_(s.path_head.net[-1].bias)
        nn.init.zeros_(s.brake_head.net[-1].weight); nn.init.constant_(s.brake_head.net[-1].bias, -2.0)

    def forecast(s, Fm, l2g_f, plan, ego, box, learned=True, ckpt=False, src_mask=None, tgt_masks=None):
        """Fm (18,X,Y,Z) wedge-masked fused logits of frame t. l2g_f = poses of frames t, t+2, t+4, t+6 (the PLAN, future). plan (1,6,4), ego (1,7).
        Returns [P_1s, P_2s, P_3s] logits (18,X,Y,Z), each in the frame of its own future keyframe. learned=False -> pure plan-warp.
        gate=True (C3) also needs src_mask (X,Y,Z bool, wedge of frame t in the box) and tgt_masks (3 x bool, wedge of each target keyframe); P = g*warp + (1-g)*copy + residual,
        s.nv = the newly-visible masks (target wedge & ~valid warp) of the last call."""
        dev = Fm.device; E = empty_vec(dev); co = FL.box_info(box, dev)[4]; X = Fm.shape[1:]; outs = []; prev = Fm; c = None; s.nv = []
        for h in range(len(S.HK)):
            f0, o0 = FL.pull_box(l2g_f[0], l2g_f[h + 1], box, dev); base = warp_box(Fm, f0, o0, E)      # direct warp t -> t+k (exact plan-warp)
            if h == 0: W, ok, fl = base, o0, None
            else: fl, ok = FL.pull_box(l2g_f[h], l2g_f[h + 1], box, dev); W = warp_box(prev, fl, ok, E)       # one rolled step
            if s.gate:
                v = (o0 & src_mask.reshape(-1)[f0]).reshape(X); nv = tgt_masks[h] & ~v; s.nv.append(nv)       # v: target voxel pulls from inside the source wedge
            if learned:
                if s.gate:
                    args = (W[None], base[None], Fm[None], v.float().reshape(1, 1, *X), nv.float().reshape(1, 1, *X), co, s.act.action(plan, ego, h))
                    r, gl = (checkpoint(s.dyn, *args, use_reentrant=False) if ckpt and torch.is_grad_enabled() else s.dyn(*args)); r, g = r[0], torch.sigmoid(gl[0])
                    c = r if c is None else warp_box(c, fl, ok, 0.0) + r
                    P = g * base + (1 - g) * Fm + c
                else:
                    args = (W[None], ok.float().reshape(1, 1, *X), co, s.act.action(plan, ego, h))
                    r = (checkpoint(s.dyn, *args, use_reentrant=False) if ckpt and torch.is_grad_enabled() else s.dyn(*args))[0]
                    c = r if c is None else warp_box(c, fl, ok, 0.0) + r
                    P = base + c
            else: P = base
            outs.append(P); prev = P
        return outs

    def decide(s, Fm, ego, box):
        """path (1,6,2) metres + brake logit (1,) from the state at t and the PAST-ONLY ego state. No plan."""
        co = FL.box_info(box, Fm.device)[4]; h = s.trunk(torch.cat([torch.softmax(Fm, 0)[None], co], 1))
        tc = Fn.adaptive_avg_pool3d(co, h.shape[2:]); tok = torch.cat([h, tc], 1).flatten(2).transpose(1, 2)
        p = s.path_head(s.pool_path(tok, ego)); b = s.brake_head(s.pool_brake(tok, ego))
        return p.float().view(-1, S.NPLAN, 2) * 10.0, b.float().squeeze(-1)

def nparams(m): return sum(p.numel() for p in m.parameters() if p.requires_grad)

def occ_loss(Fb, lab_box, cls_w, nv=None, nv_w=2.0, w_geo=0.5):
    """C3 loss on one future keyframe: 10*CE(class-weighted, newly-visible voxels weighted 1+nv_w) + Lovasz + w_geo*BCE(occupied vs empty) inside the labelled wedge."""
    m = lab_box != 0
    if not bool(m.any()): return Fb.sum() * 0.0
    x = Fb.permute(1, 2, 3, 0)[m].float(); y = lab_box[m].long(); w = cls_w[y]
    if nv is not None and nv_w: w = w * (1 + nv_w * nv[m].float())
    ce = (Fn.cross_entropy(x, y, reduction="none") * w).sum() / w.sum().clamp_min(1e-6)
    ne = y != EMPTY
    from utils.lovasz_losses import lovasz_softmax_flat
    lov = lovasz_softmax_flat(torch.softmax(x[ne], 1), y[ne]) if bool(ne.any()) else x.sum() * 0.0
    occ_logit = torch.logsumexp(x[:, [i for i in range(NC) if i != EMPTY]], 1) - x[:, EMPTY]
    bce = Fn.binary_cross_entropy_with_logits(occ_logit, ne.float()) if w_geo else x.sum() * 0.0
    return 10.0 * ce + lov + w_geo * bce

# ------------------------------------------------------------------ data
def make_loader(cfg, train, num_frames=None, nsamp=None, workers=3, imageset=None):
    """StageCDataset (per-frame pose / timestamp / can_bus / scene_name in metas) + the config's stream wrapper. Train: flip OFF (a mirrored clip needs mirrored poses)."""
    from torch.utils.data import DataLoader, RandomSampler
    from dataset import OPENOCC_DATASET, OPENOCC_DATAWRAPPER, custom_collate_fn
    S.register_dataset()
    dc = dict(cfg.train_dataset_config if train else cfg.val_dataset_config); dc["type"] = "StageCDataset"
    if imageset: dc["imageset"] = imageset
    dc["num_frames"] = num_frames if train else None
    wc = dict(cfg.train_wrapper_config if train else cfg.val_wrapper_config)
    if train: wc["flip"] = False
    w = OPENOCC_DATAWRAPPER.build(wc, default_args={'in_dataset': OPENOCC_DATASET.build(dc)})
    return DataLoader(w, batch_size=1, sampler=RandomSampler(w, replacement=True, num_samples=nsamp) if train else None, shuffle=False, num_workers=workers,
                      collate_fn=custom_collate_fn, pin_memory=True, prefetch_factor=2 if workers else None)

def sub_imageset(cfg, nscenes, path, names=None):
    import pickle
    d = pickle.load(open(cfg.val_dataset_config.imageset, "rb")); ks = names or sorted(d["infos"])[:nscenes]; d["infos"] = {k: d["infos"][k] for k in ks}
    pickle.dump(d, open(path, "wb")); return path

def load_stack(a_cfg, stagea_ckpt, stagea_config, fuse_ckpt, dev, box_needed=True):
    """frozen Stage A + frozen FuseNet (from fuse_ckpt, C read from the weights)"""
    cfgA, stageA, info = FL.load_frozen_stageA(stagea_config, stagea_ckpt)
    c = torch.load(fuse_ckpt, map_location="cpu"); C = c["net"]["inp.weight"].shape[0]; fuse = FL.FuseNet(C=C).to(dev); fuse.load_state_dict(c["net"]); fuse.eval()
    for p in fuse.parameters(): p.requires_grad_(False)
    return stageA, fuse, dict(stagea=info, fuse_C=C, fuse_step=c.get("step"))

@torch.no_grad()
def run_states(stageA, fuse, imgs, metas, label, masks, l2g, upto, box, want=None):
    """causal fused-logit state over frames 0..upto of one clip; yields (i, Fb) (box logits (18,X,Y,Z), no grad). Same per-frame seeding as fuse_lib.stream_eval."""
    st = FL.Stream()
    for i in range(upto + 1):
        np.random.seed(1000 + i); torch.manual_seed(1000 + i)
        L = FL.stageA_logits(stageA, imgs, metas, label, i)
        Fb = FL.fuse_step(fuse, st, L, masks[i], l2g[i], box)
        if want is None or i in want: yield i, Fb

def clip_inputs(metas, label, dev, brake_thr=1.5, can_dir=None):
    mm = metas[0]; n = len(mm); masks = [torch.as_tensor(np.asarray(mm[i][0]["front_mask"]), device=dev).bool() for i in range(n)]
    l2g, tg = S.scene_targets_from_metas(mm, brake_thr, can_dir); return n, masks, l2g, tg

def plan_poses_list(l2g, t): return [l2g[t + k] for k in (0,) + S.HK]

# ------------------------------------------------------------------ eval
def conf(pred, lab):
    m = lab != 0; return torch.bincount(lab[m] * 18 + pred[m].long(), minlength=324).reshape(18, 18).cpu().numpy()

METH = ["model", "copy-last", "const-vel", "plan-warp"]

@torch.no_grad()
def evaluate(stageA, fuse, sc, loader, dev, box, brake_label="onset", stride=2, nscenes=None, can_dir=None, brake_thr=1.5, log=print):
    sc.eval(); BK = "brake_" + brake_label
    cm = {m: [np.zeros((18, 18), np.int64) for _ in S.HK] for m in METH}; cm_now = np.zeros((18, 18), np.int64)
    P = dict(model=[], cv=[], gt=[]); B = dict(y=[], model=[], base=[], pedal=[]); n_pos = 0; n_mask = 0; n_nocan = 0; n_sc_nocan = 0; src = set(); t0 = time.time(); nsc = 0
    for imgs, metas, label in loader:
        nsc += 1; imgs, label = imgs.to(dev), label.to(dev); n, masks, l2g, tg = clip_inputs(metas, label, dev, brake_thr, can_dir); src.add(tg["source"])
        if not tg["t"]: continue
        n_sc_nocan += 0 if tg["has_can"] else 1; want_all = set(tg["t"]); want = set(tg["t"][::stride])
        for i, Fb in run_states(stageA, fuse, imgs, metas, label, masks, l2g, max(tg["t"]), box, want_all):
            j = tg["t"].index(i); Fm = mask_state(Fb, masks[i][box]); ego = S.to_t(tg["ego"][j], dev)
            pp, bl = sc.decide(Fm, ego, box); yb = tg[BK][j]
            if yb < 0: n_mask += 1; n_nocan += 0 if tg["has_can"] else 1
            else: B["y"].append(yb); B["model"].append(float(torch.sigmoid(bl)[0])); B["base"].append(-tg["a_now"][j]); B["pedal"].append(tg["pedal_now"][j])
            if i not in want: continue
            n_pos += 1; plan = S.to_t(tg["plan"][j], dev)[0:1]; lf = plan_poses_list(l2g, i)
            cur = Fm.argmax(0); cm_now += conf(cur, torch.where(masks[i][box], label[0, i].long()[box], 0))
            fa = sc.forecast(Fm, lf, plan, ego, box, learned=True, src_mask=masks[i][box], tgt_masks=[masks[i + k][box] for k in S.HK]); cvp = S.cv_pose_chain(l2g, i, S.HK[-1])
            for h, k in enumerate(S.HK):
                idx = i + k; mf = masks[idx][box]; lab = torch.where(mf, label[0, idx].long()[box], 0)
                fp, okp = FL.pull_box(l2g[i], l2g[idx], box, dev); fc, okc = FL.pull_box(l2g[i], cvp[k], box, dev)
                pred = {"model": fa[h].argmax(0), "copy-last": cur, "const-vel": warp_grid_box(cur, fc, okc), "plan-warp": warp_grid_box(cur, fp, okp)}
                for nm in METH: cm[nm][h] += conf(torch.where(mf, pred[nm], torch.full_like(pred[nm], EMPTY)), lab)
            P["model"].append(pp[0].cpu().numpy()); P["cv"].append(tg["path_cv"][j]); P["gt"].append(tg["path"][j])
        log(f"scene {nsc} done, {n_pos} positions, {time.time() - t0:.0f}s")
    res = dict(brake_label=BK, brake_masked_positions=n_mask, brake_masked_no_can=n_nocan, scenes_no_can=n_sc_nocan, scenes=nsc, positions=n_pos, speed_source=sorted(src), stride=stride, occ={}, path={}, brake={}, seconds=time.time() - t0)
    L = ["", "=== FUTURE OCCUPANCY (front wedge of the target keyframe; mIoU over classes 1-16 / geometric IoU), %d scenes, %d positions ===" % (nsc, n_pos)]
    s0 = S.occ_stats(cm_now); res["occ"]["nowcast"] = s0; L.append("nowcast (0 s, fused state vs its own label): mIoU %.3f IoU %.3f" % (s0["miou"], s0["iou_geo"]))
    L.append("%-12s" % "method" + "".join("   +%ds mIoU  IoU " % h for h in S.HORIZON_S))
    for nm in METH:
        row = [S.occ_stats(cm[nm][h]) for h in range(len(S.HK))]; res["occ"][nm] = {"+%ds" % S.HORIZON_S[h]: row[h] for h in range(len(S.HK))}
        L.append("%-12s" % nm + "".join("   %.3f   %.3f " % (r["miou"], r["iou_geo"]) for r in row))
    if P["gt"]:
        pm, pc, pg = np.array(P["model"]), np.array(P["cv"]), np.array(P["gt"]); r_m, r_c = S.path_l2(pm, pg), S.path_l2(pc, pg); res["path"] = dict(model=r_m, const_vel=r_c)
        L += ["", "=== PATH L2 (m), %d samples ===" % len(pg), "%-12s" % "method" + "".join("   L2@%ds  avg<=%ds" % (h, h) for h in S.HORIZON_S)]
        for n_, r in (("model", r_m), ("const-vel", r_c)): L.append("%-12s" % n_ + "".join("   %.3f   %.3f  " % (r["L2@%ds" % h], r["L2avg<=%ds" % h]) for h in S.HORIZON_S))
    y = np.array(B["y"]); rate = float(y.mean()) if len(y) else float("nan")
    res["brake"] = dict(positives=int(y.sum()), n=len(y), base_rate=rate, model=dict(auroc=S.auroc(y, B["model"]), ap=S.average_precision(y, B["model"])),
                        accel_now=dict(auroc=S.auroc(y, B["base"]), ap=S.average_precision(y, B["base"])), pedal_now=dict(auroc=S.auroc(y, B["pedal"]), ap=S.average_precision(y, B["pedal"])), base=dict(auroc=0.5, ap=rate))
    L += ["", "=== BRAKE (%s): %d positives of %d valid positions (base rate %.3f); ignored %d (%d in %d no-CAN scenes) ===" % (BK, y.sum(), len(y), rate, n_mask, n_nocan, n_sc_nocan), "%-12s  AUROC   AP" % "method"]
    for n_, k in (("model", "model"), ("accel-now", "accel_now"), ("pedal-now", "pedal_now"), ("base rate", "base")): L.append("%-12s  %.3f  %.3f" % (n_, res["brake"][k]["auroc"], res["brake"][k]["ap"]))
    for l in L: log(l)
    res["table"] = "\n".join(L); return res
