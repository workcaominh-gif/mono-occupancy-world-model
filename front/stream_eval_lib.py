"""Stage B evaluation: streaming quality + memory test, all scored inside the front wedge (labels outside it are 0 = ignored).
 (a) full-scene streaming mIoU / IoU on the val scenes (the number run_stream uses for model selection, same IOUEvalBatch as before)
 (b) per-frame-index curve of the stream: mIoU at frame 0, 1-4, 5-9, 10-19, 20-39
 (c) same frames with history reset every frame (single-frame baseline)
 (d) blackout: after >=10 frames of history the camera is covered for 1 s / 2 s / 3 s (2 / 4 / 6 keyframes at 2 Hz); the model's memory-only
     prediction (blackout_lib.step mode="memory": no images, the image-aggregation layers removed, only the ego warp + spconv/ffn/norm/refine run; mode "zero_feat" = old test) is scored against "warp" (last map slid with ego motion, no model)
     and "frozen" (last map unchanged), plus "ctrl" (same frames with the camera on = upper reference). Each metric is reported for all classes
     and for the moving classes (bicycle bus car constr. motorcycle pedestrian trailer truck).
One blackout of 6 keyframes is run per start frame (10, 20, 30 when the scene is long enough); the 1 s / 2 s / 3 s numbers are the first 2 / 4 / 6
blackout steps of the same run (the blackout is causal, so a prefix is identical to a separate shorter run).
"model" = the first of bo_modes (default "memory"); every further mode is reported as "model_<mode>" (e.g. model_zero_feat) next to it.
Standalone: python stream_eval_lib.py CONFIG CKPT [--scenes 2] [--modes memory,zero_feat] (cwd = GaussianWorld repo); or rescore_blackout.sh CKPT."""
import os, sys, time, math, numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__))
for p_ in (os.getcwd(), HERE, os.path.dirname(HERE)):
    if p_ not in sys.path: sys.path.insert(0, p_)
DYN = [2, 3, 4, 5, 6, 7, 9, 10]          # bicycle bus car constr. motorcycle pedestrian trailer truck (same list as demo_v00.DYN)
EMPTY = 17; GRID = (200, 200, 16); PC_MIN = np.array([-50., -50., -5.], np.float32); VOX = 0.5
BINS = [(0, 1), (1, 5), (5, 10), (10, 20), (20, 40)]          # frame index [lo, hi)
BIN_NAMES = ["0", "1-4", "5-9", "10-19", "20-39"]
STARTS = (10, 20, 30); NB = 6; HORIZONS = (2, 4, 6)
_CENT = {}

def _centres(dev):
    if dev not in _CENT:
        ax = [(torch.arange(n, dtype=torch.float32) + 0.5) * VOX + float(PC_MIN[i]) for i, n in enumerate(GRID)]
        _CENT[dev] = torch.stack(torch.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3).to(dev)
    return _CENT[dev]

def egowarp_t(pred_last, l2g_last, l2g_cur):
    """Same maths as demo_v00.egowarp, on the GPU: move the last predicted grid with the ego pose only (nothing new appears, nothing moves)."""
    T = np.linalg.inv(np.asarray(l2g_last, np.float64)) @ np.asarray(l2g_cur, np.float64)
    dev = pred_last.device; c = _centres(dev)
    R = torch.as_tensor(T[:3, :3], dtype=torch.float32, device=dev); t = torch.as_tensor(T[:3, 3], dtype=torch.float32, device=dev)
    ix = torch.floor((c @ R.T + t - torch.as_tensor(PC_MIN, device=dev)) / VOX).long()
    g = torch.as_tensor(GRID, device=dev)
    ok = ((ix >= 0) & (ix < g)).all(1)
    out = torch.full((int(np.prod(GRID)),), EMPTY, dtype=pred_last.dtype, device=dev)
    flat = (ix[:, 0] * GRID[1] + ix[:, 1]) * GRID[2] + ix[:, 2]
    out[ok] = pred_last.reshape(-1)[flat[ok]]
    return out.reshape(GRID)

def cmat(pr, lb):
    """18x18 confusion [gt, pred] over voxels with gt != 0 (0 = ignored / outside wedge)."""
    m = lb != 0
    return torch.bincount(lb[m].long() * 18 + pr[m].long(), minlength=324).reshape(18, 18)

def _nm(a):
    a = a[~np.isnan(a)]
    return float(a.mean()) if len(a) else None

def stats(cm):
    cm = cm.double().cpu().numpy() if torch.is_tensor(cm) else np.asarray(cm, np.float64)
    tp = np.diag(cm); fp = cm.sum(0) - tp; fn = cm.sum(1) - tp
    iou = np.where((tp + fn) > 0, tp / np.maximum(tp + fp + fn, 1), np.nan)
    inter = cm[1:17, 1:17].sum(); g = cm[1:17].sum(); p = cm[:, 1:17].sum()
    return dict(miou=_nm(iou[1:17]), miou_dyn=_nm(iou[DYN]), iou_geo=float(inter / max(g + p - inter, 1)), voxels=int(cm.sum()),
                per_class=[None if math.isnan(x) else float(x) for x in iou[1:17]])

def _clone_hist(h): return [x.clone() for x in h]

def _pred(out, mask_t):
    if out.get("front_box") is not None:
        import front_lib; front_lib.uncrop(out)
    return torch.where(mask_t, out["ce_input"].argmax(1)[-1], torch.full_like(mask_t, EMPTY, dtype=torch.long)).to(torch.uint8)

@torch.no_grad()
def full_eval(model, loader, IOUEvalBatch, max_scenes=None, do_single=True, do_blackout=True, log=print, bo_modes=("memory",)):
    import front_lib
    bo_keys = ["model" if i == 0 else "model_" + m for i, m in enumerate(bo_modes)]
    dev = torch.device("cuda"); t0 = time.time()
    sem = IOUEvalBatch(18, bs=2, ignore=[0]); geo = IOUEvalBatch(2, bs=2, ignore=[])
    z = lambda: torch.zeros(18, 18, dtype=torch.long, device=dev)
    c_stream = [z() for _ in BINS]; c_single = [z() for _ in BINS]
    c_bo = {k: [z() for _ in range(NB)] for k in bo_keys + ["warp", "frozen", "ctrl"]}
    dummy = torch.full((1, 1) + GRID, EMPTY, dtype=torch.long, device=dev)
    nframes = 0; nscenes = 0; nbo = 0
    model.eval()
    st_np = np.random.get_state()
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        for imgs, metas, label in loader:
            if max_scenes is not None and nscenes >= max_scenes: break
            nscenes += 1
            imgs, label = imgs.cuda(), label.cuda(); n = imgs.shape[1]
            masks = [torch.as_tensor(metas[0][i][0]["front_mask"], device=dev) for i in range(n)]
            l2g = [np.array(metas[0][i][0]["lidar2global"][1]) if "lidar2global" in metas[0][i][0] else None for i in range(n)]      # frame 0 has no pose pair (nothing to warp)
            h = None; preds = []; snaps = {}
            for i in range(n):                                                    # (a)+(b): the stream
                if do_blackout and i in STARTS and i + NB <= n: snaps[i] = _clone_hist(h)
                np.random.seed(1000 + i); torch.manual_seed(1000 + i)
                out = model(imgs=imgs[:, i], metas=metas[0][i], label=label[:, i:i + 1], history_anchor=h); h = out["history_anchor"]
                pr = _pred(out, masks[i]); preds.append(pr); lb = label[0, i].long()
                bi = [b for b, (lo, hi) in enumerate(BINS) if lo <= i < hi][0]
                c_stream[bi] += cmat(pr, lb); nframes += 1
                m = masks[i].flatten(); p1 = out["ce_input"].argmax(1).long().flatten(1)[:, m].cpu(); l1 = out["ce_label"].long().flatten(1)[:, m].cpu()   # all decoder layers, like the old evaluate()
                sem.addBatch(p1, l1); geo.addBatch(((p1 > 0) & (p1 < 17)).long(), ((l1 > 0) & (l1 < 17)).long())
            if do_single:                                                         # (c): history reset every frame
                for i in range(n):
                    np.random.seed(1000 + i); torch.manual_seed(1000 + i)
                    out = model(imgs=imgs[:, i], metas=metas[0][i], label=label[:, i:i + 1], history_anchor=None)
                    bi = [b for b, (lo, hi) in enumerate(BINS) if lo <= i < hi][0]
                    c_single[bi] += cmat(_pred(out, masks[i]), label[0, i].long())
            for s, hb in snaps.items():                                            # (d): blackout for NB keyframes from start frame s
                last, l2g_last = preds[s - 1], l2g[s - 1]; nbo += 1; hbs = {m_: _clone_hist(hb) for m_ in bo_modes}
                for k in range(NB):
                    j = s + k; lb = label[0, j].long()
                    model.head.mask = masks[j]; model.head.box = None
                    for mi, (m_, kk) in enumerate(zip(bo_modes, bo_keys)):          # each mode keeps its own history chain
                        np.random.seed(1000 + j); torch.manual_seed(1000 + j)
                        out = front_lib.blackout_step(model, metas[0][j], dummy, hbs[m_], set_head=False, mode=m_); hbs[m_] = out["history_anchor"]
                        c_bo[kk][k] += cmat(_pred(out, masks[j]), lb)
                    c_bo["warp"][k] += cmat(torch.where(masks[j], egowarp_t(last, l2g_last, l2g[j]), torch.full_like(last, EMPTY)), lb)
                    c_bo["frozen"][k] += cmat(torch.where(masks[j], last, torch.full_like(last, EMPTY)), lb)
                    c_bo["ctrl"][k] += cmat(preds[j], lb)
    np.random.set_state(st_np)
    s_ = sem.getIoU(); g_ = geo.getIoU()
    res = dict(frames=nframes, scenes=nscenes, mIoU=[float(x) for x in s_[:, 1:17].mean(-1)], IoU=[float(x) for x in g_[:, 1]], per_class_last=[float(x) for x in s_[-1, 1:17]])
    full = dict(frame_curve={nm: dict(stream=stats(c_stream[b]), single=stats(c_single[b]) if do_single else None) for b, nm in enumerate(BIN_NAMES)},
                stream_all=stats(sum(c_stream)), single_all=stats(sum(c_single)) if do_single else None)
    if do_blackout:
        bo = dict(starts=list(STARTS), blackouts=nbo, seconds_per_step=0.5, modes=list(bo_modes))
        for H in HORIZONS:
            bo[f"{H // 2}s"] = {k: stats(sum(c_bo[k][:H])) for k in c_bo}
        bo["per_step"] = {k: [dict(miou=stats(c_bo[k][t])["miou"], miou_dyn=stats(c_bo[k][t])["miou_dyn"], iou_geo=stats(c_bo[k][t])["iou_geo"]) for t in range(NB)] for k in c_bo}
        full["blackout"] = bo
    res["full"] = full; res["seconds"] = time.time() - t0
    return res

def summarize(res):
    """few readable lines for the log"""
    f = lambda x: "  n/a" if x is None else f"{100 * x:5.1f}"
    L = [f"  (a) stream mIoU {100 * res['mIoU'][-1]:.2f} IoU {100 * res['IoU'][-1]:.2f} over {res['frames']} frames / {res['scenes']} scenes ({res['seconds']:.0f}s)"]
    L.append("  (b/c) frame idx : " + " | ".join(f"{k:>5}" for k in BIN_NAMES))
    fc = res["full"]["frame_curve"]
    for tag, key in (("stream mIoU", "stream"), ("single mIoU", "single")):
        L.append(f"        {tag}: " + " | ".join(f(fc[k][key]["miou"] if fc[k][key] else None) for k in BIN_NAMES))
    if "blackout" in res["full"]:
        b = res["full"]["blackout"]
        for hz in ("1s", "2s", "3s"):
            L.append(f"  (d) blackout {hz}  [all mIoU / moving mIoU]  " + "  ".join(f"{k} {f(b[hz][k]['miou'])}/{f(b[hz][k]['miou_dyn'])}" for k in [k for k in b[hz] if k not in ("warp", "frozen", "ctrl")] + ["warp", "frozen", "ctrl"]))
    return L

if __name__ == "__main__":      # standalone: python stream_eval_lib.py CONFIG CKPT [--scenes N] [--out file.json]   (cwd = GaussianWorld repo, same env as run_stream)
    import argparse, json, pickle
    p = argparse.ArgumentParser(); p.add_argument("config"); p.add_argument("ckpt"); p.add_argument("--scenes", type=int, default=2); p.add_argument("--cache", default="/content/cache")
    p.add_argument("--scale", type=float, default=0.5); p.add_argument("--work", default="/content/work/evaltmp"); p.add_argument("--out", default=""); p.add_argument("--gpu-frac", type=float, default=0.0)
    p.add_argument("--modes", default="memory,zero_feat"); p.add_argument("--no-single", action="store_true"); p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    if a.gpu_frac: torch.cuda.set_per_process_memory_fraction(a.gpu_frac)
    from mmengine import Config
    import front_lib
    from model import build_model
    from dataset import OPENOCC_DATASET, OPENOCC_DATAWRAPPER, custom_collate_fn
    from utils.iou_eval import IOUEvalBatch
    from torch.utils.data import DataLoader
    torch.backends.cudnn.benchmark = True
    cfg = Config.fromfile(a.config); os.makedirs(a.work, exist_ok=True); front_lib.install_cache(a.cache, a.scale)
    model = build_model(cfg.model); c = torch.load(a.ckpt, map_location="cpu"); sd = c.get("model", c.get("state_dict", c)); sd = {k.replace("module.", "", 1): v for k, v in sd.items()}
    msd = model.state_dict(); print("load", model.load_state_dict({k: v for k, v in sd.items() if k in msd and msd[k].shape == v.shape}, strict=False), "step", c.get("step"))
    model = model.cuda().eval()
    d = pickle.load(open(cfg.val_dataset_config.imageset, "rb")); d["infos"] = {k: d["infos"][k] for k in sorted(d["infos"])[:a.scenes]}; pickle.dump(d, open(a.work + "/val_sub.pkl", "wb"))
    vdc = dict(cfg.val_dataset_config); vdc["imageset"] = a.work + "/val_sub.pkl"
    w = OPENOCC_DATAWRAPPER.build(cfg.val_wrapper_config, default_args={'in_dataset': OPENOCC_DATASET.build(vdc)})
    vl = DataLoader(w, batch_size=1, shuffle=False, num_workers=a.workers, collate_fn=custom_collate_fn)
    r = full_eval(model, vl, IOUEvalBatch, do_single=not a.no_single, bo_modes=tuple(a.modes.split(",")))
    print("\n".join(summarize(r)))
    if a.out: json.dump(r, open(a.out, "w"))
