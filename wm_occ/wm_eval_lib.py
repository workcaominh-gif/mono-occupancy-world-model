"""Evaluation helpers for the occupancy world model. Metrics follow the OccWorld/DOME protocol on the FULL 200x200x16 grid
(mIoU over classes 1..16, geometric IoU = occupied(1..16) vs empty(17); label 0 = noise ignored) AND on the front-wedge mask of this project.
Baselines: copy-last and plan-warp (pull-warp of the last GT frame by the true future pose; same maths as stageB_eval.pull_idx)."""
import os, numpy as np, torch

GRID = (200, 200, 16); PC_MIN = np.array([-50., -50., -5.]); VOX = 0.5; EMPTY = 17
MASK_PATH = os.environ.get("FRONT_MASK_NPY", "/content/front_out/front_mask.npy")   # (200,200,16) bool wedge of front_lib / run_front

_cache = {}
def wedge_mask(dev):
    if ("m", str(dev)) not in _cache: _cache[("m", str(dev))] = torch.as_tensor(np.load(MASK_PATH).astype(bool), device=dev)
    return _cache[("m", str(dev))]
def _centres(dev):
    if ("c", str(dev)) not in _cache:
        ax = [(torch.arange(n, device=dev, dtype=torch.float32) + 0.5) * VOX + float(PC_MIN[i]) for i, n in enumerate(GRID)]
        _cache[("c", str(dev))] = torch.stack(torch.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)
    return _cache[("c", str(dev))]

class Conf:
    """confusion matrix over labels 1..17 (rows gt, cols pred), voxels with gt==0 ignored; also pred 0 is mapped to empty"""
    def __init__(s, dev="cpu"): s.m = torch.zeros(18, 18, dtype=torch.long, device=dev)
    def add(s, pred, gt, mask=None):
        pred = pred.long().clone(); pred[pred == 0] = EMPTY; gt = gt.long(); v = gt != 0
        if mask is not None: v = v & mask
        s.m += torch.bincount(gt[v] * 18 + pred[v], minlength=324).reshape(18, 18)
    def result(s):
        m = s.m.double().cpu(); tp = m.diag(); iou = tp / (m.sum(0) + m.sum(1) - tp).clamp(min=1)
        miou = float(iou[1:17][m.sum(1)[1:17] > 0].mean()) * 100
        o = m[1:17].sum(0)    # unused; geometric IoU below
        gocc = m[1:17, :].sum(1).sum(); tpo = m[1:17, 1:17].sum(); pocc = m[:, 1:17].sum()
        return dict(miou=miou, iou=float(tpo / (gocc + pocc - tpo).clamp(min=1)) * 100, per_class=[float(x) * 100 for x in iou[1:17]])

class DualConf:
    """one accumulator for the full grid and one for the front wedge"""
    def __init__(s, dev="cpu"): s.full = Conf(dev); s.wedge = Conf(dev); s.dev = dev
    def add(s, pred, gt):
        s.full.add(pred, gt); s.wedge.add(pred, gt, wedge_mask(pred.device).expand_as(gt))
    def result(s):
        f, w = s.full.result(), s.wedge.result()
        return dict(full_miou=f["miou"], full_iou=f["iou"], wedge_miou=w["miou"], wedge_iou=w["iou"], per_class_full=f["per_class"])

def pull_idx(l2g_src, l2g_dst, dev):
    """for every voxel of the DST-frame grid, the flat index into the SRC-frame grid + in-range flag (src = frame being warped)"""
    T = np.linalg.inv(np.asarray(l2g_src, np.float64)) @ np.asarray(l2g_dst, np.float64)
    c = _centres(dev); R = torch.as_tensor(T[:3, :3], dtype=torch.float32, device=dev); t = torch.as_tensor(T[:3, 3], dtype=torch.float32, device=dev)
    ix = torch.floor((c @ R.T + t - torch.as_tensor(PC_MIN, device=dev, dtype=torch.float32)) / VOX).long(); g = torch.as_tensor(GRID, device=dev)
    ok = ((ix >= 0) & (ix < g)).all(1); flat = (ix[:, 0] * GRID[1] + ix[:, 1]) * GRID[2] + ix[:, 2]
    return flat.clamp(0, int(np.prod(GRID)) - 1), ok

def plan_warp(last, l2g_last, l2g_fut, dev):
    """last (200,200,16) labels in the last frame's grid -> the same scene seen from the future ego pose (empty outside the old range)"""
    flat, ok = pull_idx(l2g_last, l2g_fut, dev)
    return torch.where(ok, last.to(dev).reshape(-1)[flat], torch.full_like(last.to(dev).reshape(-1), EMPTY)).reshape(GRID)

@torch.no_grad()
def baseline_eval(scenes, horizons=(1, 2, 3, 4, 5, 6), n_hist=4, stride=4, max_scenes=None, dev="cuda"):
    """Paper protocol: 4 past keyframes (2 s) as input, targets at +0.5..+3 s (2 Hz keyframes). Windows start every `stride` frames.
    Returns {name: {horizon_k: result}} for copy-last and plan-warp. `scenes` is wm_data.OccScenes."""
    acc = {n: {k: DualConf(dev) for k in horizons} for n in ("copy_last", "plan_warp")}
    for s in range(min(len(scenes.scenes), max_scenes or 10**9)):
        F = scenes.n(s); P = scenes.poses[s]
        for t in range(n_hist - 1, F - max(horizons), stride):
            last = scenes.get(s, t)
            for k in horizons:
                gt = scenes.get(s, t + k).to(dev)
                acc["copy_last"][k].add(last.to(dev), gt)
                acc["plan_warp"][k].add(plan_warp(last, P[t], P[t + k], dev), gt)
    return {n: {k: a.result() for k, a in d.items()} for n, d in acc.items()}

if __name__ == "__main__":
    import sys, json
    from wm_data import OccScenes
    r = baseline_eval(OccScenes("val"), max_scenes=int(sys.argv[1]) if len(sys.argv) > 1 else None)
    for n, d in r.items():
        for k, v in d.items(): print(n, f"+{k*0.5:.1f}s", {a: round(b, 2) for a, b in v.items() if a != "per_class_full"})
    json.dump(r, open(os.environ.get("OUT", "/content/wm_occ/baselines.json"), "w"), indent=1)
