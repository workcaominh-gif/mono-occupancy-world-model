"""Moving-object diagnostic for the occupancy forecaster. For val windows, GT-input and camera-input mode, +1/+2/+3 s, full grid and front wedge, it stores the 18x18 confusion
matrix (rows GT 1..17, cols pred 1..17; gt==0 ignored) of: model, copy_last, plan_warp, vae_recon.  From a confusion matrix: per-class IoU, dynamic-class mean ("moving mIoU"),
and predicted vs GT voxel counts (col sum vs row sum).  DYN = bicycle, bus, car, construction_vehicle, motorcycle, pedestrian, trailer, truck (labels 2,3,4,5,6,7,9,10).
  python obj_measure.py --gt_ckpt forecast/best.pt --cam_ckpt forecast_cam/best.pt --n 400 --frac 0.15 --out obj_measure.json"""
import os, sys, json, argparse, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wm_eval_lib import Conf, plan_warp, wedge_mask
from forecast_model import Forecaster, prepare
from forecast_data import WinData, normalise
from forecast_eval import KS, argmax_cls
from forecast_cache import load_vae

DYN = (2, 3, 4, 5, 6, 7, 9, 10)          # SurroundOcc/Occ3D 16-class ids (1 = barrier ... 10 = truck); traffic_cone / barrier are static-ish and excluded
NAMES = {1: "barrier", 2: "bicycle", 3: "bus", 4: "car", 5: "construction_vehicle", 6: "motorcycle", 7: "pedestrian", 8: "traffic_cone", 9: "trailer", 10: "truck"}

def scores(m):
    """overall mIoU (classes 1..16 present in GT), geometric IoU and moving mIoU from a confusion matrix"""
    m = np.asarray(m, np.float64); tp = np.diag(m); iou = tp / np.maximum(m.sum(0) + m.sum(1) - tp, 1); pres = m[1:17].sum(1) > 0
    occ = m[1:17].sum(); tpo = m[1:17, 1:17].sum(); iou_o = tpo / max(occ + m[:, 1:17].sum() - tpo, 1)
    return dict(miou=100 * float(iou[1:17][pres].mean()), iou=100 * float(iou_o), moving=summarize(m)["moving_mIoU"])

def summarize(m, dyn=DYN):
    """m (18,18) confusion (rows gt, cols pred) -> per-class IoU / gt count / pred count for dyn classes, moving mIoU, binary dyn IoU"""
    m = np.asarray(m, np.float64); tp = np.diag(m); iou = tp / np.maximum(m.sum(0) + m.sum(1) - tp, 1)
    out = {NAMES[c]: dict(iou=100 * iou[c], gt=m[c].sum(), pred=m[:, c].sum()) for c in dyn}
    present = [c for c in dyn if m[c].sum() > 0]
    out["moving_mIoU"] = 100 * float(np.mean([iou[c] for c in present])); d = list(dyn)
    inter = m[np.ix_(d, d)].sum(); out["dyn_binary_IoU"] = 100 * inter / max(m[d].sum() + m[:, d].sum() - inter, 1)
    out["dyn_gt"] = m[d].sum(); out["dyn_pred"] = m[:, d].sum()
    return out

@torch.no_grad()
def run(mode, ck_path, ds, dev, vae, stats, n, bs, with_recon, model=None, only_model=False):
    mean, std = stats[0].to(dev), stats[1].to(dev)
    if model is None: ck = torch.load(ck_path, map_location="cpu"); model = Forecaster(**ck["cfg"]).to(dev).eval(); model.load_state_dict(ck["model"])
    was = model.training; model.eval()
    names = ["model"] if only_model else ["model", "copy_last", "plan_warp"] + (["vae_recon"] if with_recon else []); W = wedge_mask(dev)
    acc = {nm: {k: {"full": Conf(dev), "wedge": Conf(dev)} for k in KS} for nm in names}
    sel = np.linspace(0, len(ds) - 1, n).astype(int)
    for i0 in range(0, len(sel), bs):
        items = [ds.get(int(j), all_labels=True) for j in sel[i0:i0 + bs]]
        lat = torch.stack([x["lat"] for x in items]).to(dev).float(); P = torch.stack([x["P"] for x in items]).to(dev); lab = torch.stack([x["lab"] for x in items]).to(dev)
        last = torch.stack([x["lab_cam"] for x in items]).to(dev) if mode == "cam" else lab[:, 0]
        latn = normalise(lat, mean, std)
        with torch.autocast("cuda", dtype=torch.bfloat16): hist_w, base, pf = prepare(latn, P); pred = model(hist_w, base, pf)
        for kk in KS:
            gt = lab[:, kk]; res = {}
            def dec(z):
                with torch.autocast("cuda", dtype=torch.bfloat16): return argmax_cls(vae.decode((z * std[None, :, None, None] + mean[None, :, None, None]).float()))
            res["model"] = dec(pred[:, kk - 1].float())
            if not only_model: res["copy_last"] = last; res["plan_warp"] = torch.stack([plan_warp(last[b], P[b, 3].cpu().numpy(), P[b, 3 + kk].cpu().numpy(), dev) for b in range(len(items))])
            if with_recon and not only_model: res["vae_recon"] = dec(latn[:, 3 + kk])
            for nm in names: acc[nm][kk]["full"].add(res[nm], gt); acc[nm][kk]["wedge"].add(res[nm], gt, W.expand_as(gt))
        if (i0 // bs) % 20 == 0: print(mode, i0, len(sel), flush=True)
    model.train(was)
    return {nm: {f"+{k * 0.5:g}s": {r: acc[nm][k][r].m.cpu().tolist() for r in ("full", "wedge")} for k in KS} for nm in names}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); R = "work/runs/wm_occ"
    ap.add_argument("--gt_ckpt", default=f"{R}/forecast/best.pt"); ap.add_argument("--cam_ckpt", default=f"{R}/forecast_cam/best.pt"); ap.add_argument("--vae", default=f"{R}/forecast/vae_used.pt")
    ap.add_argument("--data", default="/dev/shm/wm_latents"); ap.add_argument("--cam", default="/dev/shm/wm_latents_cam"); ap.add_argument("--n", type=int, default=400); ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--frac", type=float, default=0.0); ap.add_argument("--gpu", type=int, default=0); ap.add_argument("--out", default="/content/jobs/obj_measure.json"); ap.add_argument("--modes", default="gt,cam")
    a = ap.parse_args(); torch.cuda.set_device(a.gpu); dev = torch.device("cuda", a.gpu)
    if a.frac: torch.cuda.set_per_process_memory_fraction(a.frac, a.gpu)
    vae = load_vae(a.vae, dev=dev); st = torch.load(f"{a.data}/lat_stats.pt"); out = {}
    from forecast_cam import WinDataCam
    for mode in a.modes.split(","):
        ds = WinData(a.data, "val") if mode == "gt" else WinDataCam(a.data, a.cam, "val")
        out[mode] = run(mode, a.gt_ckpt if mode == "gt" else a.cam_ckpt, ds, dev, vae, (st["mean"], st["std"]), a.n, a.bs, with_recon=(mode == "gt"))
        json.dump(out, open(a.out, "w"))
    print("saved", a.out)
