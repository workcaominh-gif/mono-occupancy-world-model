#!/usr/bin/env python3
"""12 fps demo video for Stage B-fuse = FROZEN Stage A (single frame) + a small LEARNED temporal fusion layer (fuse_lib.FuseNet) with carried memory.
Per CAM_FRONT frame (12 Hz, nuScenes-mini val scenes, same scenes/renderer/naming as demo_front.py's Stage B demos):
  1. Stage A runs on that frame alone -> logits L_t (this is the LEFT 3D view, "each frame on its own");
  2. FuseNet fuses L_t with the ego-warped previous fused logits, exactly as fuse_lib.stream_eval / eval_fuse.py do -> F_t (the RIGHT 3D view).
Layout 1920x1080: top-left camera | top-right numbers (mIoU now + running mean for both, label changes on static voxels per frame for both, two charts, caption)
| bottom: ground truth, Stage A, Fused (3D voxel views from demo_v00's VoxelRenderer). No camera blackout. Truth and mIoU exist at the 2 Hz keyframes only;
"label changes on static voxels" is computed on EVERY frame: ego-warp the previous prediction into this frame, over voxels both frames see (front wedge) where
neither prediction is a moving-object class and at least one is occupied, count voxels whose label differs (no ground truth needed).
usage: demo_fuse.py --fuse-ckpt PATH --tag stageB-fuse1-img38000 [--stagea-ckpt ..] (see demo_fuse.sh; needs the box env)"""
import argparse, datetime, json, math, os, shutil, sys, time
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.dirname(HERE), HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import demo_v00 as dm
from demo_v00 import txt, wrap, BG, GRID, EMPTY
import demo_front as DF
from demo_front import W, H, TITLE_H, CAM_W, CAM_H, BOT, PAN_W, PAN_H, LAB_H, panel, cam_view, lidar_to_disp, unwrap

C_A, C_F = (0, 165, 255), (80, 230, 90)          # BGR: Stage A orange, Fused green
CAPTION = "Left: Stage A, each frame on its own. Right: Stage A + learned memory; the map should flicker less and stay more accurate."
MODEL_NAME = "Stage A (frozen, front camera, ResNet-50) + learned temporal fusion"

_VR = None
_GTC = {}


def _winit(vsize):
    global _VR
    os.nice(5); cv2.setNumThreads(1)
    _VR = dm.VoxelRenderer(size=vsize)


def line_chart(f, x, y, w, h, series, k, n, ymax, xlab, ticks, fmt="%.2f"):
    """series: list of (array, colour, thickness); draws values [0..k] (NaN = gap)."""
    cv2.rectangle(f, (x, y), (x + w, y + h), (50, 44, 40), -1)
    sx = lambda i: int(x + 44 + (w - 56) * i / max(n - 1, 1))
    sy = lambda v: int(y + h - 22 - (h - 34) * min(v, ymax) / ymax)
    for g in np.linspace(0, ymax, 4):
        cv2.line(f, (x + 44, sy(g)), (x + w - 10, sy(g)), (80, 74, 70), 1)
        txt(f, fmt % g, x + 3, sy(g) + 4, 0.36, (190, 190, 190))
    for arr, col, th in series:
        idx = [i for i in range(min(k + 1, len(arr))) if arr[i] == arr[i]]
        segs, cur = [], []
        for j, i in enumerate(idx):
            if cur and idx[j - 1] != i - 1: segs.append(cur); cur = []
            cur.append((sx(i), sy(arr[i])))
        if cur: segs.append(cur)
        for sg in segs:
            if len(sg) >= 2: cv2.polylines(f, [np.array(sg, np.int32)], False, col, th, cv2.LINE_AA)
            elif len(sg) == 1: cv2.circle(f, sg[0], 2, col, -1)
    cv2.line(f, (sx(k), y + 4), (sx(k), y + h - 22), (255, 255, 255), 1)
    txt(f, xlab, x + w // 2 - 30, y + h - 4, 0.38, (190, 190, 190))
    for i, lab in ticks:
        txt(f, lab, sx(i) - 4, y + h - 9, 0.34, (170, 170, 170))


def compose(base, job, S, ctx, meta):
    """S = per-scene series dict (arrays). job: f (frame idx), kc (last keyframe idx), tsec."""
    f_, kc = job["f"], job["kc"]
    f = np.empty((H, W, 3), np.uint8); f[:] = BG
    cv2.rectangle(f, (0, 0), (W, TITLE_H), (70, 56, 40), -1)
    txt(f, "Stage B-fuse: frozen Stage A + a learned memory layer (front camera only)", 14, 28, 0.8, (255, 255, 255), 2)
    txt(f, "%s  |  nuScenes val  |  scene %d/%d: %s" % (ctx["tag"], ctx["si"] + 1, ctx["ns"], meta["name"]), 14, 49, 0.48, (220, 220, 220))
    txt(f, "t = %5.1f s" % job["tsec"], W - 170, 36, 0.8, (255, 255, 255), 2)
    f[TITLE_H:TITLE_H + CAM_H, 0:CAM_W] = base["cam"]
    for i, key in enumerate(("p_gt", "p_a", "p_f")):
        f[BOT:BOT + PAN_H, i * PAN_W:(i + 1) * PAN_W] = base[key]
        if i: cv2.line(f, (i * PAN_W, BOT), (i * PAN_W, H), (90, 84, 80), 2)
    x0, pw = CAM_W + 16, W - CAM_W - 32
    y = TITLE_H + 22
    txt(f, "MODEL: " + MODEL_NAME, x0, y, 0.56, (120, 220, 255), 1); y += 21
    txt(f, "fusion checkpoint %s  |  step %s  |  Stage A step %s" % (ctx["fuse_name"], ctx["step"], ctx["stagea_step"]), x0, y, 0.46, (230, 230, 230), 1); y += 19
    txt(f, "SCENE: " + meta["why"], x0, y, 0.44, (200, 200, 200), 1); y += 24
    fm = lambda v: "%.3f" % v if v == v else " -- "
    mA, mF = S["mA"], S["mF"]
    rA = float(np.nanmean(mA[:kc + 1])) if kc >= 0 else float("nan"); rF = float(np.nanmean(mF[:kc + 1])) if kc >= 0 else float("nan")
    txt(f, "mIoU", x0, y + 16, 0.85, (255, 255, 255), 2); txt(f, "Stage A %s" % fm(mA[kc]), x0 + 110, y + 16, 0.85, C_A, 2); txt(f, "Fused %s" % fm(mF[kc]), x0 + 440, y + 16, 0.85, C_F, 2)
    txt(f, "last keyframe (2 Hz)", x0 + 700, y + 16, 0.42, (190, 190, 190)); y += 30
    txt(f, "running mean over keyframes so far:  Stage A %s   Fused %s   (%s)" % (fm(rA), fm(rF), ("%+.3f" % (rF - rA)) if rA == rA else "--"), x0, y + 4, 0.48, (255, 255, 255)); y += 18
    txt(f, "mIoU = mean over 16 classes, scored only inside the front wedge.", x0, y + 4, 0.36, (170, 170, 170)); y += 24
    # jitter counters
    def jt(arrc, arrd, s):
        c, d = arrc[f_], arrd[f_]
        return ("%5d  (%.1f%%)" % (c, 100.0 * c / d) if d == d and d > 0 else "  --") if c == c else "  --"
    txt(f, "LABEL CHANGES ON STATIC VOXELS vs the previous frame (fewer = steadier):", x0, y, 0.48, (255, 255, 255), 1); y += 22
    txt(f, "this frame:  Stage A " + jt(S["cA"], S["dA"], 0), x0, y, 0.5, C_A, 1); txt(f, "Fused " + jt(S["cF"], S["dF"], 0), x0 + 440, y, 0.5, C_F, 1); y += 20
    rcA = np.nanmean(S["cA"][1:f_ + 1]) if f_ >= 1 else float("nan"); rcF = np.nanmean(S["cF"][1:f_ + 1]) if f_ >= 1 else float("nan")
    txt(f, "average so far: Stage A %s" % (("%5.0f" % rcA) if rcA == rcA else " --"), x0, y, 0.5, C_A, 1); txt(f, "Fused %s voxels per frame" % (("%5.0f" % rcF) if rcF == rcF else " --"), x0 + 440, y, 0.5, C_F, 1); y += 14
    nk, N = ctx["nk"][ctx["si"]], len(S["cA"])
    ch1 = 118
    ymax = max(0.3, math.ceil(max(np.nanmax(mA), np.nanmax(mF), 0.1) * 20) / 20.0)
    line_chart(f, x0, y, pw, ch1, [(mA, C_A, 2), (mF, C_F, 3)], kc, nk, ymax, "keyframe (2 Hz) - mIoU per keyframe", [(i, "%d" % (i // 2)) for i in range(0, nk, 4)])
    y += ch1 + 6
    ymax2 = max(50.0, math.ceil(max(np.nanmax(S["cA"]), np.nanmax(S["cF"])) / 100.0) * 100.0)
    ch2 = 112
    line_chart(f, x0, y, pw, ch2, [(S["cA"], C_A, 1), (S["cF"], C_F, 2)], f_, N, ymax2, "frame (12 Hz) - label changes on static voxels", [(i, "%d" % (i // 12)) for i in range(0, N, 24)], fmt="%.0f")
    y += ch2 + 8
    lx = x0
    for col, s in ((C_A, "Stage A (single frame)"), (C_F, "Fused (memory)")):
        cv2.line(f, (lx, y - 4), (lx + 18, y - 4), col, 3); txt(f, s, lx + 22, y, 0.42, (230, 230, 230)); lx += 40 + cv2.getTextSize(s, dm.FONT, 0.42, 1)[0][0] + 10
    y += 8
    wrap(f, CAPTION, x0, y + 14, pw, 0.5, (240, 240, 240), 20)
    txt(f, "Real time, 12 fps: the model runs on every camera frame. Truth and mIoU exist only at keyframes (2 Hz). Causal.", x0, BOT - 8, 0.36, (150, 150, 150))
    return f


def _render_frame(job):
    d, j, kc = job["dir"], job["f"], job["kc"]
    pa = np.load(os.path.join(d, "predA.npy"), mmap_mode="r"); pf = np.load(os.path.join(d, "predF.npy"), mmap_mode="r"); cam = np.load(os.path.join(d, "cam.npy"), mmap_mode="r")
    mask = np.load(os.path.join(d, "mask.npy"))
    key = (d, kc)
    if key not in _GTC:
        _GTC.clear()
        gt = np.load(os.path.join(d, "gt_%03d.npy" % kc))
        _GTC[key] = panel(_VR.render(lidar_to_disp(np.where(mask, gt, EMPTY).astype(np.uint8))), "GROUND TRUTH (lidar labels), updates at keyframes (2 Hz)")
    ap = lambda a: lidar_to_disp(np.where(mask, np.asarray(a[j]), EMPTY).astype(np.uint8))
    base = dict(cam=cam_view(np.asarray(cam[j]), False), p_gt=_GTC[key],
                p_a=panel(_VR.render(ap(pa)), "STAGE A: each frame on its own", C_A),
                p_f=panel(_VR.render(ap(pf)), "FUSED: Stage A + learned memory", (150, 255, 150)))
    return compose(base, job, job["S"], job["ctx"], job["meta"]).tobytes()


def run_scene(stageA, net, ds, cfg, scene, a, nominal, work):
    import torch
    from concurrent.futures import ThreadPoolExecutor
    import fps12, front_lib, fuse_lib as FL
    from dataset import OPENOCC_DATAWRAPPER
    SB = FL.SB; dev = torch.device("cuda"); box = FL.get_box()
    infos = ds.nusc_infos[scene]; frames_all = fps12.build_frames(scene, infos)
    kpos = [i for i, fr in enumerate(frames_all) if fr["is_key"]]
    nk = min(a.frames, len(kpos)); frames = frames_all[kpos[0]:kpos[nk - 1] + 1]; N = len(frames); os.makedirs(work, exist_ok=True)
    wrapper = OPENOCC_DATAWRAPPER.build(cfg.val_wrapper_config, default_args={"in_dataset": fps12.Frames12(ds, frames, "A", scene)})
    mmA = np.lib.format.open_memmap(os.path.join(work, "predA.npy"), "w+", np.uint8, (N,) + GRID)
    mmF = np.lib.format.open_memmap(os.path.join(work, "predF.npy"), "w+", np.uint8, (N,) + GRID)
    cam_mm = np.lib.format.open_memmap(os.path.join(work, "cam.npy"), "w+", np.uint8, (N, CAM_H, CAM_W, 3))
    dummy = torch.full((1, 1) + GRID, EMPTY, dtype=torch.long).cuda()
    pool = ThreadPoolExecutor(2)

    def load(j):
        imgs, mts, _ = wrapper[j]
        imgs = unwrap(imgs) if isinstance(imgs, (list, tuple)) else imgs
        imgs = torch.as_tensor(np.asarray(imgs))
        while imgs.dim() > 4: imgs = imgs[0]
        return imgs[None], (mts if isinstance(mts, dict) else unwrap(mts))
    futs = {0: pool.submit(load, 0)}
    st = FL.Stream(); st_mv = SB.tabs(dev)[1]; occ = lambda x: (x > 0) & (x < 17)
    S = {k: np.full(N, np.nan) for k in ("cA", "dA", "cF", "dF")}; mA, mF = [], []
    fmeta, rows = [], []; kc = -1; ts0 = frames[0]["ts"]; t0 = time.time(); prev = None; mask0 = None
    for j in range(N):
        for jj in (j + 1, j + 2):
            if jj < N and jj not in futs: futs[jj] = pool.submit(load, jj)
        imgs, meta_d = futs.pop(j).result(); fr = frames[j]
        if fr["is_key"]: kc += 1
        di = ds.get_data_info(fr["info"]); l2g = np.asarray(di["lidar2global"])
        mask = np.asarray(meta_d["front_mask"]).astype(bool) if "front_mask" in meta_d else nominal
        if mask0 is None: np.save(os.path.join(work, "mask.npy"), mask); mask0 = mask
        mt = torch.as_tensor(mask, device=dev)
        np.random.seed(1000 + j); torch.manual_seed(1000 + j)
        with torch.no_grad():
            out = stageA(imgs=imgs.cuda(), metas=[meta_d], label=dummy, test_mode=True)
            if out.get("front_box") is not None: front_lib.uncrop(out)
            L = out["ce_input"][-1].float()
            Fb = FL.fuse_step(net, st, L, mt, l2g, box); Ff = FL.full_logits(L, Fb, box)
            pe = lambda lg: torch.where(mt, lg.argmax(0), torch.full(GRID, EMPTY, device=dev)).to(torch.uint8)
            pA, pF = pe(L), pe(Ff)
            if prev is not None:
                fi = SB.pull_idx(prev[2], l2g, dev); R = mt & SB.warp(prev[3], fi, False) & fi[1].reshape(GRID)
                for nm, P, Pp in (("A", pA, prev[0]), ("F", pF, prev[1])):
                    Pt_, Pw_ = P.long(), SB.warp(Pp, fi, EMPTY).long()
                    den = R & ~st_mv[Pt_] & ~st_mv[Pw_] & (occ(Pt_) | occ(Pw_))
                    S["c" + nm][j] = float((den & (Pt_ != Pw_)).sum()); S["d" + nm][j] = float(den.sum())
            prev = (pA, pF, l2g, mt)
        mmA[j] = pA.cpu().numpy(); mmF[j] = pF.cpu().numpy()
        cam_mm[j] = cv2.resize(cv2.imread(fr["path"]), (CAM_W, CAM_H), interpolation=cv2.INTER_AREA)
        fmeta.append(dict(f=j, kc=kc, is_key=fr["is_key"], tsec=(fr["ts"] - ts0) / 1e6))
        if fr["is_key"]:
            gt_full = dm.load_label(fr["info"]); np.save(os.path.join(work, "gt_%03d.npy" % kc), gt_full)
            gte = np.where(mask, gt_full, 0).astype(np.uint8)
            rA_, rF_ = dm.frame_metrics(mmA[j], gte), dm.frame_metrics(mmF[j], gte)
            mA.append(rA_["miou"]); mF.append(rF_["miou"])
            rows.append(dict(k=kc, frame=j, A={k: v for k, v in rA_.items()}, F={k: v for k, v in rF_.items()}))
            print("[%s] k=%2d f=%3d/%d  mIoU A %.3f  F %.3f  (%.0fs)" % (scene, kc, j, N, rA_["miou"], rF_["miou"], time.time() - t0), flush=True)
    mmA.flush(); mmF.flush(); cam_mm.flush()
    S["mA"], S["mF"] = np.array(mA), np.array(mF)
    return rows, fmeta, S, dict(nk=nk, nframes=N, infer_s=time.time() - t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="/content/gw_work/GaussianWorld"); ap.add_argument("--fuse-ckpt", required=True); ap.add_argument("--tag", required=True)
    ap.add_argument("--stagea-config", default="/content/wm0/front/config_front_cached.py")
    ap.add_argument("--stagea-ckpt", default="work/runs/front_r50_stageA/stageA/best.pth")
    ap.add_argument("--scenes", default="scene-0916,scene-0796,scene-0103"); ap.add_argument("--frames", type=int, default=32, help="keyframes (2 Hz) per scene")
    ap.add_argument("--out", default="/content/front_demo_out"); ap.add_argument("--drive-out", default="work/videos")
    ap.add_argument("--gpu-frac", type=float, default=0.2); ap.add_argument("--workers", type=int, default=6); ap.add_argument("--no-drive", action="store_true")
    a = ap.parse_args()
    assert shutil.which("ffmpeg"), "ffmpeg missing"
    import multiprocessing as mp
    rpool = mp.get_context("fork").Pool(max(1, min(a.workers, 16)), initializer=_winit, initargs=((PAN_W, PAN_H - LAB_H),))
    if not a.tag.lower().rstrip().endswith("12fps"): a.tag += "_12fps"
    import torch
    torch.set_num_threads(2); torch.backends.cudnn.benchmark = False
    torch.cuda.set_per_process_memory_fraction(a.gpu_frac)
    sys.path.insert(0, a.repo); sys.path.insert(0, HERE); os.chdir(a.repo)
    import warnings; warnings.filterwarnings("ignore")
    import front_lib, fuse_lib as FL, fps12 as f12
    from dataset import OPENOCC_DATASET
    cfg, stageA, sinfo = FL.load_frozen_stageA(a.stagea_config, a.stagea_ckpt); print("stage A", sinfo, flush=True)
    c = torch.load(a.fuse_ckpt, map_location="cpu"); C = c["net"]["inp.weight"].shape[0]
    net = FL.FuseNet(C=C).cuda().eval(); net.load_state_dict(c["net"]); step = c.get("step"); print("fuse", a.fuse_ckpt, "C", C, "step", step, "%.3fM" % (FL.nparams(net) / 1e6), flush=True)
    nominal = np.load(cfg.model.lifter.mask_path).astype(bool)
    dcfg = dict(cfg.val_dataset_config); dcfg["num_frames"] = 1; dcfg["scene_name"] = None
    ds = OPENOCC_DATASET.build(dcfg)
    f12.install_onthefly(float(os.environ.get("FRONT_SCALE", "0.5")) if list(cfg.val_wrapper_config.resize_lim) == [1.0, 1.0] else 1.0)
    allinf = ds.nusc_infos; mv = f12.mini_val_scenes(allinf); print("mini val scenes", mv, flush=True)
    ds.nusc_infos = {k: allinf[k] for k in mv}
    names = a.scenes.split(",")
    rows_sel, picks = dm.select_scenes(ds, len(names), 12, 6, 6, names)
    print("picked", [p[0]["name"] for p in picks], flush=True)
    out = os.path.join(a.out, a.tag); os.makedirs(out, exist_ok=True)
    mp4 = os.path.join(out, "demo_fuse_%s.mp4" % a.tag); vw = dm.VideoWriter(mp4, fps=12)
    fname = os.path.basename(a.fuse_ckpt)
    vw.write(dm.card(["Stage B-fuse: Stage A + learned memory", "same Stage A, fused over time"],
                     ["Frozen Stage A (front camera, ResNet-50) gives a 3D occupancy map from each frame alone. A small learned layer then mixes that map with the previous frame's map (slid along with the car) to steady and improve it. Fusion checkpoint %s, step %s." % (fname, step),
                      "Left 3D view: Stage A, each frame on its own. Right 3D view: Stage A + learned memory. Truth = lidar labels, nuScenes val scenes never trained on. Real time at 12 fps; truth and mIoU only at the 2 Hz keyframes. No camera blackout."]), 48)
    ctx0 = dict(tag=a.tag, fuse_name=fname, step=step, stagea_step=sinfo.get("step"), ns=len(picks), nk=[])
    res = dict(meta=dict(tag=a.tag, fuse_ckpt=a.fuse_ckpt, step=step, C=C, stagea_ckpt=a.stagea_ckpt, video_fps=12, keyframes=a.frames), scenes=[])
    summ = []
    for si, (r, why) in enumerate(picks):
        meta = dict(name=r["name"], why=why); work = os.path.join(out, "work_%s" % r["name"])
        rows, fmeta, S, dims = run_scene(stageA, net, ds, cfg, r["name"], a, nominal, work)
        ctx0["nk"].append(dims["nk"]); ctx = dict(ctx0, si=si)
        vw.write(dm.card(["Scene %d of %d" % (si + 1, len(picks)), meta["name"]], [meta["why"], "Stage A and the fused model both run on every camera frame (12 per second)."]), 24)
        t1 = time.time()
        jobs = [dict(dir=work, f=m["f"], kc=m["kc"], tsec=m["tsec"], S=S, ctx=ctx, meta=meta) for m in fmeta]
        for buf in rpool.imap(_render_frame, jobs, chunksize=6):
            vw.p.stdin.write(buf); vw.n += 1
        print("[%s] %d frames: inference %.0fs, render %.0fs" % (r["name"], dims["nframes"], dims["infer_s"], time.time() - t1), flush=True)
        sm = dict(scene=r["name"], mIoU_A=float(np.mean(S["mA"])), mIoU_F=float(np.mean(S["mF"])),
                  changes_A=float(np.nanmean(S["cA"])), changes_F=float(np.nanmean(S["cF"])),
                  chg_pct_A=float(np.nansum(S["cA"]) / max(np.nansum(S["dA"]), 1) * 100), chg_pct_F=float(np.nansum(S["cF"]) / max(np.nansum(S["dF"]), 1) * 100), infer_s=dims["infer_s"])
        summ.append(sm); res["scenes"].append(dict(summary=sm, keyframes=rows, frames_changes=dict(cA=S["cA"].tolist(), cF=S["cF"].tolist(), dA=S["dA"].tolist(), dF=S["dF"].tolist())))
        json.dump(dm.clean(res), open(os.path.join(out, "demo_fuse_%s_metrics.json" % a.tag), "w"), indent=1)
        shutil.rmtree(work, ignore_errors=True)
    mean = lambda k: float(np.mean([s[k] for s in summ]))
    res["aggregate"] = {k: mean(k) for k in ("mIoU_A", "mIoU_F", "changes_A", "changes_F", "chg_pct_A", "chg_pct_F")}
    g = res["aggregate"]
    lines = ["mIoU: Stage A %.3f | Fused %.3f" % (g["mIoU_A"], g["mIoU_F"]),
             "Label changes on static voxels per frame: Stage A %.0f (%.1f%%) | Fused %.0f (%.1f%%)" % (g["changes_A"], g["chg_pct_A"], g["changes_F"], g["chg_pct_F"]),
             "Checkpoint %s, step %s." % (fname, step)]
    vw.write(dm.card(["Summary over %d scenes (front wedge)" % len(picks)], lines), 60)
    vw.close()
    json.dump(dm.clean(res), open(os.path.join(out, "demo_fuse_%s_metrics.json" % a.tag), "w"), indent=1)
    crf, mb = dm.phone_copy(mp4, os.path.join(out, "demo_fuse_%s_phone.mp4" % a.tag))
    print("video %.1f MB (%d frames); phone copy crf %d %.1f MB" % (os.path.getsize(mp4) / 1e6, vw.n, crf, mb)); print("\n".join(lines))
    if not a.no_drive:
        d = a.drive_out; os.makedirs(d, exist_ok=True)
        day = (datetime.datetime.utcnow() + datetime.timedelta(hours=7)).strftime("%Y-%m-%d")
        base = "%s_v0-front-r50-%s_nuscenes-occupancy-demo" % (day, a.tag.lower().replace("_", "-"))
        for src, suf in ((mp4, ""), (os.path.join(out, "demo_fuse_%s_phone.mp4" % a.tag), "_phone")):
            shutil.copy(src, os.path.join(d, base + suf + ".mp4")); print("copied to", os.path.join(d, base + suf + ".mp4"), flush=True)


if __name__ == "__main__":
    main()
