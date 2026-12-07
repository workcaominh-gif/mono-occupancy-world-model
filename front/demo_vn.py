#!/usr/bin/env python3
"""Stage-A front-camera occupancy demo on a NON-nuScenes video (Vietnamese dashcam / phone). NO ground truth.

Calibration trick: the model needs nuScenes CAM_FRONT geometry. For each frame we warp the video (affine = scale + shift) so that the pinhole
camera it implies has the nuScenes CAM_FRONT intrinsics (fx,fy,cx,cy of a representative val sample) and the video's horizon row lands on the
nuScenes horizon row. Then we use that sample's lidar2img unchanged (installed with the same cv2 0.5 resize + diag(.5,.5,1,1) path as training).
Assumptions are per video: --hfov (horizontal FOV of the source, deg), --horizon (horizon row as a fraction of source height), --t0/--secs.
usage (box): demo_vn.py --video V --ckpt C --config config_front_cached.py --name vn-q1 --hfov 71.6 --horizon 0.55 --t0 120 --secs 75 --out DIR
"""
import argparse, json, os, sys, time
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
FRONT = "/content/wm0/front"
for _p in ("/content/wm0", FRONT):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import demo_v00 as dm
from demo_v00 import txt, BG, GRID, EMPTY
import demo_front as df

W, H = 1920, 1080
NOTE = "NO GROUND TRUTH - nuScenes-trained model on Vietnamese video, approximate calibration"
_VR = None


def _winit(size):
    global _VR
    os.nice(5); cv2.setNumThreads(1)
    _VR = dm.VoxelRenderer(size=size)


def _render(job):
    d, f, meta = job["dir"], job["f"], job["meta"]
    pred = np.load(os.path.join(d, "pred.npy"), mmap_mode="r"); cam = np.load(os.path.join(d, "cam.npy"), mmap_mode="r")
    orig = np.load(os.path.join(d, "orig.npy"), mmap_mode="r"); mask = np.load(os.path.join(d, "mask.npy"))
    pdisp = df.lidar_to_disp(np.where(mask, np.asarray(pred[f]), EMPTY).astype(np.uint8)); mdisp = df.lidar_to_disp(mask)
    out = np.empty((H, W, 3), np.uint8); out[:] = BG
    # title bar
    cv2.rectangle(out, (0, 0), (W, 64), (60, 52, 48), -1)
    txt(out, "Our occupancy model (Stage A, front camera only, trained on nuScenes) on: %s" % meta["title"], 14, 28, 0.72, (255, 255, 255), 1)
    txt(out, NOTE, 14, 54, 0.62, (80, 200, 255), 1)
    txt(out, "t = %5.1f s" % (meta["t0"] + f / 12.0), W - 190, 40, 0.7, (255, 255, 255), 1)
    # row 1: model-input camera | 3D voxels
    cim = cv2.resize(np.asarray(cam[f]), (960, 540), interpolation=cv2.INTER_AREA)
    cv2.rectangle(cim, (0, 0), (960, 30), (20, 18, 16), -1)
    txt(cim, "MODEL INPUT: cropped/warped to nuScenes CAM_FRONT geometry (approx.)", 8, 21, 0.55)
    out[64:604, 0:960] = cim
    v3 = _VR.render(pdisp)
    p3 = np.empty((540, 960, 3), np.uint8); p3[:] = BG
    hh = min(v3.shape[0], 510); x0 = (960 - v3.shape[1]) // 2
    p3[30:30 + hh, x0:x0 + v3.shape[1]] = v3[:hh]
    cv2.rectangle(p3, (0, 0), (960, 30), (60, 52, 48), -1)
    txt(p3, "OUR MODEL: 3-D occupancy voxels, chase view (front wedge only)", 8, 21, 0.55, (150, 255, 150))
    out[64:604, 960:1920] = p3
    # row 2: original frame | top-down map + notes
    og = cv2.resize(np.asarray(orig[f]), (836, 470), interpolation=cv2.INTER_AREA)
    cv2.rectangle(og, (0, 0), (836, 26), (20, 18, 16), -1)
    txt(og, "ORIGINAL VIDEO (full frame; model sees the centre crop)", 8, 19, 0.5)
    cx0, cy0, cx1, cy1 = meta["crop_box"]
    cv2.rectangle(og, (int(cx0 * 836), int(cy0 * 470)), (int(cx1 * 836), int(cy1 * 470)), (0, 255, 255), 2)
    out[610:1080, 0:836] = og
    size = 446
    bev = dm.bev_compare(pdisp, pdisp, size)
    df.wedge_outline(bev, mdisp, size)
    pb = np.empty((470, 1084, 3), np.uint8); pb[:] = BG
    pb[22:22 + size, 4:4 + size] = bev
    cv2.rectangle(pb, (0, 0), (1084, 20), (60, 52, 48), -1)
    txt(pb, "TOP-DOWN OCCUPANCY MAP (prediction only; rings 10 m, white box = ego, forward = up)", 8, 15, 0.46, (255, 255, 255))
    y = 40; x = 470
    for s in meta["notes"]:
        txt(pb, s, x, y, 0.5, (225, 225, 225)); y += 22
    out[610:1080, 836:1920] = pb
    return out.tobytes()


def warp_frames(frames, hfov, horizon, K, v_h, crop_sx=None):
    """Affine warp every frame to 1600x900 with nuScenes CAM_FRONT intrinsics K (fx,fy,cx,cy) and horizon row v_h (nuScenes full-res rows)."""
    h, w = frames[0].shape[:2]
    fv = (w / 2) / np.tan(np.radians(hfov) / 2)
    s = K[0] / fv
    cxs, cys = w / 2.0, horizon * h - (v_h - K[3]) / s      # source point that maps to the nuScenes principal point
    M = np.array([[s, 0, K[2] - s * cxs], [0, s, K[3] - s * cys]], np.float64)
    # source-frame footprint of the 1600x900 crop, in fractions (for the overlay box)
    x0, x1 = (0 - M[0, 2]) / s / w, (1600 - M[0, 2]) / s / w
    y0, y1 = (0 - M[1, 2]) / s / h, (900 - M[1, 2]) / s / h
    out = [cv2.warpAffine(f, M, (1600, 900), flags=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE) for f in frames]
    return out, dict(scale=float(s), fv_px=float(fv), crop_box=[float(max(x0, 0)), float(max(y0, 0)), float(min(x1, 1)), float(min(y1, 1))],
                     crop_px=[float(1600 / s), float(900 / s)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True); ap.add_argument("--ckpt", required=True); ap.add_argument("--config", default=os.path.join(FRONT, "config_front_cached.py"))
    ap.add_argument("--name", required=True); ap.add_argument("--title", required=True)
    ap.add_argument("--hfov", type=float, required=True); ap.add_argument("--horizon", type=float, required=True)
    ap.add_argument("--t0", type=float, default=0); ap.add_argument("--tshow", type=float, default=None); ap.add_argument("--secs", type=float, default=75)
    ap.add_argument("--out", default="/content/vn_demo/out"); ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--gpu-frac", type=float, default=0.3); ap.add_argument("--note", action="append", default=[])
    ap.add_argument("--repo", default="/content/gw_work/GaussianWorld")
    a = ap.parse_args()
    out = os.path.join(a.out, a.name); os.makedirs(out, exist_ok=True)
    import multiprocessing as mp
    rpool = mp.get_context("fork").Pool(max(1, min(a.workers, 8)), initializer=_winit, initargs=((960, 510),))
    import torch
    torch.set_num_threads(3); cv2.setNumThreads(3)
    torch.cuda.set_per_process_memory_fraction(a.gpu_frac)
    cfg, model, step = df.build_model(a.repo, os.path.abspath(a.config), a.ckpt)
    nominal = np.load(cfg.model.lifter.mask_path).astype(bool)
    from dataset import OPENOCC_DATASET, OPENOCC_DATAWRAPPER
    dcfg = dict(cfg.val_dataset_config); dcfg["num_frames"] = 1; dcfg["scene_name"] = None
    ds = OPENOCC_DATASET.build(dcfg)
    import fps12 as f12
    f12.install_onthefly(0.5)
    scene = sorted(ds.nusc_infos.keys())[0]; info = ds.nusc_infos[scene][len(ds.nusc_infos[scene]) // 2]
    di = ds.get_data_info(info)                                        # lidar2img already x diag(.5,.5,1,1)
    S2 = np.diag([2., 2., 1., 1.]); l2i = (S2 @ np.asarray(di["lidar2img"][0])).astype(np.float64)   # full-res 1600x900 matrix
    Kn = np.asarray(info["cams"]["CAM_FRONT"]["cam_intrinsic"])
    K = (Kn[0, 0], Kn[1, 1], Kn[0, 2], Kn[1, 2])
    pv = l2i @ np.array([0.0, 1e5, 0.0, 1.0]); v_h = pv[1] / pv[2]
    print("repr sample %s %s K=%s horizon row (1600x900) %.1f, HFOV %.1f deg" % (scene, info["token"], np.round(K, 1), v_h, 2 * np.degrees(np.arctan(800 / K[0]))), flush=True)
    # decode the segment at 12 fps
    import subprocess
    pr = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=p=0", a.video]).decode().strip().split(",")
    vw_, vh_ = int(pr[0]), int(pr[1]); fps = 30.0
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(a.t0), "-t", str(a.secs), "-i", a.video, "-vf", "fps=12", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
                         stdout=subprocess.PIPE, check=True).stdout
    arr = np.frombuffer(raw, np.uint8).reshape(-1, vh_, vw_, 3)
    src = [arr[i].copy() for i in range(len(arr))]
    if not src: raise SystemExit("no frames decoded")
    N = len(src); print("decoded %d frames (src fps %.1f)" % (N, fps), flush=True)
    wf, geo = warp_frames(src, a.hfov, a.horizon, K, v_h)
    print("warp:", geo, flush=True)
    work = os.path.join(out, "work"); os.makedirs(work, exist_ok=True)
    pred_mm = np.lib.format.open_memmap(os.path.join(work, "pred.npy"), "w+", np.uint8, (N,) + GRID)
    cam_mm = np.lib.format.open_memmap(os.path.join(work, "cam.npy"), "w+", np.uint8, (N, 900 // 2 + 0, 1600 // 2, 3))
    orig_mm = np.lib.format.open_memmap(os.path.join(work, "orig.npy"), "w+", np.uint8, (N, 360, 640, 3))
    np.save(os.path.join(work, "mask.npy"), nominal)

    class VN:
        def __len__(s): return N
        def __getitem__(s, j):
            im = cv2.resize(wf[j], (800, 450), interpolation=cv2.INTER_LINEAR).astype(np.float32)[None, None]
            return im, {"scene_name": scene, "lidar2img": [di["lidar2img"]], "lidar2global": [di["lidar2global"]]}, np.zeros((1, 200, 200, 16), np.int64)
    wrapper = OPENOCC_DATAWRAPPER.build(cfg.val_wrapper_config, default_args={"in_dataset": VN()})
    dummy = torch.full((1, 1) + GRID, EMPTY, dtype=torch.long).cuda()
    t0 = time.time()
    for j in range(N):
        imgs, mts, _ = wrapper[j]
        imgs = df.unwrap(imgs) if isinstance(imgs, (list, tuple)) else imgs
        imgs = torch.as_tensor(np.asarray(imgs))
        while imgs.dim() > 4: imgs = imgs[0]
        md = mts if isinstance(mts, dict) else df.unwrap(mts)
        mask = np.asarray(md["front_mask"]).astype(bool) if "front_mask" in md else nominal
        md["front_mask"] = mask
        with torch.no_grad():
            o = model(imgs=imgs[None].cuda(), metas=[md], label=dummy, test_mode=True)
        p = o["ce_input"].argmax(dim=1)[-1].cpu().numpy().astype(np.uint8)
        pred_mm[j] = np.where(mask, p, EMPTY).astype(np.uint8)
        cam_mm[j] = cv2.resize(wf[j], (800, 450), interpolation=cv2.INTER_AREA)
        orig_mm[j] = cv2.resize(src[j], (640, 360), interpolation=cv2.INTER_AREA)
        if j % 60 == 0: print("infer %d/%d %.0fs" % (j, N, time.time() - t0), flush=True)
    pred_mm.flush(); cam_mm.flush(); orig_mm.flush()
    inf_s = time.time() - t0
    del model; torch.cuda.empty_cache()
    notes = ["Assumed source HFOV %.0f deg, horizon at %.0f%% of height," % (a.hfov, a.horizon * 100),
             "crop scaled x%.2f to nuScenes CAM_FRONT (fx %.0f, ~64 deg)." % (geo["scale"], K[0]),
             "Camera height/pitch of nuScenes assumed (1.5 m, level)."] + a.note + [
             "Colours: car blue, truck purple, bus yellow, motorcycle", "dark yellow, pedestrian red, bicycle pink, road magenta,", "sidewalk dark purple, vegetation green, building white.",
             "Checkpoint: %s (step %s)" % (os.path.basename(os.path.dirname(os.path.dirname(a.ckpt))) + "/best.pth", step)]
    meta = dict(title=a.title, t0=a.t0 if a.tshow is None else a.tshow, crop_box=geo["crop_box"], notes=notes)
    mp4 = os.path.join(out, "%s_12fps.mp4" % a.name); vw = dm.VideoWriter(mp4, fps=12)
    jobs = [dict(dir=work, f=j, meta=meta) for j in range(N)]
    t1 = time.time()
    for j, buf in enumerate(rpool.imap(_render, jobs, chunksize=6)):
        vw.p.stdin.write(buf); vw.n += 1
        if j in (N // 3, 2 * N // 3):
            cv2.imwrite(os.path.join(out, "%s_still%d.png" % (a.name, j)), np.frombuffer(buf, np.uint8).reshape(H, W, 3))
    vw.close()
    crf, mb = dm.phone_copy(mp4, os.path.join(out, "%s_12fps_phone.mp4" % a.name))
    json.dump(dict(args=vars(a), step=step, K=list(K), nuscenes_horizon_row=float(v_h), warp=geo, frames=N, infer_s=inf_s, render_s=time.time() - t1,
                   repr_sample=info["token"], phone_mb=mb), open(os.path.join(out, "%s_meta.json" % a.name), "w"), indent=1)
    print("done %s: %d frames infer %.0fs render %.0fs phone %.1f MB" % (a.name, N, inf_s, time.time() - t1, mb), flush=True)


if __name__ == "__main__":
    main()
