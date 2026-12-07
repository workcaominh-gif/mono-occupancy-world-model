#!/usr/bin/env python3
"""Demo video for OUR front-camera ResNet-50 world model (GaussianWorld design, CAM_FRONT only, scored in the front wedge).

Works for ANY checkpoint: --stage A (single frame, run_front.py latest.pth) or --stage B (streaming world model).
Reuses the renderer pieces of ../demo_v00.py (voxel chase view, BEV comparison, palette, video writer, phone copy, baselines).
Layout 1920x1080: top-left real CAM_FRONT | top-right text panel + score chart | bottom: ground truth, our model, top-down BEV.
Everything shown is causal. Keyframes are 2 Hz, the video is 10 fps (each keyframe held 5 frames).
Stage B also renders the "cameras off for 3 s" segment exactly as demo_v00 does (step_blackout imported from demo_v00), with the
slide-map-only ("warp") and frozen baselines and the cameras-on control, all scored inside the front wedge.
Stage A (no history): the model is run frame by frame on the camera only; no blackout segment.

Synthetic renderer test (no torch, no data):  python demo_front.py --synthetic OUTDIR [--stage A|B]
Real run (runtime, cwd irrelevant; see demo_front.sh): demo_front.py --repo /content/gw_work/GaussianWorld --ckpt PATH --stage A --tag NAME
"""
import argparse, json, math, os, re, shutil, sys, time
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.dirname(HERE), HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import blackout_lib                       # fair memory-only blackout (default mode="memory"; BLACKOUT_MODE=zero_feat for the old test)
import demo_v00 as dm                      # renderer pieces: VoxelRenderer, bev_compare, frame_metrics, egowarp, VideoWriter, ...
from demo_v00 import txt, wrap, center_text, BG, FONT, GRID, EMPTY

W, H = 1920, 1080
TITLE_H = 56
CAM_W, CAM_H = 960, 540
BOT = TITLE_H + CAM_H                      # 596
PAN_W, PAN_H = 640, H - BOT                # 640 x 484
LAB_H = 28
C_MODEL, C_IOU, C_CTRL, C_WARP, C_FROZEN = (80, 230, 90), (240, 200, 60), (255, 255, 255), (0, 165, 255), (150, 150, 150)
MODEL_NAME = "GaussianWorld design, ResNet-50, front camera only"
SERIES = ("model", "iou", "ctrl", "warp", "frozen")
DEFAULT_CFG = {"A": "config_front_r50.py", "B": "config_front_r50_stream.py"}


# ----------------------------------------------------------------------------- panels
def panel(img, title, color=(255, 255, 255)):
    out = np.empty((PAN_H, PAN_W, 3), np.uint8); out[:] = BG
    hh = min(img.shape[0], PAN_H - LAB_H); x0 = (PAN_W - img.shape[1]) // 2
    out[LAB_H:LAB_H + hh, x0:x0 + img.shape[1]] = img[:hh]
    cv2.rectangle(out, (0, 0), (PAN_W, LAB_H), (60, 52, 48), -1)
    txt(out, title, 8, 20, 0.56, color, 1)
    return out


def wedge_outline(img, mask, size):
    """Draw the outline of the front-frustum footprint (top-down, same flip/scale as dm.bev_compare)."""
    m2 = mask.any(2).astype(np.uint8)[::-1, ::-1]
    m2 = cv2.resize(m2, (size, size), interpolation=cv2.INTER_NEAREST)
    cs, _ = cv2.findContours(m2, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(img, cs, -1, (255, 255, 255), 2, cv2.LINE_AA)


def bev_panel(pred, gt, mask):
    size = PAN_H - LAB_H - 10                                   # 446
    img = dm.bev_compare(pred, gt, size)
    wedge_outline(img, mask, size)
    out = np.empty((PAN_H, PAN_W, 3), np.uint8); out[:] = BG
    out[LAB_H + 5:LAB_H + 5 + size, 4:4 + size] = img
    cv2.rectangle(out, (0, 0), (PAN_W, LAB_H), (60, 52, 48), -1)
    txt(out, "TOP-DOWN MAP: prediction vs truth", 8, 20, 0.56)
    items = [((60, 60, 255), "false alarm", "(model: object,", "truth: empty)"), ((255, 220, 0), "MISSED", "(truth: object,", "model: empty)"),
             ((0, 150, 255), "wrong class", "", ""), ((140, 140, 140), "agree", "(class colour)", "")]
    y = LAB_H + 14; x = 4 + size + 8
    for col, a, b, c in items:
        cv2.rectangle(out, (x, y), (x + 14, y + 14), col, -1)
        txt(out, a, x + 19, y + 11, 0.4, (230, 230, 230))
        if b: txt(out, b, x + 19, y + 26, 0.34, (200, 200, 200))
        if c: txt(out, c, x + 19, y + 39, 0.34, (200, 200, 200))
        y += 56
    cv2.line(out, (x, y + 4), (x + 14, y + 4), (255, 255, 255), 2)
    txt(out, "front wedge", x + 19, y + 8, 0.38, (230, 230, 230)); y += 24
    for s in ("only the wedge is", "scored; outside it", "labels are ignored.", "white car = ego,", "rings every 10 m"):
        txt(out, s, x, y + 6, 0.33, (190, 190, 190)); y += 15
    return out


def cam_view(front_bgr, off):
    im = cv2.resize(front_bgr, (CAM_W, CAM_H), interpolation=cv2.INTER_AREA)
    if off:
        im = dm.desaturate_dim(im)
        center_text(im, "NO CAMERA INPUT", CAM_W // 2, CAM_H // 2 + 8, 1.3, (80, 80, 255), 3)
    cv2.rectangle(im, (0, 0), (CAM_W, 34), (20, 18, 16), -1)
    txt(im, "CAM_FRONT (the only camera our model sees)" + ("  [last frame before blackout]" if off else ""), 10, 23, 0.6,
        (255, 255, 255) if not off else (170, 170, 170), 1)
    return im


def lidar_to_disp(v):
    """THE display axis transform. Data/labels are in the LIDAR frame: +y forward, +x right (the front wedge lies along +y).
    The demo_v00 renderers (chase view, top-down map, ego box/arrow) assume X' forward and Y' left, so rotate the grid:
    X' = lidar y, Y' = -lidar x  ->  disp[a, b, z] = lidar[N-1-b, a, z]  (grid is square and centred on the ego)."""
    return np.ascontiguousarray(v[::-1, :, :].swapaxes(0, 1))


def disp_to_lidar(v):
    """Inverse of lidar_to_disp (only used to put the old x-forward synthetic scene into the lidar frame)."""
    return np.ascontiguousarray(v.swapaxes(0, 1)[::-1, :, :])


def render_keyframe(vr, front_bgr, off, gt_v, pred_v, mask, gt_title="GROUND TRUTH in the front wedge (lidar labels)"):
    gdisp = lidar_to_disp(np.where(mask, gt_v, EMPTY).astype(np.uint8))
    pdisp = lidar_to_disp(np.where(mask, pred_v, EMPTY).astype(np.uint8))
    mask = lidar_to_disp(mask)
    return dict(cam=cam_view(front_bgr, off),
                p_gt=panel(vr.render(gdisp), gt_title),
                p_pred=panel(vr.render(pdisp), "OUR MODEL" + (" (no cameras)" if off else ""), (150, 255, 150) if not off else (120, 120, 255)),
                p_bev=bev_panel(pdisp, gdisp, mask))


def draw_chart(f, x, y, w, h, hist, k, nk, lead, black, stage):
    cv2.rectangle(f, (x, y), (x + w, y + h), (50, 44, 40), -1)
    names = ["model", "iou"] + (["ctrl", "warp", "frozen"] if stage == "B" else [])
    vals = [v for n in names for v in hist[n][:k + 1] if v == v]
    ymax = max(0.3, math.ceil(max(vals + [0.1]) * 20) / 20.0)
    sx = lambda i: int(x + 40 + (w - 52) * i / max(nk - 1, 1))
    sy = lambda v: int(y + h - 24 - (h - 40) * v / ymax)
    if stage == "B" and black > 0:
        ov = f.copy(); cv2.rectangle(ov, (sx(lead), y + 4), (sx(lead + black - 1), y + h - 24), (40, 40, 200), -1)
        cv2.addWeighted(ov, 0.45, f, 0.55, 0, f)
    for g in np.linspace(0, ymax, 5):
        cv2.line(f, (x + 40, sy(g)), (x + w - 10, sy(g)), (80, 74, 70), 1)
        txt(f, "%.2f" % g, x + 4, sy(g) + 4, 0.38, (190, 190, 190))
    for name, col, th in (("frozen", C_FROZEN, 1), ("warp", C_WARP, 2), ("ctrl", C_CTRL, 1), ("iou", C_IOU, 2), ("model", C_MODEL, 3)):
        if name not in names: continue
        idx = [i for i, v in enumerate(hist[name][:k + 1]) if v == v]
        segs, cur = [], []
        for j, i in enumerate(idx):
            if cur and idx[j - 1] != i - 1: segs.append(cur); cur = []
            cur.append((sx(i), sy(hist[name][i])))
        if cur: segs.append(cur)
        for sg in segs:
            if len(sg) >= 2: cv2.polylines(f, [np.array(sg, np.int32)], False, col, th, cv2.LINE_AA)
            elif len(sg) == 1: cv2.circle(f, sg[0], 3, col, -1)
    cv2.line(f, (sx(k), y + 4), (sx(k), y + h - 24), (255, 255, 255), 1)
    txt(f, "time (s)", x + w // 2 - 20, y + h - 4, 0.4, (190, 190, 190))
    for i in range(0, nk, 4):
        txt(f, "%d" % (i // 2), sx(i) - 4, y + h - 9, 0.36, (170, 170, 170))


CAPTIONS = {
    "A": "Single-frame model: every 0.5 s it looks only at the front camera picture and draws a 3D map (occupancy) of what is in front of the car: "
         "road, cars, people, buildings. Left: the lidar-based truth. Middle: our model. Right: top-down, where red = false alarm, cyan = missed.",
    "normal": "Streaming world model, camera ON: it reads the front camera and keeps updating its 3D map frame after frame. "
              "Left: the truth. Middle: our model.",
    "blackout": "Camera OFF. Only the car's own motion is given. The model slides its map with the car and keeps moving the vehicles it believes are driving. "
                "Orange = baseline that only slides the map (no object motion), grey = frozen map.",
    "tail": "Camera back ON: the model compares its self-made guess with the picture and corrects it. The score climbs back towards the always-on reference (white).",
}


def compose(base, k, phase, sub, meta, hist, ctx, tsec=None, off_sec=None):
    stage, nk, lead, black = ctx["stage"], ctx["nk"], ctx["lead"], ctx["black"]
    f = np.empty((H, W, 3), np.uint8); f[:] = BG
    off = phase == "blackout"
    cv2.rectangle(f, (0, 0), (W, TITLE_H), (70, 56, 40), -1)
    txt(f, "Our front-camera world model (ResNet-50): from ONE camera to a 3D map" if stage == "A" else
        "Our front-camera world model (ResNet-50): a 3D map that keeps going when the camera goes dark", 14, 28, 0.8, (255, 255, 255), 2)
    txt(f, "%s  |  nuScenes val  |  scene %d/%d: %s" % (ctx["tag"], ctx["si"] + 1, ctx["ns"], meta["name"]), 14, 49, 0.48, (220, 220, 220))
    txt(f, "t = %5.1f s" % (tsec if tsec is not None else k * 0.5 + sub * 0.1), W - 170, 36, 0.8, (255, 255, 255), 2)
    if stage == "B":
        if off:
            blink = (sub % 4) < 3
            cv2.circle(f, (W - 330, 28), 9, (255, 255, 255) if blink else (30, 30, 200), -1)
            txt(f, "CAMERA OFF %.1f/%.1f s" % (off_sec if off_sec is not None else (k - lead) * 0.5 + 0.5, black * 0.5), W - 480, 50, 0.5, (120, 120, 255), 1)
        else:
            txt(f, "CAMERA ON" if phase == "normal" else "CAMERA BACK ON", W - 480, 50, 0.5, (120, 230, 120), 1)
    f[TITLE_H:TITLE_H + CAM_H, 0:CAM_W] = base["cam"]
    if off:
        cv2.rectangle(f, (0, TITLE_H), (CAM_W - 1, TITLE_H + CAM_H - 1), (30, 30, 200), 4)
    for i, key in enumerate(("p_gt", "p_pred", "p_bev")):
        f[BOT:BOT + PAN_H, i * PAN_W:(i + 1) * PAN_W] = base[key]
        if i: cv2.line(f, (i * PAN_W, BOT), (i * PAN_W, H), (90, 84, 80), 2)
    # text panel (right of the camera)
    x0, pw = CAM_W + 16, W - CAM_W - 32
    y = TITLE_H + 24
    txt(f, "MODEL: " + MODEL_NAME, x0, y, 0.6, (120, 220, 255), 1); y += 24
    txt(f, "stage %s (%s)  |  checkpoint %s  |  step %s" % (stage, "single frame" if stage == "A" else "streaming world model", ctx["ckpt_name"], ctx["step"]),
        x0, y, 0.5, (230, 230, 230), 1); y += 22
    txt(f, "SCENE: " + meta["why"], x0, y, 0.5, (200, 200, 200), 1); y += 34
    cur = {n: hist[n][k] for n in hist}
    fm = lambda v: "%.3f" % v if v == v else " -- "
    txt(f, "mIoU %s" % fm(cur["model"]), x0, y + 18, 1.05, C_MODEL, 2)
    txt(f, "IoU %s" % fm(cur["iou"]), x0 + 300, y + 18, 1.05, C_IOU, 2)
    txt(f, "last keyframe (2 Hz)" if ctx.get("fps12") else "this frame", x0 + (500 if ctx.get("fps12") else 590), y + 18, 0.5, (190, 190, 190)); y += 32
    txt(f, "mIoU = mean over the 16 object/surface classes, IoU = occupied vs empty. Scored only inside the front wedge.", x0, y, 0.4, (170, 170, 170)); y += 18
    if stage == "B":
        txt(f, "now: model %s | cams-on ref %s | slide-only %s | frozen %s" % tuple(fm(cur[n]) for n in ("model", "ctrl", "warp", "frozen")), x0, y + 6, 0.5, (255, 255, 255)); y += 22
    ch = 168 if stage == "B" else 190
    draw_chart(f, x0, y + 4, pw, ch, hist, k, nk, lead, black, stage); y += ch + 20
    lx = x0
    def leg(x, col, s):
        cv2.line(f, (x, y - 4), (x + 18, y - 4), col, 3); txt(f, s, x + 22, y, 0.42, (230, 230, 230)); return x + 22 + cv2.getTextSize(s, FONT, 0.42, 1)[0][0] + 14
    lx = leg(lx, C_MODEL, "model mIoU"); lx = leg(lx, C_IOU, "model IoU (occupied/empty)")
    if stage == "B":
        lx = leg(lx, C_CTRL, "cams-on ref"); lx = leg(lx, C_WARP, "slide map only"); leg(lx, C_FROZEN, "frozen")
    y += 22
    wrap(f, CAPTIONS["A" if stage == "A" else phase].replace("every 0.5 s", "on every camera frame" if ctx.get("fps12") else "every 0.5 s"), x0, y, pw, 0.5, (240, 240, 240), 21)
    txt(f, ("Real time, 12 fps: the model runs on every camera frame. Truth and scores exist only at keyframes (2 Hz). Causal." if ctx.get("fps12")
            else "Keyframes at 2 Hz, shown at 10 fps (each held 5 frames). Causal: only past frames are used."), x0, TITLE_H + CAM_H - 8, 0.38, (150, 150, 150))
    return f


# ----------------------------------------------------------------------------- scene writer
def write_scene(vw, bases, phases, hist, meta, ctx, png_dir):
    nk, lead, black, stage = len(bases), ctx["lead"], ctx["black"], ctx["stage"]
    sub_line = ("First %d s with the camera; then %d s with the camera OFF (only the car's own motion); then the camera is back on." % (lead // 2, black // 2)
                if stage == "B" and black else ("The model reads one front-camera picture at a time (every frame, 12 per second) and draws the 3D map." if ctx.get("fps12") else "The model reads one front-camera picture at a time (every 0.5 s) and draws the 3D map."))
    vw.write(dm.card(["Scene %d of %d" % (ctx["si"] + 1, ctx["ns"]), meta["name"]], [meta["why"], sub_line]), 20)
    qa = {}
    if stage == "B" and black:
        qa = {lead - 1: "qa1_last_cam_on", lead + black // 2: "qa2_camera_off"}
    else:
        qa = {min(3, nk - 1): "qa1_early", nk - 1: "qa2_end"}
    for k in range(nk):
        for sub in range(5):
            vw.write(compose(bases[k], k, phases[k], sub, meta, hist, ctx))
        if k in qa and png_dir:
            cv2.imwrite(os.path.join(png_dir, "%s_%s.png" % (meta["name"], qa[k])), compose(bases[k], k, phases[k], 4, meta, hist, ctx))


# ----------------------------------------------------------------------------- synthetic test
def synth_mask():
    c = dm.VoxelRenderer.__new__(dm.VoxelRenderer)
    ii = np.indices(GRID).reshape(3, -1).T.astype(np.float64)
    cen = (ii + 0.5) * dm.VOX + dm.PC_MIN
    return ((cen[:, 1] > 1.0) & (np.abs(cen[:, 0]) < 0.75 * cen[:, 1]) & (cen[:, 1] < 50)).reshape(GRID)   # lidar frame: wedge along +y


def run_synthetic(out_dir, stage):
    os.makedirs(out_dir, exist_ok=True)
    lead, black, tail = (6, 4, 4) if stage == "B" else (14, 0, 0)
    nk = lead + black + tail
    gts, preds, cams = dm.synthetic_scene(nk, 6, 4)
    gts = [disp_to_lidar(g) for g in gts]; preds = [disp_to_lidar(p) for p in preds]   # old scene is x-forward; put it in the lidar frame
    mask = synth_mask(); vr = dm.VoxelRenderer(size=(PAN_W, PAN_H - LAB_H))
    hist = {n: [] for n in SERIES}; bases, phases = [], []
    last = None
    for k in range(nk):
        ph = dm.phase_of(k, lead, black) if stage == "B" else "normal"; phases.append(ph)
        if ph != "blackout": last = cams[k][1]
        ge = np.where(mask, gts[k], 0).astype(np.uint8)
        m = dm.frame_metrics(preds[k], ge)
        hist["model"].append(m["miou"]); hist["iou"].append(m["iou_geo"]); hist["ctrl"].append(m["miou"] + 0.03 if stage == "B" else float("nan"))
        hist["warp"].append(m["miou"] - 0.05 if ph == "blackout" else float("nan")); hist["frozen"].append(m["miou"] - 0.09 if ph == "blackout" else float("nan"))
        bases.append(render_keyframe(vr, last, ph == "blackout", gts[k], preds[k], mask))
    ctx = dict(stage=stage, nk=nk, lead=lead, black=black, tag="synthetic", ckpt_name="synthetic.pth", step="0", si=0, ns=1)
    meta = dict(name="synthetic-0001", why="synthetic test scene (boxes), layout check only")
    png = os.path.join(out_dir, "synthetic_check"); os.makedirs(png, exist_ok=True)
    if shutil.which("ffmpeg"):
        vw = dm.VideoWriter(os.path.join(out_dir, "synthetic_%s.mp4" % stage))
        write_scene(vw, bases, phases, hist, meta, ctx, png); vw.close()
        print("wrote synthetic mp4, %d frames; PNGs in %s" % (vw.n, png))
    else:
        for k in (3, nk - 1):
            cv2.imwrite(os.path.join(png, "synthetic_%s_k%d.png" % (stage, k)), compose(bases[k], k, phases[k], 4, meta, hist, ctx))
        print("no ffmpeg: PNGs only in", png)


# ----------------------------------------------------------------------------- real model
def build_model(repo, cfg_path, ckpt):
    import torch
    sys.path.insert(0, repo); sys.path.insert(0, HERE); os.chdir(repo)
    from mmengine import Config
    from mmengine.runner import set_random_seed
    import warnings; warnings.filterwarnings("ignore")
    import front_lib                                                     # registers FrontWrapper/FrontLifter/FrontHead/FrontSegmentor
    cfg = Config.fromfile(cfg_path); set_random_seed(cfg.seed)
    from model import build_model as bm
    model = bm(cfg.model)
    c = torch.load(ckpt, map_location="cpu")
    step = c.get("step") if isinstance(c, dict) else None
    sd = c.get("model", c.get("state_dict", c)) if isinstance(c, dict) else c
    sd = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
    res = model.load_state_dict(sd, strict=False)
    pn = {n for n, _ in model.named_parameters()}
    miss = [k for k in res.missing_keys if k in pn]
    print("ckpt loaded: missing params %d, unexpected %d, step %s" % (len(miss), len(res.unexpected_keys), step))
    if miss:
        raise SystemExit("checkpoint does not match model, missing: %s" % miss[:5])
    if step is None:
        mm = re.findall(r"(\d+)", os.path.basename(ckpt)); step = int(mm[-1]) if mm else None
    return cfg, model.cuda().eval(), step


def unwrap(x):
    while isinstance(x, (list, tuple)): x = x[0]
    return x


def run_scene(model, ds, wrapper, scene, meta, a, vr, nominal_mask, stage):
    import torch
    from concurrent.futures import ThreadPoolExecutor
    lead, black, tail = (a.lead, a.black, a.tail) if stage == "B" else (a.frames, 0, 0)
    nk = lead + black + tail
    ds.scene_names = [scene]; ds.scene_name_table, ds.scene_idx_table = ds.get_scene_index(scene)
    infos = ds.nusc_infos[scene]; nk = min(nk, len(infos))
    if stage == "B":
        assert nk == lead + black + tail, "scene too short"
    dummy = torch.full((1, 1) + GRID, EMPTY, dtype=torch.long).cuda()
    pool = ThreadPoolExecutor(1)
    hook = dm.Hooked(model)

    def load(j):
        imgs, mts, _ = wrapper[j]
        imgs = unwrap(imgs) if isinstance(imgs, (list, tuple)) else imgs
        imgs = torch.as_tensor(np.asarray(imgs))
        while imgs.dim() > 4: imgs = imgs[0]
        md = mts if isinstance(mts, dict) else unwrap(mts)
        return imgs[None], md
    def raw_front(j):
        di = ds.get_data_info(infos[j])
        p = [p for p in di["img_filename"] if "__CAM_FRONT__" in p][0]
        return cv2.imread(p)

    fut = pool.submit(load, 0)
    hist_main = hist_ctrl = None; prev_l2g = None; pred_last = None; l2g_last = None
    rows, bases, phases = [], [], []
    series = {n: [] for n in SERIES}
    last_cam = None; t0 = time.time()
    for k in range(nk):
        ph = dm.phase_of(k, lead, black) if stage == "B" else "normal"; phases.append(ph)
        imgs, meta_d = fut.result()
        if k + 1 < nk: fut = pool.submit(load, k + 1)
        di = ds.get_data_info(infos[k]); l2g = di["lidar2global"]
        mask = np.asarray(meta_d["front_mask"]).astype(bool) if "front_mask" in meta_d else nominal_mask
        meta_d["front_mask"] = mask
        gt_full = dm.load_label(infos[k])
        gt_eval = np.where(mask, gt_full, 0).astype(np.uint8)              # label 0 = ignored (same as training/eval masking)
        metas = [meta_d]
        if stage == "B" and prev_l2g is not None: meta_d["lidar2global"] = [prev_l2g, l2g]
        np.random.seed(1000 + k)
        out_c = None
        with torch.no_grad():
            if stage == "A":
                out_m = model(imgs=imgs.cuda(), metas=metas, label=dummy, test_mode=True)
            elif ph == "blackout":
                c0 = hook.calls
                model.head.mask = torch.as_tensor(mask, device="cuda")
                out_m = dm.step_blackout(model, metas, dummy, hist_main, mode=blackout_lib.blackout_mode())
                assert hook.calls == c0, "backbone ran during blackout!"
                np.random.seed(1000 + k)
                out_c = dm.step_normal(model, imgs.cuda(), [dict(meta_d)], dummy, hist_ctrl); hist_ctrl = out_c["history_anchor"]
            else:
                out_m = dm.step_normal(model, imgs.cuda(), metas, dummy, hist_main)
                if ph == "normal": hist_ctrl = dm.clone_hist(out_m["history_anchor"])
                else:
                    np.random.seed(1000 + k)
                    out_c = dm.step_normal(model, imgs.cuda(), [dict(meta_d)], dummy, hist_ctrl); hist_ctrl = out_c["history_anchor"]
        if stage == "B": hist_main = out_m["history_anchor"]
        pred = out_m["ce_input"].argmax(dim=1)[-1].cpu().numpy().astype(np.uint8)
        pred = np.where(mask, pred, EMPTY).astype(np.uint8)
        pred_c = (np.where(mask, out_c["ce_input"].argmax(dim=1)[-1].cpu().numpy(), EMPTY).astype(np.uint8) if out_c is not None else pred)
        rec = dict(k=k, t=k * 0.5, phase=ph, frame_token=infos[k]["token"], front_voxels=int(mask.sum()))
        mm = dm.frame_metrics(pred, gt_eval)
        for key, v in mm.items(): rec["model_" + key] = v
        if stage == "B":
            for key, v in dm.frame_metrics(pred_c, gt_eval).items(): rec["ctrl_" + key] = v
            if ph == "blackout":
                for key, v in dm.frame_metrics(dm.egowarp(pred_last, l2g_last, l2g, vr.centres), gt_eval).items(): rec["warp_" + key] = v
                for key, v in dm.frame_metrics(pred_last, gt_eval).items(): rec["frozen_" + key] = v
            else:
                if ph == "normal": pred_last, l2g_last = pred, l2g
                for key in ("miou", "miou_dyn", "iou_geo"): rec["warp_" + key] = None; rec["frozen_" + key] = None
        rows.append(rec)
        series["model"].append(mm["miou"]); series["iou"].append(mm["iou_geo"])
        for n in ("ctrl", "warp", "frozen"):
            v = rec.get(n + "_miou"); series[n].append(float("nan") if v is None else v)
        if ph != "blackout": last_cam = raw_front(k)
        bases.append(render_keyframe(vr, last_cam, ph == "blackout", gt_full, pred, mask))
        prev_l2g = l2g
        print("[%s] k=%2d %-8s mIoU %.3f IoU %.3f%s (%.0fs)" % (scene, k, ph, mm["miou"], mm["iou_geo"],
              (" ctrl %.3f" % rec["ctrl_miou"]) if stage == "B" else "", time.time() - t0), flush=True)
    return rows, bases, phases, series, dict(nk=nk, lead=lead, black=black)



# ----------------------------------------------------------------------------- 12 Hz mode (every CAM_FRONT frame)
_VR = None
_GTC = {}


def _winit(vsize):
    global _VR
    os.nice(5); cv2.setNumThreads(1)
    _VR = dm.VoxelRenderer(size=vsize)


def _render_frame(job):
    """Worker: compose ONE 1920x1080 frame. Reads the per-scene arrays from disk (memmap), returns raw BGR bytes."""
    d, f, kc, ph, tsec, off_sec, sub = job["dir"], job["f"], job["kc"], job["phase"], job["tsec"], job["off_sec"], job["sub"]
    pred = np.load(os.path.join(d, "pred.npy"), mmap_mode="r"); cam = np.load(os.path.join(d, "cam.npy"), mmap_mode="r")
    mask = np.load(os.path.join(d, "mask.npy"))
    key = (d, kc)
    if key not in _GTC:
        _GTC.clear()
        gt = np.load(os.path.join(d, "gt_%03d.npy" % kc))
        gdisp = lidar_to_disp(np.where(mask, gt, EMPTY).astype(np.uint8))
        _GTC[key] = (gdisp, panel(_VR.render(gdisp), "GROUND TRUTH (lidar labels), updates at keyframes (2 Hz)"))
    gdisp, p_gt = _GTC[key]
    pdisp = lidar_to_disp(np.where(mask, np.asarray(pred[f]), EMPTY).astype(np.uint8)); mdisp = lidar_to_disp(mask)
    off = ph == "blackout"
    base = dict(cam=cam_view(np.asarray(cam[f]), off), p_gt=p_gt,
                p_pred=panel(_VR.render(pdisp), "OUR MODEL" + (" (no cameras)" if off else ""), (150, 255, 150) if not off else (120, 120, 255)),
                p_bev=bev_panel(pdisp, gdisp, mdisp))
    fr = compose(base, kc, ph, sub, job["meta"], job["hist"], job["ctx"], tsec=tsec, off_sec=off_sec)
    return fr.tobytes()


def run_scene12(model, ds, cfg, scene, meta, a, nominal_mask, stage, work, vr):
    """Run on EVERY CAM_FRONT frame (keyframes + sweeps) from keyframe 0 to keyframe nk-1. Labels/scores only at keyframes.
    Stage A: independent per frame. Stage B: history carried frame to frame with the per-frame lidar2global (ego motion between consecutive frames).
    Saves per-frame predictions / camera images / per-keyframe GT to `work` for the render pool."""
    import torch
    from concurrent.futures import ThreadPoolExecutor
    import fps12
    from dataset import OPENOCC_DATAWRAPPER
    lead, black, tail = (a.lead, a.black, a.tail) if stage == "B" else (a.frames, 0, 0)
    nk = lead + black + tail
    infos = ds.nusc_infos[scene]
    frames_all = fps12.build_frames(scene, infos)
    kpos = [i for i, fr in enumerate(frames_all) if fr["is_key"]]
    nk = min(nk, len(kpos))
    if stage == "B":
        assert nk == lead + black + tail, "scene too short"
    frames = frames_all[kpos[0]:kpos[nk - 1] + 1]
    N = len(frames); os.makedirs(work, exist_ok=True)
    wrapper = OPENOCC_DATAWRAPPER.build(cfg.val_wrapper_config, default_args={"in_dataset": fps12.Frames12(ds, frames, stage, scene)})
    pred_mm = np.lib.format.open_memmap(os.path.join(work, "pred.npy"), "w+", np.uint8, (N,) + GRID)
    cam_mm = np.lib.format.open_memmap(os.path.join(work, "cam.npy"), "w+", np.uint8, (N, CAM_H, CAM_W, 3))
    dummy = torch.full((1, 1) + GRID, EMPTY, dtype=torch.long).cuda()
    pool = ThreadPoolExecutor(2); hook = dm.Hooked(model)

    def load(j):
        imgs, mts, _ = wrapper[j]
        imgs = unwrap(imgs) if isinstance(imgs, (list, tuple)) else imgs
        imgs = torch.as_tensor(np.asarray(imgs))
        while imgs.dim() > 4: imgs = imgs[0]
        md = mts if isinstance(mts, dict) else unwrap(mts)
        return imgs[None], md
    def raw(j):
        return cv2.resize(cv2.imread(frames[j]["path"]), (CAM_W, CAM_H), interpolation=cv2.INTER_AREA)

    futs = {0: pool.submit(load, 0)}
    hist_main = hist_ctrl = None; prev_l2g = None; pred_last = None; l2g_last = None
    rows, fmeta = [], []; series = {n: [] for n in SERIES}
    last_cam = None; kc = -1; t0 = time.time(); mask0 = None; ts0 = frames[0]["ts"]; off_start = None
    for j in range(N):
        for jj in (j + 1, j + 2):
            if jj < N and jj not in futs: futs[jj] = pool.submit(load, jj)
        imgs, meta_d = futs.pop(j).result()
        fr = frames[j]; is_key = fr["is_key"]
        if is_key: kc += 1
        ph = dm.phase_of(kc, lead, black) if stage == "B" else "normal"
        di = ds.get_data_info(fr["info"]); l2g = di["lidar2global"]
        mask = np.asarray(meta_d["front_mask"]).astype(bool) if "front_mask" in meta_d else nominal_mask
        meta_d["front_mask"] = mask
        if mask0 is None: mask0 = mask; np.save(os.path.join(work, "mask.npy"), mask)
        metas = [meta_d]
        if stage == "B" and prev_l2g is not None: meta_d["lidar2global"] = [prev_l2g, l2g]
        np.random.seed(1000 + j)
        out_c = None
        with torch.no_grad():
            if stage == "A":
                out_m = model(imgs=imgs.cuda(), metas=metas, label=dummy, test_mode=True)
            elif ph == "blackout":
                c0 = hook.calls
                model.head.mask = torch.as_tensor(mask, device="cuda")
                out_m = dm.step_blackout(model, metas, dummy, hist_main, mode=blackout_lib.blackout_mode())
                assert hook.calls == c0, "backbone ran during blackout!"
                np.random.seed(1000 + j)
                out_c = dm.step_normal(model, imgs.cuda(), [dict(meta_d)], dummy, hist_ctrl); hist_ctrl = out_c["history_anchor"]
            else:
                out_m = dm.step_normal(model, imgs.cuda(), metas, dummy, hist_main)
                if ph == "normal": hist_ctrl = dm.clone_hist(out_m["history_anchor"])
                else:
                    np.random.seed(1000 + j)
                    out_c = dm.step_normal(model, imgs.cuda(), [dict(meta_d)], dummy, hist_ctrl); hist_ctrl = out_c["history_anchor"]
        if stage == "B": hist_main = out_m["history_anchor"]
        pred = out_m["ce_input"].argmax(dim=1)[-1].cpu().numpy().astype(np.uint8)
        pred = np.where(mask, pred, EMPTY).astype(np.uint8)
        pred_mm[j] = pred
        if ph != "blackout": last_cam = raw(j)
        cam_mm[j] = last_cam
        if ph == "blackout" and off_start is None: off_start = fr["ts"]
        fmeta.append(dict(f=j, kc=kc, phase=ph, is_key=is_key, tsec=(fr["ts"] - ts0) / 1e6,
                          off_sec=((fr["ts"] - off_start) / 1e6 + 1 / 12.0) if ph == "blackout" else None))
        if is_key:                                                     # scores only where labels exist
            pred_c = (np.where(mask, out_c["ce_input"].argmax(dim=1)[-1].cpu().numpy(), EMPTY).astype(np.uint8) if out_c is not None else pred)
            gt_full = dm.load_label(fr["info"]); np.save(os.path.join(work, "gt_%03d.npy" % kc), gt_full)
            gt_eval = np.where(mask, gt_full, 0).astype(np.uint8)
            rec = dict(k=kc, t=kc * 0.5, frame=j, phase=ph, frame_token=fr["info"]["token"], front_voxels=int(mask.sum()))
            mm = dm.frame_metrics(pred, gt_eval)
            for key, v in mm.items(): rec["model_" + key] = v
            if stage == "B":
                for key, v in dm.frame_metrics(pred_c, gt_eval).items(): rec["ctrl_" + key] = v
                if ph == "blackout":
                    for key, v in dm.frame_metrics(dm.egowarp(pred_last, l2g_last, l2g, vr.centres), gt_eval).items(): rec["warp_" + key] = v
                    for key, v in dm.frame_metrics(pred_last, gt_eval).items(): rec["frozen_" + key] = v
                else:
                    if ph == "normal": pred_last, l2g_last = pred, l2g
                    for key in ("miou", "miou_dyn", "iou_geo"): rec["warp_" + key] = None; rec["frozen_" + key] = None
            rows.append(rec)
            series["model"].append(mm["miou"]); series["iou"].append(mm["iou_geo"])
            for n in ("ctrl", "warp", "frozen"):
                v = rec.get(n + "_miou"); series[n].append(float("nan") if v is None else v)
            print("[%s] k=%2d f=%3d/%d %-8s mIoU %.3f IoU %.3f%s (%.0fs)" % (scene, kc, j, N, ph, mm["miou"], mm["iou_geo"],
                  (" ctrl %.3f" % rec["ctrl_miou"]) if stage == "B" else "", time.time() - t0), flush=True)
        prev_l2g = l2g
    pred_mm.flush(); cam_mm.flush()
    return rows, fmeta, series, dict(nk=nk, lead=lead, black=black, nframes=N, infer_s=time.time() - t0, c2l_err=max(f.get("c2l_err", 0) for f in frames))


def write_scene12(vw, rpool, work, fmeta, series, meta, ctx, png_dir, fps=12):
    t0 = time.time(); stage, lead, black, nk = ctx["stage"], ctx["lead"], ctx["black"], ctx["nk"]
    sub_line = ("First %d s with the camera; then %d s with the camera OFF (only the car's own motion); then the camera is back on." % (lead // 2, black // 2)
                if stage == "B" and black else "The model reads every front-camera frame (12 per second) and draws the 3D map; truth and scores only at the 2 Hz keyframes.")
    vw.write(dm.card(["Scene %d of %d" % (ctx["si"] + 1, ctx["ns"]), meta["name"]], [meta["why"], sub_line]), int(20 * fps / 10))
    hist = series
    jobs = [dict(dir=work, f=m["f"], kc=m["kc"], phase=m["phase"], tsec=m["tsec"], off_sec=m["off_sec"], sub=(m["f"] % 12) // 3, meta=meta, hist=hist, ctx=ctx) for m in fmeta]
    qa = {lead - 1: "qa1_last_cam_on", lead + black // 2: "qa2_camera_off"} if stage == "B" and black else {min(3, nk - 1): "qa1_early", nk - 1: "qa2_end"}
    n = 0
    for m, buf in zip(fmeta, rpool.imap(_render_frame, jobs, chunksize=6)):
        vw.p.stdin.write(buf); vw.n += 1; n += 1
        if m["is_key"] and m["kc"] in qa and png_dir:
            cv2.imwrite(os.path.join(png_dir, "%s_%s.png" % (meta["name"], qa[m["kc"]])), np.frombuffer(buf, np.uint8).reshape(H, W, 3))
    return time.time() - t0


def summarize(rows, stage):
    def mean(rs, key):
        v = [r[key] for r in rs if r.get(key) is not None and r[key] == r[key]]
        return float(np.mean(v)) if v else None
    keys = [p + s for p in ("model_", "ctrl_", "warp_", "frozen_") for s in ("miou", "miou_dyn", "iou_geo")]
    if stage == "A":
        return {"all": {k: mean(rows, k) for k in ("model_miou", "model_miou_dyn", "model_iou_geo")}}
    return {ph: {k: mean([r for r in rows if r["phase"] == ph], k) for k in keys} for ph in ("normal", "blackout", "tail")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="/content/gw_work/GaussianWorld"); ap.add_argument("--config", default=None, help="default: front/config_front_r50.py (A) or config_front_r50_stream.py (B)")
    ap.add_argument("--ckpt"); ap.add_argument("--stage", choices=["A", "B"], default="A")
    ap.add_argument("--scenes", default=None, help="comma list of val scene names (default: 3 auto-picked varied scenes)")
    ap.add_argument("--n-scenes", type=int, default=3); ap.add_argument("--tag", default="demo"); ap.add_argument("--out", default="/content/front_demo_out")
    ap.add_argument("--drive-out", default=None, help="default: work/videos (one flat folder, videos only)")
    ap.add_argument("--frames", type=int, default=24, help="stage A: keyframes per scene (2 Hz)")
    ap.add_argument("--lead", type=int, default=20); ap.add_argument("--black", type=int, default=6); ap.add_argument("--tail", type=int, default=6)
    ap.add_argument("--gpu-frac", type=float, default=0.4, help="cap on GPU memory share, so the demo can run next to training")
    ap.add_argument("--no-drive", action="store_true")
    ap.add_argument("--fps12", dest="fps12", action="store_true", default=True, help="DEFAULT: run on every CAM_FRONT frame (12 Hz, nuScenes-mini val scenes), video at 12 fps real time")
    ap.add_argument("--no-fps12", dest="fps12", action="store_false", help="old mode: 2 Hz keyframes of 3 auto-picked val scenes, each held 5 frames at 10 fps")
    ap.add_argument("--workers", type=int, default=12, help="render workers (12 Hz mode), capped at 16")
    ap.add_argument("--max-scenes12", type=int, default=3)
    ap.add_argument("--synthetic", default=None, help="renderer/layout test without torch: output dir")
    a = ap.parse_args()
    if a.synthetic:
        return run_synthetic(a.synthetic, a.stage)
    assert a.ckpt, "--ckpt required"; assert shutil.which("ffmpeg"), "ffmpeg missing"
    rpool = None
    if a.fps12:                                   # render pool first (fork before CUDA exists), <= 16 workers (container pids limit)
        import multiprocessing as mp
        rpool = mp.get_context("fork").Pool(max(1, min(a.workers, 16)), initializer=_winit, initargs=((PAN_W, PAN_H - LAB_H),))
        if not a.tag.lower().rstrip().endswith("12fps"): a.tag += "_12fps"
    import torch
    torch.set_num_threads(2)
    if torch.cuda.is_available(): torch.cuda.set_per_process_memory_fraction(a.gpu_frac)
    out = os.path.join(a.out, a.tag); os.makedirs(out, exist_ok=True)
    cfgp = a.config or os.path.join(HERE, DEFAULT_CFG[a.stage])
    cfg, model, step = build_model(a.repo, os.path.abspath(cfgp), a.ckpt)
    nominal = np.load(cfg.model.lifter.mask_path).astype(bool)
    from dataset import OPENOCC_DATASET, OPENOCC_DATAWRAPPER
    dcfg = dict(cfg.val_dataset_config); dcfg["num_frames"] = 1; dcfg["scene_name"] = None
    ds = OPENOCC_DATASET.build(dcfg)
    import fps12 as f12
    f12.install_onthefly(float(os.environ.get("FRONT_SCALE", "0.5")) if list(cfg.val_wrapper_config.resize_lim) == [1.0, 1.0] else 1.0)   # same input as training/eval: cv2 0.5 resize + lidar2img x diag(.5,.5,1,1) (the cache-equivalent), 2 Hz and 12 Hz
    all_infos = ds.nusc_infos
    if a.fps12:                                  # only nuScenes-mini scenes that are in OUR val split (never trained on)
        mv = f12.mini_val_scenes(all_infos)
        print("12 Hz mode: mini val scenes", mv)
        ds.nusc_infos = {k: all_infos[k] for k in mv}
    wrapper = OPENOCC_DATAWRAPPER.build(cfg.val_wrapper_config, default_args={"in_dataset": ds})
    need = (a.lead, a.black, a.tail) if a.stage == "B" else (12, 6, max(a.frames - 18, 0))
    t0 = time.time()
    rows, picks = dm.select_scenes(ds, (len(a.scenes.split(",")) if a.scenes else a.max_scenes12) if a.fps12 else a.n_scenes, need[0], need[1], need[2], a.scenes.split(",") if a.scenes else None)
    print("scene candidates: %d, picked: %s (%.0fs)" % (len(rows), [p[0]["name"] for p in picks], time.time() - t0))
    vr = dm.VoxelRenderer(size=(PAN_W, PAN_H - LAB_H))
    FPS = 12 if a.fps12 else 10
    mp4 = os.path.join(out, "demo_front_%s.mp4" % a.tag); vw = dm.VideoWriter(mp4, fps=FPS)
    ckpt_name = os.path.basename(a.ckpt)
    intro = ["Our world model, one camera", "stage %s: %s" % (a.stage, "single frame" if a.stage == "A" else "streaming")]
    vw.write(dm.card(intro, ["GaussianWorld design with a ResNet-50, trained by us on nuScenes with ONLY the front camera; checkpoint %s, step %s." % (ckpt_name, step),
                             "From the picture it builds a 3D occupancy map of the front wedge (the part of the world the camera can see). Truth = lidar-based labels. Scenes are val scenes the model never trained on."
                             + (" In each scene the camera is switched OFF for %d s." % (a.black // 2) if a.stage == "B" else "")
                             + (" Real time at 12 fps: the model runs on every camera frame; truth and scores exist only at the 2 Hz keyframes." if a.fps12 else "")]), int(4 * FPS))
    results = dict(meta=dict(tag=a.tag, stage=a.stage, ckpt=a.ckpt, step=step, config=cfgp, keyframe_hz=2, video_fps=FPS, camera_hz=12 if a.fps12 else 2, fps12=a.fps12, model=MODEL_NAME,
                             metric="per-frame mIoU over classes 1..16 present in GT or prediction, only voxels inside the front frustum mask, GT label 0 ignored; IoU = occupied vs empty",
                             lead=a.lead, black=a.black, tail=a.tail, frames=a.frames), selection=rows, scenes=[])
    for si, (r, why) in enumerate(picks):
        meta = dict(name=r["name"], why=why)
        if a.fps12:
            work = os.path.join(out, "work_%s" % r["name"])
            frames, fmeta, series, dims = run_scene12(model, ds, cfg, r["name"], meta, a, nominal, a.stage, work, vr)
            ctx = dict(stage=a.stage, nk=dims["nk"], lead=dims["lead"], black=dims["black"], tag=a.tag, ckpt_name=ckpt_name, step=step, si=si, ns=len(picks), fps12=True)
            rt = write_scene12(vw, rpool, work, fmeta, series, meta, ctx, out)
            print("[%s] %d frames: inference %.0fs, render %.0fs (%d workers)" % (r["name"], dims["nframes"], dims["infer_s"], rt, rpool._processes), flush=True)
            results.setdefault("timing", []).append(dict(scene=r["name"], frames=dims["nframes"], infer_s=dims["infer_s"], render_s=rt, workers=rpool._processes, c2l_err=dims["c2l_err"]))
            shutil.rmtree(work, ignore_errors=True)
        else:
            frames, bases, phases, series, dims = run_scene(model, ds, wrapper, r["name"], meta, a, vr, nominal, a.stage)
            ctx = dict(stage=a.stage, nk=dims["nk"], lead=dims["lead"], black=dims["black"], tag=a.tag, ckpt_name=ckpt_name, step=step, si=si, ns=len(picks))
            write_scene(vw, bases, phases, series, meta, ctx, out)
        results["scenes"].append(dict(name=r["name"], why=why, stats=r, frames=frames, summary=summarize(frames, a.stage)))
        json.dump(dm.clean(results), open(os.path.join(out, "demo_front_%s_metrics.json" % a.tag), "w"), indent=1)
    def agg(ph, key):
        v = [s["summary"][ph][key] for s in results["scenes"] if s["summary"][ph][key] is not None]
        return float(np.mean(v)) if v else None
    if a.stage == "A":
        results["aggregate"] = {k: agg("all", k) for k in ("model_miou", "model_miou_dyn", "model_iou_geo")}
        lines = ["Summary over %d scenes (front wedge, mean of per-frame scores)" % len(picks),
                 "mIoU %.3f | IoU (occupied vs empty) %.3f | moving objects mIoU %.3f" % (results["aggregate"]["model_miou"], results["aggregate"]["model_iou_geo"], results["aggregate"]["model_miou_dyn"] or float("nan"))]
    else:
        results["aggregate"] = {ph: {k: agg(ph, k) for k in results["scenes"][0]["summary"][ph]} for ph in ("normal", "blackout", "tail")}
        b = results["aggregate"]["blackout"]; n_ = results["aggregate"]["normal"]
        lines = ["Summary over %d scenes (front wedge, mean of per-frame mIoU)" % len(picks),
                 "camera on, before blackout: model %.3f" % n_["model_miou"],
                 "BLACKOUT frames: model %.3f | slide-map-only %.3f | frozen %.3f | cams-on reference %.3f" % (b["model_miou"], b["warp_miou"], b["frozen_miou"], b["ctrl_miou"])]
    vw.write(dm.card([lines[0]], lines[1:] + ["Checkpoint %s, step %s." % (ckpt_name, step)]), 60)
    vw.close()
    json.dump(dm.clean(results), open(os.path.join(out, "demo_front_%s_metrics.json" % a.tag), "w"), indent=1)
    crf, mb = dm.phone_copy(mp4, os.path.join(out, "demo_front_%s_phone.mp4" % a.tag))
    print("video %.1f MB (%d frames); phone copy crf %d %.1f MB" % (os.path.getsize(mp4) / 1e6, vw.n, crf, mb))
    print("\n".join(lines))
    if not a.no_drive:
        # Owner rule (26/11): every demo video goes to ONE flat Drive folder, named date_version_what[_phone].mp4 (date in GMT+7).
        # Only this tag's videos are copied; stills and metrics stay on the runtime.
        import datetime
        d = a.drive_out or "work/videos"
        os.makedirs(d, exist_ok=True)
        day = (datetime.datetime.utcnow() + datetime.timedelta(hours=7)).strftime("%Y-%m-%d")
        base = "%s_v0-front-r50-%s_nuscenes-occupancy-demo" % (day, a.tag.lower().replace("_", "-"))
        for src, suf in ((mp4, ""), (os.path.join(out, "demo_front_%s_phone.mp4" % a.tag), "_phone")):
            if os.path.exists(src): shutil.copy(src, os.path.join(d, base + suf + ".mp4")); print("copied to", os.path.join(d, base + suf + ".mp4"))


if __name__ == "__main__":
    main()


def axis_test(out_png):
    """QA: 'car' block at lidar (x=0, y=+20) must be straight ahead; 'sidewalk' block at (x=+10, y=+10) ahead-right."""
    def box(v, x, y, cls, hx=2.0, hy=2.0, z=(6, 9)):
        i0, i1 = int((x - hx + 50) / dm.VOX), int((x + hx + 50) / dm.VOX); j0, j1 = int((y - hy + 50) / dm.VOX), int((y + hy + 50) / dm.VOX)
        v[i0:i1, j0:j1, z[0]:z[1]] = cls
    v = np.full(GRID, EMPTY, np.uint8); v[:, :, 6] = 11
    box(v, 0, 20, 4); box(v, 10, 10, 13, 3, 3, (7, 9))
    mask = synth_mask(); vr = dm.VoxelRenderer(size=(PAN_W, PAN_H - LAB_H))
    b = render_keyframe(vr, np.zeros((360, 640, 3), np.uint8), False, v, v, mask)
    cv2.imwrite(out_png, np.hstack([b["p_gt"], b["p_bev"]]))
