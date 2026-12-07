#!/usr/bin/env python3
"""V0.0 demo video: what a world model can do (GaussianWorld streaming ckpt, nuScenes val).

Runs inside the GaussianWorld venv (py3.8, torch 2.0) with cwd = GaussianWorld repo (see demo_v00.sh).
Per scene: 20 keyframes (10 s) normal streaming, 6 keyframes (3 s) BLACKOUT (no camera images, only the ego pose),
6 keyframes cameras back on. Keyframes are 2 Hz; the video is 10 fps (every keyframe is HELD for 5 video frames;
`--interp blend` cross-fades instead, cosmetic and NOT strictly causal). Everything the model sees is causal.

BLACKOUT = `step_blackout()` below (the exact code path, mirrors GaussianSegmentorStream.forward):
  1. NO image loading, NO backbone/neck (a forward hook counts backbone calls and asserts it stays unchanged).
  2. model.future_decoder.warp_anchor : previous Gaussians re-expressed in the new ego frame with the real ego pose
     (lidar2global of prev and current keyframe) = the world model's action input. Gaussians leaving the 100x100 m
     box are dropped; the slots freed are filled with prior Gaussians (new, unobserved area).
  3. those freshly filled prior Gaussians are MUTED (semantic logits -> -20 => softplus ~ 0 => empty), because without
     images nothing is known about newly entered areas.
  4. model.encoder runs unchanged (spconv context, ffn, norm, 4 refinement layers that move the dynamic Gaussians:
     delta_xyz scaled by semantic_weight = dynamic classes) EXCEPT every DeformableFeatureAggregation (the only module
     that reads images) is replaced by "image evidence = zeros": output_proj(0) concatenated with the carried
     instance_feature, exactly what the layer returns for an all-zero image feature map.
  5. model.head renders the Gaussians to the 200x200x16 grid as usual; history is passed on (with the muting again).
The model was never trained for this, so blackout quality probes the LEARNED propagation (instance features + motion
head), it is not a trained camera-free predictor. Each model call gets a dummy label: GT is only used for scoring/display.
"""
import argparse, json, math, os, shutil, subprocess, sys, time
import numpy as np
import cv2

# ----------------------------------------------------------------------------- constants
CLASS_NAMES = ["noise", "barrier", "bicycle", "bus", "car", "constr. veh.", "motorcycle", "pedestrian", "traffic cone",
               "trailer", "truck", "drivable surf.", "other flat", "sidewalk", "terrain", "manmade", "vegetation", "empty"]
# standard nuScenes-occupancy (Occ3D / OpenOccupancy / SurroundOcc visualisation) palette, RGB
PALETTE_RGB = np.array([
    [0, 0, 0], [255, 120, 50], [255, 192, 203], [255, 255, 0], [0, 150, 245], [0, 255, 255], [200, 180, 0],
    [255, 0, 0], [255, 240, 150], [135, 60, 0], [160, 32, 240], [255, 0, 255], [139, 137, 137], [75, 0, 75],
    [150, 240, 80], [230, 230, 250], [0, 175, 0], [0, 0, 0]], dtype=np.uint8)
PALETTE = PALETTE_RGB[:, ::-1].copy()            # BGR for cv2
DYN = [2, 3, 4, 5, 6, 7, 9, 10]                  # bicycle bus car constr motorcycle pedestrian trailer truck
PC_MIN = np.array([-50.0, -50.0, -5.0]); VOX = 0.5; GRID = (200, 200, 16); EMPTY = 17
CAM_ORDER = ["CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_BACK_LEFT", "CAM_BACK", "CAM_BACK_RIGHT"]
W, H = 1920, 1080
FONT = cv2.FONT_HERSHEY_SIMPLEX
BG = (28, 24, 22)
C_MODEL, C_CTRL, C_WARP, C_FROZEN = (80, 230, 90), (255, 255, 255), (0, 165, 255), (150, 150, 150)

# ----------------------------------------------------------------------------- drawing helpers
def txt(img, s, x, y, scale=0.6, color=(255, 255, 255), thick=1, bold_bg=False):
    if bold_bg:
        cv2.putText(img, s, (x, y), FONT, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, s, (x, y), FONT, scale, color, thick, cv2.LINE_AA)

def wrap(img, s, x, y, width, scale=0.6, color=(235, 235, 235), lh=26, thick=1):
    words, line = s.split(), ""
    for w_ in words:
        t = (line + " " + w_).strip()
        if cv2.getTextSize(t, FONT, scale, thick)[0][0] > width and line:
            txt(img, line, x, y, scale, color, thick); y += lh; line = w_
        else:
            line = t
    if line:
        txt(img, line, x, y, scale, color, thick); y += lh
    return y

def center_text(img, s, cx, y, scale, color=(255, 255, 255), thick=1):
    w_ = cv2.getTextSize(s, FONT, scale, thick)[0][0]
    txt(img, s, int(cx - w_ / 2), y, scale, color, thick)

# ----------------------------------------------------------------------------- voxel renderer (numpy + OpenCV only)
class VoxelRenderer:
    """Fixed chase camera behind/above the ego car; cubes (only faces whose neighbour is empty), painter's algorithm."""
    def __init__(self, size=(640, 520), cam_pos=(-17.0, 0.0, 11.5), target=(11.0, 0.0, -2.0), hfov=68.0, max_depth=95.0):
        self.w, self.h = size
        self.P = np.array(cam_pos, np.float64)
        d = np.array(target, np.float64) - self.P; d /= np.linalg.norm(d)
        r = np.cross(d, [0, 0, 1.0]); r /= np.linalg.norm(r)
        u = np.cross(r, d)
        self.R = np.stack([r, u, d])                       # rows: right, up, forward
        self.f = (self.w / 2) / math.tan(math.radians(hfov / 2))
        self.max_depth = max_depth
        ii = np.indices(GRID).reshape(3, -1).T.astype(np.float64)
        self.centres = (ii + 0.5) * VOX + PC_MIN           # voxel centre in ego (lidar) frame, flat order of vol.reshape(-1)

    def project(self, pts):
        c = (pts - self.P) @ self.R.T
        z = np.maximum(c[..., 2], 1e-3)
        return np.stack([self.w / 2 + self.f * c[..., 0] / z, self.h * 0.5 - self.f * c[..., 1] / z], -1), c[..., 2]

    @staticmethod
    def _occ(vol):
        return (vol >= 1) & (vol <= 16)

    def render(self, vol, ego=True, legend=True):
        img = np.empty((self.h, self.w, 3), np.uint8); img[:] = BG
        occ = self._occ(vol)
        pad = np.pad(occ, 1, constant_values=False)
        top = ~pad[1:-1, 1:-1, 2:]                           # +z neighbour empty
        back = ~pad[:-2, 1:-1, 1:-1]                         # -x neighbour empty
        ypos = ~pad[1:-1, 2:, 1:-1]                          # +y neighbour empty
        yneg = ~pad[1:-1, :-2, 1:-1]
        centre_y = self.centres[:, 1].reshape(GRID)
        side_ok = np.where(centre_y > self.P[1], yneg, ypos)  # visible side face (towards the camera axis)
        draw = occ & (top | back | side_ok)
        idx = np.flatnonzero(draw.reshape(-1))
        cen = self.centres[idx]
        cam = (cen - self.P) @ self.R.T
        keep = (cam[:, 2] > 2.0) & (cam[:, 2] < self.max_depth)
        idx, cen, cam = idx[keep], cen[keep], cam[keep]
        order = np.argsort(-cam[:, 2])                       # far -> near
        idx, cen, cam = idx[order], cen[order], cam[order]
        flat = vol.reshape(-1)[idx].astype(np.int64)
        topf, backf, sidef = top.reshape(-1)[idx], back.reshape(-1)[idx], side_ok.reshape(-1)[idx]
        sy = np.where(cen[:, 1] > self.P[1], -1.0, 1.0)     # y sign of the visible side face
        hh = VOX / 2
        s = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], np.float64)   # quad corner signs
        # face corner generation (N,4,3)
        tf = cen[:, None, :] + hh * np.stack([s[:, 0], s[:, 1], np.ones(4)], -1)[None]
        bf = cen[:, None, :] + hh * np.stack([-np.ones(4), s[:, 0], s[:, 1]], -1)[None]
        sf = cen[:, None, :] + hh * np.stack([np.repeat(s[:, 0][None], len(cen), 0), sy[:, None] * np.ones((1, 4)), np.repeat(s[:, 1][None], len(cen), 0)], -1)
        pt, _ = self.project(tf); pb, _ = self.project(bf); ps, _ = self.project(sf)
        fog = np.clip(cam[:, 2] / self.max_depth, 0, 1)[:, None] * 0.45
        base = PALETTE[flat].astype(np.float32)
        def shade(k):
            c = base * k * (1 - fog) + np.array(BG, np.float32)[None] * fog
            return np.clip(c, 0, 255).astype(np.uint8)
        ct, cb, cs = shade(1.0), shade(0.74), shade(0.58)
        pt, pb, ps = np.round(pt).astype(np.int32), np.round(pb).astype(np.int32), np.round(ps).astype(np.int32)
        for n in range(len(idx)):
            if backf[n]:
                cv2.fillConvexPoly(img, pb[n], cb[n].tolist())
            if sidef[n]:
                cv2.fillConvexPoly(img, ps[n], cs[n].tolist())
            if topf[n]:
                cv2.fillConvexPoly(img, pt[n], ct[n].tolist())
        if ego:
            self._draw_ego(img)
        if legend:
            self._legend(img)
        return img

    def _draw_ego(self, img):
        x0, x1, y0, y1, z0, z1 = -2.0, 2.1, -0.95, 0.95, -1.84, -0.3
        def quad(pts, col):
            p, _ = self.project(np.array(pts, np.float64))
            p = np.round(p).astype(np.int32)
            cv2.fillConvexPoly(img, p, col); cv2.polylines(img, [p], True, (60, 60, 60), 1, cv2.LINE_AA)
        quad([[x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]], (245, 245, 245))      # roof
        quad([[x0, y0, z0], [x0, y1, z0], [x0, y1, z1], [x0, y0, z1]], (200, 200, 200))      # rear
        sy = y1
        quad([[x0, sy, z0], [x1, sy, z0], [x1, sy, z1], [x0, sy, z1]], (170, 170, 170))
        p, _ = self.project(np.array([[x1 + 0.2, 0, z1], [x1 + 3.5, 0, z1]], np.float64))
        cv2.arrowedLine(img, tuple(np.round(p[0]).astype(int)), tuple(np.round(p[1]).astype(int)), (0, 220, 255), 2, cv2.LINE_AA, tipLength=0.4)

    def _legend(self, img):
        x0, y0 = 8, self.h - 8 - 8 * 15
        ov = img.copy(); cv2.rectangle(ov, (0, y0 - 6), (250, self.h), (20, 18, 16), -1); cv2.addWeighted(ov, 0.8, img, 0.2, 0, img)
        for i in range(16):
            col, row = i // 8, i % 8
            x, y = x0 + col * 120, y0 + row * 15
            cv2.rectangle(img, (x, y), (x + 10, y + 10), PALETTE[i + 1].tolist(), -1)
            txt(img, CLASS_NAMES[i + 1], x + 15, y + 10, 0.38, (225, 225, 225))


def bev_compare(pred, gt, size=500):
    """Top-down map: top-most occupied voxel per column; agree = class colour, red = false alarm, cyan = missed, orange = wrong class."""
    def topcls(v):
        occ = (v >= 1) & (v <= 16)
        zi = 15 - np.argmax(occ[..., ::-1], axis=2)
        cls = np.take_along_axis(v, zi[..., None], 2)[..., 0]
        return np.where(occ.any(2), cls, 0)
    tp, tg = topcls(pred), topcls(gt)
    img = np.empty(tp.shape + (3,), np.uint8); img[:] = (40, 36, 34)
    both = (tp > 0) & (tg > 0)
    agree = both & (tp == tg)
    img[agree] = (PALETTE[tg[agree]] * 0.8).astype(np.uint8)
    img[both & ~agree] = (0, 150, 255)
    img[(tp > 0) & (tg == 0)] = (60, 60, 255)
    img[(tp == 0) & (tg > 0)] = (255, 220, 0)
    img = img[::-1, ::-1]                                    # forward (+x) up, left (+y) left
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_NEAREST)
    s = size / 100.0
    for rr in (10, 20, 30, 40):
        cv2.circle(img, (size // 2, size // 2), int(rr * s), (90, 90, 90), 1, cv2.LINE_AA)
        txt(img, "%dm" % rr, size // 2 + 3, size // 2 - int(rr * s) + 12, 0.35, (150, 150, 150))
    cx, cy = size // 2, size // 2
    cv2.rectangle(img, (int(cx - 0.95 * s), int(cy - 2.1 * s)), (int(cx + 0.95 * s), int(cy + 2.0 * s)), (255, 255, 255), -1)
    cv2.arrowedLine(img, (cx, int(cy - 2.2 * s)), (cx, int(cy - 6 * s)), (0, 220, 255), 2, cv2.LINE_AA, tipLength=0.4)
    return img


# ----------------------------------------------------------------------------- metrics
def frame_metrics(pred, gt):
    m = gt != 0
    p, g = pred[m].astype(np.int64), gt[m].astype(np.int64)
    cm = np.bincount(g * 18 + p, minlength=324).reshape(18, 18)    # [gt, pred]
    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(0) - tp; fn = cm.sum(1) - tp
    den = tp + fp + fn
    iou = np.where(den > 0, tp / np.maximum(den, 1), np.nan)
    po, go = (p >= 1) & (p <= 16), (g >= 1) & (g <= 16)
    geo = float((po & go).sum() / max((po | go).sum(), 1))
    def nm(a):
        a = a[~np.isnan(a)]
        return float(a.mean()) if len(a) else float("nan")
    return dict(miou=nm(iou[1:17]), miou_dyn=nm(iou[DYN]), iou_geo=geo)


def egowarp(pred_last, l2g_last, l2g_cur, centres):
    """Static-world baseline: move the last predicted grid with the ego pose only (no object motion, nothing new appears)."""
    T = np.linalg.inv(l2g_last) @ l2g_cur
    p = centres @ T[:3, :3].T + T[:3, 3]
    ix = np.floor((p - PC_MIN) / VOX).astype(np.int64)
    ok = ((ix >= 0) & (ix < np.array(GRID))).all(1)
    out = np.full(int(np.prod(GRID)), EMPTY, np.uint8)
    out[ok] = pred_last.reshape(-1)[np.ravel_multi_index(ix[ok].T, GRID)]
    return out.reshape(GRID)


# ----------------------------------------------------------------------------- composition
class Layout:
    TITLE_H, BANNER_H = 56, 40
    CAM_W, CAM_H = 384, 216
    TOP = TITLE_H + BANNER_H                      # 96
    BOT = TOP + 2 * CAM_H                         # 528
    PAN_W, PAN_H = 640, H - BOT                   # 640 x 552
    LAB_H = 30


def desaturate_dim(img, k=0.28):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return (cv2.cvtColor(g, cv2.COLOR_GRAY2BGR) * k).astype(np.uint8)


def make_cam_strip(cams, off):
    L = Layout; out = np.empty((2 * L.CAM_H, 3 * L.CAM_W, 3), np.uint8); out[:] = BG
    for i, name in enumerate(CAM_ORDER):
        im = cv2.resize(cams[i], (L.CAM_W, L.CAM_H), interpolation=cv2.INTER_AREA)
        if off:
            im = desaturate_dim(im)
            center_text(im, "NO CAMERA INPUT", L.CAM_W // 2, L.CAM_H // 2 + 6, 0.65, (80, 80, 255), 2)
        txt(im, name.replace("CAM_", "").replace("_", " ").lower(), 6, 16, 0.42, (255, 255, 255) if not off else (150, 150, 150), 1, True)
        r, c = divmod(i, 3)
        out[r * L.CAM_H:(r + 1) * L.CAM_H, c * L.CAM_W:(c + 1) * L.CAM_W] = im
    return out


def panel(img, title, color=(255, 255, 255)):
    L = Layout; out = np.empty((L.PAN_H, L.PAN_W, 3), np.uint8); out[:] = BG
    out[L.LAB_H:L.LAB_H + img.shape[0], (L.PAN_W - img.shape[1]) // 2:(L.PAN_W - img.shape[1]) // 2 + img.shape[1]] = img[:L.PAN_H - L.LAB_H]
    cv2.rectangle(out, (0, 0), (L.PAN_W, L.LAB_H), (60, 52, 48), -1)
    txt(out, title, 8, 21, 0.58, color, 1)
    return out


def bev_panel(pred, gt):
    img = bev_compare(pred, gt, 500)
    L = Layout; out = np.empty((L.PAN_H, L.PAN_W, 3), np.uint8); out[:] = BG
    out[L.LAB_H + 6:L.LAB_H + 6 + 500, 4:504] = img
    cv2.rectangle(out, (0, 0), (L.PAN_W, L.LAB_H), (60, 52, 48), -1)
    txt(out, "TOP-DOWN MAP: prediction vs truth", 8, 21, 0.58)
    items = [((60, 60, 255), "model sees an object", "that is not there"), ((255, 220, 0), "model MISSED", "a real object"),
             ((0, 150, 255), "wrong class", ""), ((140, 140, 140), "agree (class", "colour)")]
    y = L.LAB_H + 20
    for col, a, b in items:
        cv2.rectangle(out, (512, y), (526, y + 14), col, -1)
        txt(out, a, 531, y + 4, 0.36, (230, 230, 230)); txt(out, b, 531, y + 18, 0.36, (230, 230, 230)); y += 44
    txt(out, "ego car = white", 512, y + 6, 0.36, (230, 230, 230)); txt(out, "arrow = heading", 512, y + 22, 0.36, (230, 230, 230))
    txt(out, "rings every 10 m", 512, y + 38, 0.36, (230, 230, 230))
    return out


def draw_chart(canvas, x, y, w, h, hist, k, lead, black, nframes):
    """hist: dict name -> list of per-frame mIoU (nan where undefined); only frames <= k are drawn (causal display)."""
    cv2.rectangle(canvas, (x, y), (x + w, y + h), (50, 44, 40), -1)
    vals = [v for n in hist for v in hist[n][:k + 1] if v == v]
    ymax = max(0.15, math.ceil(max(vals + [0.1]) * 20) / 20.0)
    sx = lambda i: int(x + 36 + (w - 46) * i / max(nframes - 1, 1))
    sy = lambda v: int(y + h - 22 - (h - 36) * v / ymax)
    ov = canvas.copy()
    cv2.rectangle(ov, (sx(lead), y + 4), (sx(lead + black - 1), y + h - 22), (40, 40, 200), -1)
    cv2.addWeighted(ov, 0.45, canvas, 0.55, 0, canvas)
    for g in np.linspace(0, ymax, 5):
        cv2.line(canvas, (x + 36, sy(g)), (x + w - 10, sy(g)), (80, 74, 70), 1)
        txt(canvas, "%.2f" % g, x + 2, sy(g) + 4, 0.36, (190, 190, 190))
    for name, col, th in (("frozen", C_FROZEN, 1), ("warp", C_WARP, 2), ("ctrl", C_CTRL, 1), ("model", C_MODEL, 2)):
        pts = [(sx(i), sy(v)) for i, v in enumerate(hist[name][:k + 1]) if v == v]
        if len(pts) >= 2:
            segs, cur = [], [pts[0]]
            idxs = [i for i, v in enumerate(hist[name][:k + 1]) if v == v]
            for a in range(1, len(pts)):
                if idxs[a] == idxs[a - 1] + 1: cur.append(pts[a])
                else: segs.append(cur); cur = [pts[a]]
            segs.append(cur)
            for sgm in segs:
                if len(sgm) >= 2: cv2.polylines(canvas, [np.array(sgm, np.int32)], False, col, th, cv2.LINE_AA)
        elif len(pts) == 1:
            cv2.circle(canvas, pts[0], 3, col, -1)
    cv2.line(canvas, (sx(k), y + 4), (sx(k), y + h - 22), (255, 255, 255), 1)
    txt(canvas, "time (s)", x + w // 2 - 20, y + h - 4, 0.38, (190, 190, 190))
    for i in range(0, nframes, 4):
        txt(canvas, "%d" % (i // 2), sx(i) - 4, y + h - 8, 0.34, (170, 170, 170))


CAPTIONS = {
    "normal": "The car's 6 cameras are on. GaussianWorld turns them into a 3D map of everything around the car "
              "(cars, people, road, buildings), and keeps updating its map frame after frame. Left: the true map. "
              "Middle: the model's map.",
    "blackout": "Cameras are OFF. The model gets no pictures, only how the car moved. It must carry the scene on by itself: "
                "slide its old map along with the car's motion and keep moving the vehicles it believes are driving. "
                "The orange line is the baseline that only slides the map, no object motion.",
    "tail": "Cameras are back on. The model compares its self-made guess with what the cameras see and corrects it. "
            "The score climbs back towards the always-on reference (white line).",
}


def compose(base, k, phase, sub, meta, hist, scenes_label, nkeys, lead, black):
    """base: dict with cams_strip, p_gt, p_pred, p_bev (precomputed per keyframe). Returns 1920x1080 BGR."""
    L = Layout
    f = np.empty((H, W, 3), np.uint8); f[:] = BG
    cv2.rectangle(f, (0, 0), (W, L.TITLE_H), (70, 56, 40), -1)
    txt(f, "A world model keeps predicting when the cameras go dark", 14, 28, 0.85, (255, 255, 255), 2)
    txt(f, "GaussianWorld (official streaming checkpoint) on nuScenes val  |  %s" % scenes_label, 14, 50, 0.5, (220, 220, 220))
    t = k * 0.5 + sub * 0.1
    txt(f, "t = %5.1f s" % t, W - 170, 36, 0.8, (255, 255, 255), 2)
    off = phase == "blackout"
    if off:
        blink = (sub % 4) < 3
        cv2.rectangle(f, (0, L.TITLE_H), (W, L.TOP), (30, 30, 200), -1)
        s = "CAMERAS OFF: world model predicting"
        cv2.circle(f, (W // 2 - 440, L.TITLE_H + 20), 9, (255, 255, 255) if blink else (30, 30, 200), -1)
        center_text(f, s + "   (%.1f s of %.1f s without cameras)" % ((k - lead) * 0.5 + 0.5, black * 0.5), W // 2 + 20, L.TITLE_H + 28, 0.78, (255, 255, 255), 2)
    else:
        cv2.rectangle(f, (0, L.TITLE_H), (W, L.TOP), (60, 120, 40) if phase == "normal" else (110, 120, 40), -1)
        center_text(f, "CAMERAS ON: the model sees the road" if phase == "normal" else "CAMERAS BACK ON: the model re-locks to reality",
                    W // 2, L.TITLE_H + 28, 0.72, (255, 255, 255), 2)
    f[L.TOP:L.TOP + 2 * L.CAM_H, 0:3 * L.CAM_W] = base["cams"]
    if off:
        cv2.rectangle(f, (0, L.TOP), (3 * L.CAM_W - 1, L.TOP + 2 * L.CAM_H - 1), (30, 30, 200), 3)
    f[L.BOT:L.BOT + L.PAN_H, 0:L.PAN_W] = base["p_gt"]
    f[L.BOT:L.BOT + L.PAN_H, L.PAN_W:2 * L.PAN_W] = base["p_pred"]
    f[L.BOT:L.BOT + L.PAN_H, 2 * L.PAN_W:3 * L.PAN_W] = base["p_bev"]
    for i in (1, 2):
        cv2.line(f, (i * L.PAN_W, L.BOT), (i * L.PAN_W, H), (90, 84, 80), 2)
    # right text panel
    x0, y0, pw = 3 * L.CAM_W + 14, L.TOP + 8, W - 3 * L.CAM_W - 28
    txt(f, "SCENE: " + meta["why"], x0, y0 + 16, 0.55, (120, 220, 255), 1)
    y = wrap(f, CAPTIONS[phase], x0, y0 + 46, pw, 0.56, (240, 240, 240), 24)
    cy = y0 + 178
    txt(f, "Accuracy of the model's map per moment (mIoU, higher is better)", x0, cy, 0.5, (255, 255, 255))
    draw_chart(f, x0, cy + 8, pw, 168, hist, k, lead, black, nkeys)
    ly = cy + 196
    def leg(x, col, s):
        cv2.line(f, (x, ly - 4), (x + 18, ly - 4), col, 3); txt(f, s, x + 22, ly, 0.4, (230, 230, 230)); return x + 22 + cv2.getTextSize(s, FONT, 0.4, 1)[0][0] + 12
    xx = x0
    xx = leg(xx, C_MODEL, "model"); xx = leg(xx, C_CTRL, "same model, cameras kept on (reference)")
    xx = leg(xx, C_WARP, "slide map only"); leg(xx, C_FROZEN, "frozen")
    cur = {n: hist[n][k] for n in hist}
    s = "now: model %s | cams-on %s | slide-only %s | frozen %s" % tuple(("%.2f" % cur[n] if cur[n] == cur[n] else " -- ") for n in ("model", "ctrl", "warp", "frozen"))
    txt(f, s, x0, ly + 22, 0.46, (255, 255, 255))
    txt(f, "Keyframes at 2 Hz, shown at 10 fps (each held 5 frames). Per-frame mIoU vs lidar-based labels.", x0, ly + 42, 0.36, (170, 170, 170))
    return f


def card(lines, sub=None, color=(255, 255, 255), bg=(70, 56, 40)):
    f = np.empty((H, W, 3), np.uint8); f[:] = bg
    y = 300
    for i, s in enumerate(lines):
        center_text(f, s, W // 2, y, 1.4 if i == 0 else 0.85, color, 3 if i == 0 else 2); y += 90 if i == 0 else 48
    if sub:
        yy = y + 30
        for s in sub:
            yy = wrap(f, s, 360, yy, W - 720, 0.75, (225, 225, 225), 34) + 4
    return f


# ----------------------------------------------------------------------------- video I/O
class VideoWriter:
    def __init__(self, path, fps=10, crf=23):
        self.path = path
        self.p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "%dx%d" % (W, H), "-r", str(fps),
                                   "-i", "-", "-c:v", "libx264", "-crf", str(crf), "-preset", "medium", "-pix_fmt", "yuv420p",
                                   "-movflags", "+faststart", path], stdin=subprocess.PIPE)
        self.n = 0

    def write(self, f, rep=1):
        b = f.tobytes()
        for _ in range(rep):
            self.p.stdin.write(b); self.n += 1

    def close(self):
        self.p.stdin.close(); self.p.wait()


def phone_copy(src, dst, limit_mb=25.0):
    for crf in (28, 31, 34, 37, 40):
        subprocess.check_call(["ffmpeg", "-y", "-loglevel", "error", "-i", src, "-vf", "scale=1280:720", "-c:v", "libx264", "-crf", str(crf),
                               "-preset", "slow", "-pix_fmt", "yuv420p", "-movflags", "+faststart", dst])
        mb = os.path.getsize(dst) / 1e6
        if mb <= limit_mb * 0.96:
            return crf, mb
    return crf, mb


# ----------------------------------------------------------------------------- scene assembly (model independent)
def phase_of(k, lead, black):
    return "normal" if k < lead else ("blackout" if k < lead + black else "tail")


def render_keyframe(vr, cams_bgr, off, gt, pred):
    return dict(cams=make_cam_strip(cams_bgr, off),
                p_gt=panel(vr.render(gt), "GROUND TRUTH (labels built from lidar)"),
                p_pred=panel(vr.render(pred), "MODEL PREDICTION" + ("  (no cameras)" if off else ""), (150, 255, 150) if not off else (120, 120, 255)),
                p_bev=bev_panel(pred, gt))


def write_scene(vw, bases, phases, metas_hist, meta, scene_idx, nscenes, lead, black, interp, png_dir=None):
    nk = len(bases)
    label = "scene %d/%d: %s" % (scene_idx + 1, nscenes, meta["name"])
    # title card
    vw.write(card(["Scene %d of %d" % (scene_idx + 1, nscenes), meta["name"]], [meta["why"],
             "First %d s with cameras. Then %d s with the cameras switched OFF, only the car's own motion is given. Then cameras back on." % (lead // 2, black // 2)]), 20)
    prev_img = None
    for k in range(nk):
        for sub in range(5):
            f = compose(bases[k], k, phases[k], sub, meta, metas_hist, label, nk, lead, black)
            if interp == "blend" and prev_img is not None and sub < 5:
                a = (sub + 1) / 5.0
                f = cv2.addWeighted(prev_img, 1 - a, f, a, 0)
            vw.write(f)
        prev_img = compose(bases[k], k, phases[k], 4, meta, metas_hist, label, nk, lead, black)
        if png_dir and k == lead + black // 2:
            cv2.imwrite(os.path.join(png_dir, "%s_blackout_mid.png" % meta["name"]), prev_img)
        if png_dir and k == lead - 1:
            cv2.imwrite(os.path.join(png_dir, "%s_last_normal.png" % meta["name"]), prev_img)


def summarize(frames, lead, black):
    def mean(rows, key):
        v = [r[key] for r in rows if r.get(key) is not None and r[key] == r[key]]
        return float(np.mean(v)) if v else None
    out = {}
    for ph, rows in (("normal", [r for r in frames if r["phase"] == "normal"]), ("blackout", [r for r in frames if r["phase"] == "blackout"]),
                     ("tail", [r for r in frames if r["phase"] == "tail"])):
        out[ph] = {key: mean(rows, key) for key in ("model_miou", "ctrl_miou", "warp_miou", "frozen_miou", "model_miou_dyn", "ctrl_miou_dyn",
                                                    "warp_miou_dyn", "frozen_miou_dyn", "model_iou_geo", "ctrl_iou_geo", "warp_iou_geo", "frozen_iou_geo")}
    b = out["blackout"]
    out["blackout_model_beats_slide_only"] = bool(b["model_miou"] is not None and b["warp_miou"] is not None and b["model_miou"] > b["warp_miou"])
    out["blackout_model_beats_frozen"] = bool(b["model_miou"] is not None and b["frozen_miou"] is not None and b["model_miou"] > b["frozen_miou"])
    return out


# ----------------------------------------------------------------------------- synthetic test (no torch)
def synthetic_scene(nk=14, lead=6, black=4):
    rng = np.random.RandomState(0)
    gts, preds, cams = [], [], []
    for k in range(nk):
        v = np.full(GRID, EMPTY, np.uint8)
        v[:, :, 6] = 11; v[:, 130:150, 6] = 13; v[:, 50:70, 6] = 13                         # road + sidewalks
        v[:, 130:150, 7:9] = 15; v[:, 50:70, 7:11] = 15                                      # buildings
        v[60:75, 85:93, 7:10] = 4                                                            # parked-ish car
        cx = 120 + 2 * k
        v[cx:cx + 8, 104:109, 7:10] = 4                                                     # moving car ahead
        v[90 + k:93 + k, 96:98, 7:10] = 7                                                   # pedestrian
        v[140:150, 100:104, 7:10] = 10
        v[:, 20:40, 6] = 14; v[:, 20:40, 7:12] = 16
        gts.append(v)
        p = v.copy()
        flip = rng.rand(*GRID) < 0.03
        p[flip & (v == EMPTY)] = 15
        if k >= lead:                                                                         # blackout: moving car drifts a bit
            p[cx:cx + 8, 104:109, 7:10] = EMPTY; p[cx - 2 * (k - lead + 1):cx + 8 - 2 * (k - lead + 1), 104:109, 7:10] = 4
        preds.append(p)
        im = np.zeros((900, 1600, 3), np.uint8); im[:] = (140 + 5 * k, 160, 180); cv2.circle(im, (800 + 20 * k, 500), 120, (50, 50, 200), -1)
        cams.append([im] * 6)
    return gts, preds, cams


def run_synthetic(out_dir, interp="hold"):
    os.makedirs(out_dir, exist_ok=True)
    lead, black, nk = 6, 4, 14
    gts, preds, cams = synthetic_scene(nk, lead, black)
    vr = VoxelRenderer()
    t0 = time.time()
    bases, phases = [], []
    hist = {n: [] for n in ("model", "ctrl", "warp", "frozen")}
    last_cams = None
    for k in range(nk):
        ph = phase_of(k, lead, black); phases.append(ph)
        if ph != "blackout": last_cams = cams[k]
        bases.append(render_keyframe(vr, last_cams, ph == "blackout", gts[k], preds[k]))
        m = frame_metrics(preds[k], gts[k])["miou"]
        hist["model"].append(m); hist["ctrl"].append(m + 0.02)
        hist["warp"].append(m - 0.05 if ph == "blackout" else float("nan")); hist["frozen"].append(m - 0.09 if ph == "blackout" else float("nan"))
    print("render %d keyframes: %.1fs" % (nk, time.time() - t0))
    meta = dict(name="synthetic-0001", why="synthetic test scene (boxes), layout check only")
    png = os.path.join(out_dir, "synthetic_check")
    os.makedirs(png, exist_ok=True)
    mp4 = os.path.join(out_dir, "synthetic.mp4")
    if shutil.which("ffmpeg"):
        vw = VideoWriter(mp4)
        vw.write(card(["Synthetic layout test", "not real data"], ["numpy/OpenCV renderer check"]), 10)
        write_scene(vw, bases, phases, hist, meta, 0, 1, lead, black, interp, png_dir=out_dir)
        vw.close()
        print("wrote", mp4, "%.2f MB, %d frames" % (os.path.getsize(mp4) / 1e6, vw.n))
    else:
        f = compose(bases[lead + 1], lead + 1, "blackout", 1, meta, hist, "scene 1/1: synthetic", nk, lead, black)
        cv2.imwrite(os.path.join(out_dir, "synthetic_blackout.png"), f)
        f = compose(bases[2], 2, "normal", 0, meta, hist, "scene 1/1: synthetic", nk, lead, black)
        cv2.imwrite(os.path.join(out_dir, "synthetic_normal.png"), f)
        print("no ffmpeg: wrote PNGs only")


# ----------------------------------------------------------------------------- model part (torch imported lazily)
def load_label(info, data_root="data/surroundocc"):
    arr = np.load(os.path.join(data_root, os.path.basename(info["lidar_path"]) + ".npy"))
    v = np.full(GRID, EMPTY, np.uint8)
    v[arr[:, 0], arr[:, 1], arr[:, 2]] = arr[:, 3]
    return v


def clean(o):
    if isinstance(o, float) and o != o:
        return None
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    return o


def yaw_of(l2g):
    return math.atan2(l2g[1, 0], l2g[0, 0])


def select_scenes(ds, n, lead, black, tail, forced=None):
    """Score val scenes on labels/poses in the blackout window and pick varied ones. No images, no model."""
    need = lead + black + tail
    rows = []
    for sc, infos in ds.nusc_infos.items():
        if len(infos) < need:
            continue
        pose = [ds.get_data_info(infos[i])["lidar2global"] for i in range(lead - 1, lead + black)]
        dist = float(np.linalg.norm(pose[-1][:3, 3] - pose[0][:3, 3]))
        dyaw = abs(math.degrees(math.atan2(math.sin(yaw_of(pose[-1]) - yaw_of(pose[0])), math.cos(yaw_of(pose[-1]) - yaw_of(pose[0])))))
        cnt = np.zeros(18)
        for i in range(lead, lead + black):
            arr = np.load(os.path.join("data/surroundocc", os.path.basename(infos[i]["lidar_path"]) + ".npy"))
            cnt += np.bincount(arr[:, 3].astype(np.int64), minlength=18)[:18]
        cnt /= black
        rows.append(dict(name=sc, n=len(infos), dist_m=dist, dyaw_deg=dyaw, cars=float(cnt[[3, 4, 10]].sum()), peds=float(cnt[7]), others=float(cnt[[2, 6, 9]].sum())))
    picks = []
    if forced:
        for sc in forced:
            r = next(r for r in rows if r["name"] == sc)
            picks.append((r, "chosen by user"))
    def best(key, why, cond):
        c = [r for r in rows if cond(r) and r["name"] not in [p[0]["name"] for p in picks]]
        if c:
            r = max(c, key=lambda r: r[key]); picks.append((r, why))
    best("cars", "busy city street: many cars around", lambda r: r["dist_m"] >= 6)
    best("dyaw_deg", "the car is turning while the cameras are off", lambda r: r["dist_m"] >= 4 and r["dyaw_deg"] <= 90)
    best("peds", "pedestrians near the car", lambda r: r["dist_m"] >= 4)
    return rows, picks[:n]


class Hooked:
    """Counts backbone calls so blackout can prove that the image network never ran."""
    def __init__(self, model):
        self.calls = 0
        model.backbone.register_forward_hook(lambda m, i, o: setattr(self, "calls", self.calls + 1))


def build_model(repo, cfg_path, ckpt):
    import torch
    sys.path.insert(0, repo); os.chdir(repo)
    from mmengine import Config
    from mmengine.runner import set_random_seed
    import warnings; warnings.filterwarnings("ignore")
    cfg = Config.fromfile(cfg_path)
    set_random_seed(cfg.seed)
    torch.backends.cudnn.benchmark = True
    from model import build_model as bm
    model = bm(cfg.model)
    sd = torch.load(ckpt, map_location="cpu")
    sd = sd.get("state_dict", sd)
    sd = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
    res = model.load_state_dict(sd, strict=False)
    pn = {n for n, _ in model.named_parameters()}
    miss = [k for k in res.missing_keys if k in pn]
    print("ckpt loaded: missing params %d, unexpected %d" % (len(miss), len(res.unexpected_keys)))
    if miss:
        raise SystemExit("checkpoint does not match model, missing: %s" % miss[:5])
    return cfg, model.cuda().eval()


def mute_fill(anchor, fill_num, sem_start=11, sem_dim=17):
    if fill_num and fill_num > 0:
        anchor[:, -fill_num:, sem_start:sem_start + sem_dim] = -20.0       # softplus(-20) ~ 2e-9 => contributes nothing


def muted(anchor, fill_num):
    """mute_fill on a COPY (autograd-safe: the FRONT_CAM_DROP training backpropagates through step_blackout; same values as the in-place version)."""
    if fill_num and fill_num > 0:
        anchor = anchor.clone(); mute_fill(anchor, fill_num)
    return anchor


def step_normal(model, imgs, metas, label, history):
    return model(imgs=imgs, metas=metas, label=label, history_anchor=history)


def step_blackout(model, metas, label, history, mode="zero_feat"):
    """BLACKOUT step (see module docstring). No images, backbone/neck untouched.
    mode="zero_feat" (this function's own body, kept as the reference and used by training): deformable image sampling replaced by zeros through the output projection.
    mode="memory" / "memory_noffn" (blackout_lib.py, the fair memory test, default of the eval and the demo): the image branch is removed, only warp + spconv/ffn/norm/refine run."""
    if mode != "zero_feat":
        import blackout_lib
        return blackout_lib.step(model, metas, label, history, mode)
    import torch
    prev_anchor, inst = history[:2]      # history may carry a 3rd element (slot age) when FRONT_RESEED_FRAC / FRONT_HIST_GATE are on
    pred_anchor, inst = model.future_decoder(prev_anchor, metas, inst)      # ego-motion alignment (+ prior fill of new area)
    fill = metas[0]["fill_num"]
    pred_anchor = muted(pred_anchor, fill)
    patched = []
    for layer in model.encoder.layers:
        if layer.__class__.__name__ == "DeformableFeatureAggregation":
            def fwd(instance_feature, anchor, anchor_embed, feature_maps, metas_, _l=layer, _i=len(patched)):
                feats = torch.zeros(instance_feature.shape[0], instance_feature.shape[1], _l.embed_dims,
                                    device=instance_feature.device, dtype=instance_feature.dtype)
                cm = getattr(model, "cam_missing", None)      # FRONT_CAM_MISSING_EMB=1: learned 'camera is off' vector per DFA layer (zero-init => exactly the all-zero evidence above)
                if cm is not None: feats = feats + cm[_i].to(feats.dtype)
                out = _l.proj_drop(_l.output_proj(feats))                   # image evidence = all-zero feature map
                return torch.cat([out, instance_feature], dim=-1) if _l.residual_mode == "cat" else out + instance_feature
            layer.forward = fwd; patched.append(layer)
    try:
        anchor, inst = model.encoder(pred_anchor, inst, None, metas)
    finally:
        for l in patched:
            del l.forward
    anchor = [muted(a, fill) for a in anchor]
    out = {"history_anchor": [anchor[-1].unsqueeze(0).detach(), inst.unsqueeze(0).detach()]}
    anchors = torch.stack(anchor, dim=1)
    label = label.repeat(1, anchors.shape[1], 1, 1, 1)
    return model.head(anchors=anchors, label=label, output_dict=out)


def clone_hist(h):
    return [x.clone() for x in h]


def run_scene(model, hook, ds, wrapper, scene, meta, args, vr):
    import torch
    from concurrent.futures import ThreadPoolExecutor
    lead, black, tail = args.lead, args.black, args.tail
    nk = lead + black + tail
    ds.scene_names = [scene]; ds.scene_name_table, ds.scene_idx_table = ds.get_scene_index(scene)
    infos = ds.nusc_infos[scene]
    dummy = torch.full((1, 1) + GRID, EMPTY, dtype=torch.long).cuda()          # models never see the real label
    pool = ThreadPoolExecutor(1)

    def load(j):
        imgs, mts, _ = wrapper[j]
        return torch.from_numpy(imgs[0])[None], mts[0][0]
    def raw_cams(j):
        di = ds.get_data_info(infos[j])
        byname = {}
        for p in di["img_filename"]:
            nm = [c for c in CAM_ORDER if "__" + c + "__" in p][0]
            byname[nm] = cv2.imread(p)
        return [byname[c] for c in CAM_ORDER]

    fut = pool.submit(load, 0)
    hist_main = hist_ctrl = None
    prev_l2g = None
    pred_last_normal = None; l2g_last_normal = None
    rows, bases, phases = [], [], []
    series = {n: [] for n in ("model", "ctrl", "warp", "frozen")}
    last_cams = None
    t0 = time.time()
    for k in range(nk):
        ph = phase_of(k, lead, black); phases.append(ph)
        imgs, meta_d = fut.result()
        if k + 1 < nk:
            fut = pool.submit(load, k + 1)                                         # prefetch (images are only USED by control in blackout)
        di = ds.get_data_info(infos[k]); l2g = di["lidar2global"]
        gt = load_label(infos[k])
        metas = [meta_d]
        if prev_l2g is not None:
            meta_d["lidar2global"] = [prev_l2g, l2g]
        np.random.seed(1000 + k)
        with torch.no_grad():
            if ph == "blackout":
                calls0 = hook.calls
                out_m = step_blackout(model, metas, dummy, hist_main)
                assert hook.calls == calls0, "backbone ran during blackout!"
                np.random.seed(1000 + k)
                meta_c = dict(meta_d); out_c = step_normal(model, imgs.cuda(), [meta_c], dummy, hist_ctrl)
                hist_ctrl = out_c["history_anchor"]
            else:
                if ph == "tail" and k == lead + black:
                    pass                                                           # main stream re-locks with cameras from its own (self-made) history
                out_m = step_normal(model, imgs.cuda(), metas, dummy, hist_main)
                if ph == "normal":
                    hist_ctrl = clone_hist(out_m["history_anchor"])
                else:
                    meta_c = dict(meta_d); np.random.seed(1000 + k)
                    out_c = step_normal(model, imgs.cuda(), [meta_c], dummy, hist_ctrl); hist_ctrl = out_c["history_anchor"]
        hist_main = out_m["history_anchor"]
        pred = out_m["ce_input"].argmax(dim=1)[0].cpu().numpy().astype(np.uint8)
        pred_c = (out_c["ce_input"].argmax(dim=1)[0].cpu().numpy().astype(np.uint8) if ph != "normal" else pred)
        rec = dict(k=k, t=k * 0.5, phase=ph, frame_token=infos[k]["token"])
        mm = frame_metrics(pred, gt); mc = frame_metrics(pred_c, gt)
        for key, v in mm.items(): rec["model_" + key] = v
        for key, v in mc.items(): rec["ctrl_" + key] = v
        if ph == "blackout":
            mw = frame_metrics(egowarp(pred_last_normal, l2g_last_normal, l2g, vr.centres), gt)
            mf = frame_metrics(pred_last_normal, gt)
            for key, v in mw.items(): rec["warp_" + key] = v
            for key, v in mf.items(): rec["frozen_" + key] = v
        else:
            if ph == "normal":
                pred_last_normal, l2g_last_normal = pred, l2g
            for key in ("miou", "miou_dyn", "iou_geo"):
                rec["warp_" + key] = None; rec["frozen_" + key] = None
        rows.append(rec)
        for n in series:
            v = rec.get(n + "_miou"); series[n].append(float("nan") if v is None else v)
        if ph != "blackout":
            last_cams = raw_cams(k)
        bases.append(render_keyframe(vr, last_cams, ph == "blackout", gt, pred))
        prev_l2g = l2g
        print("[%s] k=%2d %-8s model %.3f ctrl %.3f warp %s frozen %s  (%.0fs)" % (scene, k, ph, rec["model_miou"], rec["ctrl_miou"],
              "%.3f" % rec["warp_miou"] if rec["warp_miou"] is not None else " -- ", "%.3f" % rec["frozen_miou"] if rec["frozen_miou"] is not None else " -- ", time.time() - t0), flush=True)
    return rows, bases, phases, series


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo"); ap.add_argument("--config", default="config/nusc_surroundocc_stream_eval.py")
    ap.add_argument("--ckpt", default="out/ckpt_stream.pth"); ap.add_argument("--out", default="/content/gw_out/demo")
    ap.add_argument("--drive-out", default=None); ap.add_argument("--scenes", default=None, help="comma list of val scene names (override auto pick)")
    ap.add_argument("--n-scenes", type=int, default=3)
    ap.add_argument("--lead", type=int, default=20); ap.add_argument("--black", type=int, default=6); ap.add_argument("--tail", type=int, default=6)
    ap.add_argument("--interp", choices=["hold", "blend"], default="hold")
    ap.add_argument("--synthetic", default=None, help="renderer/layout test without torch: output dir")
    a = ap.parse_args()
    if a.synthetic:
        return run_synthetic(a.synthetic, a.interp)
    assert shutil.which("ffmpeg"), "ffmpeg missing"
    os.makedirs(a.out, exist_ok=True)
    cfg, model = build_model(a.repo, a.config, a.ckpt)
    hook = Hooked(model)
    from dataset import OPENOCC_DATASET, OPENOCC_DATAWRAPPER
    dcfg = dict(cfg.val_dataset_config); dcfg["num_frames"] = 1; dcfg["scene_name"] = None
    ds = OPENOCC_DATASET.build(dcfg)
    wrapper = OPENOCC_DATAWRAPPER.build(cfg.val_wrapper_config, default_args={"in_dataset": ds})
    t0 = time.time()
    rows, picks = select_scenes(ds, a.n_scenes, a.lead, a.black, a.tail, a.scenes.split(",") if a.scenes else None)
    print("scene candidates: %d, picked: %s (%.0fs)" % (len(rows), [p[0]["name"] for p in picks], time.time() - t0))
    vr = VoxelRenderer()
    mp4 = os.path.join(a.out, "demo_v00.mp4")
    vw = VideoWriter(mp4)
    lead, black = a.lead, a.black
    vw.write(card(["A world model that keeps predicting", "when the cameras go dark"],
                  ["GaussianWorld (CVPR 2025) reproduction, V0.0: official streaming checkpoint on nuScenes val scenes it has never trained on.",
                   "The model builds a 3D map of what surrounds the car (3D occupancy) from 6 cameras. In each scene we switch the cameras OFF for %d seconds and give it only the car's own motion."
                   " Can it still keep the map alive and move the other vehicles? We compare with a baseline that only slides the old map along with the car (no object motion)." % (black // 2)]), 50)
    results = dict(meta=dict(gw_commit="b43629eaecffd5a7cbaac1a55517766e6263e4fc", ckpt=a.ckpt, config=a.config, lead=a.lead, black=a.black, tail=a.tail,
                             keyframe_hz=2, video_fps=10, interp=a.interp, metric="per-frame mIoU over classes 1..16 present in GT or prediction, GT label 0 ignored",
                             blackout="see demo_v00.py module docstring: ego-warp + encoder with zeroed image evidence, new-area Gaussians muted",
                             baselines=dict(warp="static-world: last pre-blackout prediction moved by ego pose only", frozen="last pre-blackout prediction copied unchanged (no motion at all)",
                                            ctrl="same model, cameras never switched off (reference)")),
                   selection=rows, scenes=[])
    for si, (r, why) in enumerate(picks):
        meta = dict(name=r["name"], why=why)
        frames, bases, phases, series = run_scene(model, hook, ds, wrapper, r["name"], meta, a, vr)
        write_scene(vw, bases, phases, series, meta, si, len(picks), lead, black, a.interp, png_dir=a.out)
        results["scenes"].append(dict(name=r["name"], why=why, stats=r, frames=frames, summary=summarize(frames, lead, black)))
        json.dump(clean(results), open(os.path.join(a.out, "demo_v00_metrics.json"), "w"), indent=1)
    agg = {}
    for ph in ("normal", "blackout", "tail"):
        agg[ph] = {key: float(np.nanmean([s["summary"][ph][key] if s["summary"][ph][key] is not None else np.nan for s in results["scenes"]]))
                   for key in results["scenes"][0]["summary"][ph]}
    results["aggregate"] = agg
    b = agg["blackout"]
    lines = ["Summary over %d scenes (per-frame mIoU, mean)" % len(picks),
             "cameras on, before blackout: model %.3f" % agg["normal"]["model_miou"],
             "BLACKOUT frames: model %.3f | slide-map-only %.3f | frozen %.3f | (reference with cameras %.3f)" % (b["model_miou"], b["warp_miou"], b["frozen_miou"], b["ctrl_miou"]),
             "BLACKOUT, moving objects only (cars, people...): model %.3f | slide-only %.3f | frozen %.3f" % (b["model_miou_dyn"], b["warp_miou_dyn"], b["frozen_miou_dyn"])]
    vw.write(card([lines[0]], lines[1:] + ["The model was never trained for camera-free prediction: this probes how much its learned motion propagation carries a scene on its own."]), 70)
    vw.close()
    json.dump(clean(results), open(os.path.join(a.out, "demo_v00_metrics.json"), "w"), indent=1)
    crf, mb = phone_copy(mp4, os.path.join(a.out, "demo_v00_phone.mp4"))
    print("video %.1f MB (%d frames); phone copy crf %d %.1f MB" % (os.path.getsize(mp4) / 1e6, vw.n, crf, mb))
    print("\n".join(lines))
    if a.drive_out:
        os.makedirs(a.drive_out, exist_ok=True)
        for fn in os.listdir(a.out):
            if fn.endswith((".mp4", ".json", ".png")):
                shutil.copy(os.path.join(a.out, fn), a.drive_out)
        print("copied to", a.drive_out)


if __name__ == "__main__":
    main()
