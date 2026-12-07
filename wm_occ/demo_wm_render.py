#!/usr/bin/env python3
"""Render the 12 fps demo videos from demo_wm_gen.py pickles. 2 Hz keyframes, each shown for 6 frames (12 fps). Top-down BEV (highest occupied voxel per column, demo_v00 palette).
usage: demo_wm_render.py OUTDIR MODE(gt|cam) DRIVE_DIR DAY [TAG] [--ft] [--ckpt NAME]
  TAG is appended to the input name in the file name (e.g. finetuned-v2). --ft = forecaster fine-tuned on our camera maps (caption). --ckpt overrides the checkpoint name in the header.
Orientation: grids are [x, y, z] in the LIDAR_TOP frame (x = right, y = forward, 0.5 m, 50 m each way; verified with front_mask.npy: the wedge spans y 102..199). Every panel is drawn forward = UP, right = right."""
import os, sys, pickle, shutil, cv2, numpy as np
sys.path.insert(0, "/content/wmFuse"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import demo_v00 as dm
from demo_v00 import txt, wrap, BG, PALETTE, CLASS_NAMES
W, H = 1920, 1080; TITLE_H = 64; LEFT = 560; PS = 440
MODEL, PWC, CLC = (80, 230, 90), (0, 165, 255), (190, 190, 190)

def colour(b, S, ego=True):
    img = np.empty(b.shape + (3,), np.uint8); img[:] = (28, 24, 22); m = b > 0; img[m] = PALETTE[b[m]]
    img = img.transpose(1, 0, 2)[::-1]; img = cv2.resize(np.ascontiguousarray(img), (S, S), interpolation=cv2.INTER_NEAREST)
    if ego:
        c = S // 2; tri = np.array([[c, c - 12], [c - 8, c + 9], [c, c + 4], [c + 8, c + 9]], np.int32)   # arrow pointing UP (forward)
        cv2.fillPoly(img, [tri], (255, 255, 255)); cv2.polylines(img, [tri], True, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.circle(img, (c, c), S // 2 * 25 // 50, (70, 70, 70), 1, cv2.LINE_AA)
    return img

def panel(f, b, x, y, S, label, col=(235, 235, 235), sub=None):
    f[y + 22:y + 22 + S, x:x + S] = colour(b, S); txt(f, label, x + 4, y + 16, 0.5 if S > 300 else 0.42, col, 1)
    if sub: txt(f, sub, x + 4, y + 22 + S - 6, 0.42, (240, 240, 240), 1)

def legend(f, x, y):
    for i in range(16):
        cx = x + (i % 2) * 135; cy = y + (i // 2) * 17
        cv2.rectangle(f, (cx, cy), (cx + 10, cy + 10), PALETTE[i + 1].tolist(), -1); txt(f, CLASS_NAMES[i + 1], cx + 15, cy + 10, 0.36, (225, 225, 225))

def compose(mode, rec, sc, si, ns, step, nk, ft=False, ckpt=None):
    cam = mode == "cam"; f = np.empty((H, W, 3), np.uint8); f[:] = BG
    cv2.rectangle(f, (0, 0), (W, TITLE_H), (70, 56, 40), -1)
    txt(f, "Occupancy forecast: 4 past keyframes (2 s) -> next 6 keyframes (+0.5 ... +3 s), VAE + latent forecaster", 14, 26, 0.7, (255, 255, 255), 2)
    t = rec["t"]; txt(f, "scene %d/%d: %s  |  nuScenes val  |  keyframe %d (2 Hz, shown 6 frames = 12 fps)  |  forecaster step %s%s" % (si + 1, ns, sc["name"], t, step, ("  |  ckpt " + ckpt) if ckpt else ""), 14, 52, 0.46, (220, 220, 220))
    im = cv2.imread(rec["cam"]); im = cv2.resize(im, (LEFT, 315), interpolation=cv2.INTER_AREA) if im is not None else np.zeros((315, LEFT, 3), np.uint8)
    f[TITLE_H:TITLE_H + 315, 0:LEFT] = im; cv2.rectangle(f, (0, TITLE_H), (170, TITLE_H + 26), (40, 34, 30), -1); txt(f, "front camera, now", 6, TITLE_H + 18, 0.5, (255, 255, 255), 1)
    y0 = TITLE_H + 322; S2 = 270
    panel(f, rec["gt_now"], 0, y0, S2, "TRUE map now", (235, 235, 235))
    if cam: panel(f, rec["in_now"], S2 + 10, y0, S2, "MODEL INPUT now (camera)", (150, 255, 150))
    else: legend(f, S2 + 14, y0 + 30); txt(f, "top-down view, car at centre,", S2 + 14, y0 + 190, 0.4, (200, 200, 200)); txt(f, "forward = up, 50 m each way", S2 + 14, y0 + 206, 0.4, (200, 200, 200))
    y1 = y0 + 22 + S2 + 8
    panel(f, rec["cl6"], 0, y1, 210, "copy-last, +3 s", CLC); panel(f, rec["pw6"], 220, y1, 210, "plan-warp, +3 s", PWC)
    # running metrics (+3 s)
    r = rec["run6"]; pre = "wedge" if cam else "full"; yy = y1 + 22 + 210 + 20
    txt(f, "running %s mIoU / IoU at +3 s (%s):" % ("front-wedge" if cam else "full-grid", "this scene so far"), 4, yy, 0.46, (255, 255, 255), 1); yy += 22
    for nm, key, col in (("model", "model", MODEL), ("plan-warp", "plan_warp", PWC), ("copy-last", "copy_last", CLC)):
        txt(f, "%-10s %5.1f / %5.1f" % (nm, r[key][pre + "_miou"], r[key][pre + "_iou"]), 4, yy, 0.55, col, 1); yy += 22
    # forecast columns
    X0 = LEFT + 6; PSZ = PS
    for j, hz in enumerate(("+1 s", "+2 s", "+3 s")):
        x = X0 + j * (PSZ + 8)
        panel(f, rec["fc"][j], x, TITLE_H + 4, PSZ, "MODEL forecast %s" % hz, MODEL)
        panel(f, rec["gt"][j], x, TITLE_H + 4 + 22 + PSZ + 6, PSZ, "TRUE map at %s" % hz, (235, 235, 235))
    yb = TITLE_H + 4 + 2 * (22 + PSZ + 6) + 4
    if cam:
        c1 = "Model input: our own camera-based maps (front camera only)."
        c2 = ("Forecaster fine-tuned on our camera maps (Stage B-fuse, wedge only, empty elsewhere). Scored on the front wedge." if ft else "Forecaster trained on true maps, reads our Stage B-fuse maps (wedge only, empty elsewhere). Scored on the front wedge.")
        if ft: c1 += " Forecaster fine-tuned on our camera maps."
    else:
        c1 = "Model input: true past 3D maps (paper protocol)."; c2 = "Scores on the full 100 m x 100 m grid. Forecast = the model's map; TRUE = what the lidar labels show at that time."
    txt(f, c1, X0, yb + 14, 0.62, (255, 255, 255), 2); txt(f, "Future ego motion is given to the model (action-conditioned)", X0, yb + 36, 0.5, (120, 220, 255), 1)
    wrap(f, c2, X0 + 640, yb + 8, W - X0 - 650, 0.4, (200, 200, 200), 17) if False else txt(f, c2[:120], X0, yb + 54, 0.4, (200, 200, 200))
    return f

def main():
    av = [x for x in sys.argv[1:] if not x.startswith("--")]; ft = "--ft" in sys.argv; ckpt = sys.argv[sys.argv.index("--ckpt") + 1] if "--ckpt" in sys.argv else None
    if ckpt: av.remove(ckpt)
    out, mode, drive, day = av[:4]; tag = av[4] if len(av) > 4 else ""; D = pickle.load(open(os.path.join(out, mode + ".pkl"), "rb")); cam = mode == "cam"
    name = ("gt-input" if not cam else "camera-input") + ("-" + tag if tag else ""); ckpt = ckpt or D.get("ckpt"); mp4 = os.path.join(out, "%s_v0-wm-occ-forecast-%s_nuscenes-demo.mp4" % (day, name)); vw = dm.VideoWriter(mp4, fps=12)
    order = ["scene-0916", "scene-0796", "scene-0103"]; sc_by = {s["name"]: s for s in D["scenes"]}; scs = [sc_by[n] for n in order if n in sc_by]
    if cam: l1 = ["Camera input (real setting%s)" % (", fine-tuned forecaster" if ft else ", zero-shot"), "Model input: our own camera-based maps (front camera only)." + (" Forecaster fine-tuned on our camera maps." if ft else "")]
    else: l1 = ["GT input (paper protocol)", "Model input: true past 3D maps (paper protocol)."]
    sub = ["Top-down occupancy view (car at the centre, forward = up). Given the last 4 keyframes (2 s) and the future ego motion, the model forecasts the next 6 keyframes (+0.5 s ... +3 s). Compare each forecast with the TRUE map at that time.",
           "Future ego motion is given to the model (action-conditioned). Forecaster checkpoint %s step %s. nuScenes val scenes. 12 fps video: keyframes at 2 Hz, each shown for 6 frames." % (ckpt or "", D["step"])]
    if cam: sub.insert(1, "Its history is our Stage B-fuse camera map: front-wedge voxels hold the predicted class, every voxel outside the wedge is empty. " + ("The forecaster was fine-tuned on such camera maps." if ft else "The forecaster was trained on true maps only, no retraining."))
    vw.write(dm.card(l1, sub), 60)
    for si, sc in enumerate(scs):
        vw.write(dm.card(["Scene %d of %d" % (si + 1, len(scs)), sc["name"]], [l1[1]]), 18); nk = len(sc["recs"])
        for rec in sc["recs"]:
            b = compose(mode, rec, sc, si, len(scs), D["step"], nk, ft, ckpt).tobytes()
            for _ in range(6): vw.p.stdin.write(b); vw.n += 1
    fin = D["final"]; pre = "wedge" if cam else "full"; lines = []
    for h in ("+0.5s", "+1s", "+1.5s", "+2s", "+2.5s", "+3s"):
        if h not in fin["model"]: continue
        lines.append("%s   " % h + "   |   ".join("%s mIoU %.1f IoU %.1f" % (n, fin[k][h][pre + "_miou"], fin[k][h][pre + "_iou"]) for n, k in (("model", "model"), ("plan-warp", "plan_warp"), ("copy-last", "copy_last"))))
    vw.write(dm.card(["Summary over %d scenes (%s)" % (len(scs), "front wedge" if cam else "full grid"), l1[1]], lines), 72)
    vw.close(); ph = mp4.replace(".mp4", "_phone.mp4"); crf, mb = dm.phone_copy(mp4, ph)
    print("video %.1f MB, %d frames; phone crf %d %.1f MB" % (os.path.getsize(mp4) / 1e6, vw.n, crf, mb))
    os.makedirs(drive, exist_ok=True)
    for s in (mp4, ph): shutil.copy(s, drive); print("copied", os.path.join(drive, os.path.basename(s)))
main()
