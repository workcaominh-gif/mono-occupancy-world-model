#!/usr/bin/env python3
"""Demo of Stage C on Stage B-fuse (12 fps video; the model runs at the 2 Hz keyframes, each result is held for 6 frames).
Per keyframe t of a val scene (causal: frames <= t only; the forecast also gets the true future ego plan = the 'action'):
  row 1 (prediction): fused map NOW (+ blue path ribbon = predicted ego path 0.5..3 s, white = real path) | forecast +1 s | +2 s | +3 s
  row 2 (truth)     : ground truth now | +1 s | +2 s | +3 s (front wedge)
  row 3: camera | brake bar (predicted risk of a pedal press in the next 0.5-2 s) next to the REAL pedal now and the real outcome | timeline over the scene.
usage: demo_stagec_fuse.py --ckpt SC.pth [--fuse-ckpt F.pth] --tag NAME [--scenes scene-0916,...] [--max-pos 20] (env of the box; cwd = GaussianWorld repo)"""
import argparse, datetime, json, math, os, shutil, sys, time
import numpy as np, cv2, torch
HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.dirname(HERE), HERE, os.getcwd()):
    if _p not in sys.path: sys.path.insert(0, _p)
import demo_v00 as dm
from demo_v00 import txt, wrap, BG
W, H = dm.W, dm.H
PAL = np.array([(60, 60, 60), (200, 120, 60), (60, 160, 230), (60, 200, 200), (130, 90, 200), (60, 60, 230), (230, 80, 160), (120, 220, 120), (230, 200, 60), (160, 160, 255),
                (255, 255, 255), (150, 150, 150), (100, 100, 100), (110, 130, 90), (90, 110, 70), (50, 150, 60), (200, 170, 120), (36, 32, 30)], np.uint8)   # BGR per class, 17 = empty
SC = 3.4

def bev(grid):
    """grid (X,Y,Z) class ids (box) -> BGR image (forward = up): colour of the highest non-empty voxel of each column"""
    g = torch.as_tensor(grid); occ = (g > 0) & (g < 17); zi = g.shape[2] - 1 - occ.flip(-1).float().argmax(-1)
    cls = torch.where(occ.any(-1), g.gather(-1, zi[..., None])[..., 0], torch.full_like(zi, 17)).numpy()
    img = PAL[cls].transpose(1, 0, 2)[::-1]; return cv2.resize(np.ascontiguousarray(img), None, fx=SC, fy=SC, interpolation=cv2.INTER_NEAREST)

def to_px(xy, box):
    ix = (np.asarray(xy)[..., 0] + 50) / 0.5 - box[0].start; iy = box[1].stop - (np.asarray(xy)[..., 1] + 50) / 0.5
    return np.stack([ix * SC, iy * SC], -1)

def ribbon(img, xy, box, col, width_m=1.8):
    pts = to_px(np.vstack([[0.0, 0.0], xy]), box); ov = img.copy()
    for a, b in zip(pts[:-1], pts[1:]): cv2.line(ov, tuple(int(v) for v in a), tuple(int(v) for v in b), col, int(width_m / 0.5 * SC), cv2.LINE_AA)
    cv2.addWeighted(ov, 0.6, img, 0.4, 0, img)

def panel(img, title, col=(230, 230, 230)):
    out = np.full((img.shape[0] + 24, img.shape[1], 3), BG, np.uint8); out[24:] = img; txt(out, title, 6, 17, 0.5, col, 1); return out

def bar(f, x, y, w, h, v, vmax, col, label, val):
    cv2.rectangle(f, (x, y), (x + w, y + h), (70, 64, 60), -1); cv2.rectangle(f, (x, y), (x + int(w * min(max(v / vmax, 0), 1)), y + h), col, -1)
    txt(f, label, x, y - 6, 0.5, (235, 235, 235), 1); txt(f, val, x + w + 10, y + h - 4, 0.55, col, 1)

def compose(R, k, meta, ctx):
    r = R[k]; f = np.empty((H, W, 3), np.uint8); f[:] = BG; cv2.rectangle(f, (0, 0), (W, 52), (70, 56, 40), -1)
    txt(f, "Stage C on Stage B-fuse: forecast + path + brake from the fused map (front camera only)", 14, 28, 0.8, (255, 255, 255), 2)
    txt(f, "%s | nuScenes val %s | keyframe %d/%d (2 Hz, shown at 12 fps) | causal: frames <= t; the forecast also gets the real future ego plan" % (ctx["tag"], meta["name"], k + 1, len(R)), 14, 46, 0.45, (220, 220, 220))
    cw = r["now"].shape[1]; x0 = 30; gap = (W - 2 * x0 - 4 * cw) // 3
    names = ["FUSED MAP NOW + path", "FORECAST +1 s", "FORECAST +2 s", "FORECAST +3 s"]; gts = ["TRUTH now", "TRUTH +1 s", "TRUTH +2 s", "TRUTH +3 s"]
    now = r["now"].copy(); ribbon(now, r["path"], ctx["box"], (255, 140, 0)); pts = to_px(r["gtpath"], ctx["box"])
    for a, b in zip(pts[:-1], pts[1:]): cv2.line(now, tuple(int(v) for v in a), tuple(int(v) for v in b), (255, 255, 255), 2, cv2.LINE_AA)
    for i, (im, nm) in enumerate(zip([now] + r["fc"], names)):
        pn = panel(im, nm, (255, 190, 90) if i == 0 else (120, 220, 255)); f[60:60 + pn.shape[0], x0 + i * (cw + gap):x0 + i * (cw + gap) + cw] = pn
    y2 = 60 + pn.shape[0] + 6
    for i, (im, nm) in enumerate(zip(r["gt"], gts)):
        pn = panel(im, nm, (150, 255, 150)); f[y2:y2 + pn.shape[0], x0 + i * (cw + gap):x0 + i * (cw + gap) + cw] = pn
    y3 = y2 + pn.shape[0] + 8; ch = H - y3 - 8; cam = r["cam"]; cw3 = int(ch * cam.shape[1] / cam.shape[0])
    f[y3:y3 + ch, x0:x0 + cw3] = cv2.resize(cam, (cw3, ch)); xb = x0 + cw3 + 30; wb = 360
    txt(f, "BRAKE (pedal press in the next 0.5-2 s)", xb, y3 + 14, 0.55, (255, 255, 255), 1)
    bar(f, xb, y3 + 50, wb, 22, r["brake"], 1.0, (255, 140, 0), "model risk", "%.2f" % r["brake"])
    bar(f, xb, y3 + 105, wb, 22, r["pedal"], 126.0, (80, 220, 90), "REAL pedal pressure now", "%.0f / 126" % r["pedal"])
    o = r["onset"]; txt(f, "real outcome (next 0.5-2 s): %s" % ("PEDAL PRESSED" if o == 1 else "no press" if o == 0 else "n/a (pedal already down / no CAN)"), xb, y3 + 160, 0.5, (80, 80, 255) if o == 1 else (220, 220, 220), 1)
    txt(f, "path L2 at 3 s: %.2f m (const-vel %.2f m)" % (r["l2_3"], r["l2_cv"]), xb, y3 + 190, 0.5, (235, 235, 235), 1); txt(f, "blue ribbon = model path, white line = real path", xb, y3 + 214, 0.5, (235, 235, 235), 1)
    # timeline
    xc = xb + wb + 120; wc = W - xc - 30; yc = y3 + 8; hc = ch - 24; n = len(R)
    cv2.rectangle(f, (xc, yc), (xc + wc, yc + hc), (50, 44, 40), -1); sx = lambda i: int(xc + 8 + (wc - 16) * i / max(n - 1, 1))
    for i, q in enumerate(R):
        if q["onset"] == 1: cv2.rectangle(f, (sx(i) - 5, yc + 2), (sx(i) + 5, yc + hc - 2), (60, 60, 150), -1)
    for key, col, mx in (("pedal", (80, 220, 90), 126.0), ("brake", (255, 140, 0), 1.0)):
        pts_ = np.array([[sx(i), int(yc + hc - 6 - (hc - 12) * min(q[key] / mx, 1))] for i, q in enumerate(R)], np.int32); cv2.polylines(f, [pts_], False, col, 2, cv2.LINE_AA)
    cv2.line(f, (sx(k), yc), (sx(k), yc + hc), (255, 255, 255), 1)
    txt(f, "timeline: model risk (blue) | real pedal (green) | red = a press starts in the next 0.5-2 s", xc, yc + hc + 16, 0.42, (190, 190, 190))
    return f

@torch.no_grad()
def collect(stageA, fuse, sc, loader, dev, box, max_pos, S, CF, FL, can_dir):
    R = []; meta = None
    for imgs, metas, label in loader:
        imgs, label = imgs.to(dev), label.to(dev); n, masks, l2g, tg = CF.clip_inputs(metas, label, dev, 1.5, can_dir); sn = metas[0][0][0]["scene_name"]
        ts = tg["t"][:max_pos]
        for i, Fb in CF.run_states(stageA, fuse, imgs, metas, label, masks, l2g, max(ts), box, set(ts)):
            j = tg["t"].index(i); Fm = CF.mask_state(Fb, masks[i][box]); ego = S.to_t(tg["ego"][j], dev); plan = S.to_t(tg["plan"][j], dev)
            pp, bl = sc.decide(Fm, ego, box); fa = sc.forecast(Fm, CF.plan_poses_list(l2g, i), plan, ego, box, src_mask=masks[i][box], tgt_masks=[masks[i + k][box] for k in S.HK])
            mk = lambda idx: masks[idx][box]; wedge = lambda g, idx: torch.where(mk(idx), g, torch.full_like(g, 17)).cpu().numpy()
            gt = [bev(wedge(label[0, i].long()[box], i))] + [bev(wedge(label[0, i + kk].long()[box], i + kk)) for kk in S.HK]
            path = pp[0].cpu().numpy(); gp = tg["path"][j]; pcv = tg["path_cv"][j]; cam = cv2.imread(metas[0][i][0]["img_path"]) if "img_path" in metas[0][i][0] else None
            cam = cv2.resize(cam, (640, 360)) if cam is not None else np.zeros((360, 640, 3), np.uint8)
            R.append(dict(now=bev(wedge(Fm.argmax(0), i)), fc=[bev(wedge(fa[h].argmax(0), i + kk)) for h, kk in enumerate(S.HK)], gt=gt, path=path, gtpath=gp, cam=cam,
                          brake=float(torch.sigmoid(bl)[0]), pedal=float(tg["pedal_now"][j]), onset=int(tg["brake_onset"][j]), l2_3=float(np.linalg.norm(path[5] - gp[5])), l2_cv=float(np.linalg.norm(pcv[5] - gp[5]))))
        meta = dict(name=sn); break
    return R, meta

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", required=True); ap.add_argument("--fuse-ckpt", default=None); ap.add_argument("--tag", required=True)
    ap.add_argument("--stagea-ckpt", default="work/runs/front_r50_stageA/stageA/best.pth"); ap.add_argument("--stagea-config", default="/content/wm0/front/config_front_cached.py")
    ap.add_argument("--config", default="/content/wmFix/front/config_front_r50_stream.py"); ap.add_argument("--scenes", default="scene-0916"); ap.add_argument("--max-pos", type=int, default=20)
    ap.add_argument("--out", default="/content/front_demo_out"); ap.add_argument("--drive-out", default="work/videos"); ap.add_argument("--no-drive", action="store_true")
    ap.add_argument("--cache", default="/content/cache"); ap.add_argument("--gpu-frac", type=float, default=0.0); ap.add_argument("--can-dir", default=None); ap.add_argument("--work", default="/dev/shm/c2/demo"); ap.add_argument("--C", type=int, default=32)
    a = ap.parse_args(); assert shutil.which("ffmpeg")
    if a.can_dir: os.environ["STAGEC_CAN_DIR"] = a.can_dir
    if a.gpu_frac: torch.cuda.set_per_process_memory_fraction(a.gpu_frac)
    import warnings; warnings.filterwarnings("ignore"); sys.path.insert(0, os.getcwd())
    import front_lib, fuse_lib as FL, stagec_lib as S, stagec_fuse_lib as CF
    from mmengine import Config
    dev = torch.device("cuda"); front_lib.install_cache(a.cache, 0.5); cfg = Config.fromfile(a.config)
    c = torch.load(a.ckpt, map_location="cpu") if a.ckpt != "init" else None; fuse_ck = a.fuse_ckpt or c["fuse_ckpt"]; step = c["step"] if c else 0
    stageA, fuse, info = CF.load_stack(cfg, a.stagea_ckpt, a.stagea_config, fuse_ck, dev); sc = CF.StageCFuse(C=c["C"] if c else a.C, gate=bool(c.get("gate", False)) if c else False).to(dev).eval()
    if c: sc.load_state_dict(c["net"])
    box = FL.get_box(); tag = a.tag if a.tag.endswith("12fps") else a.tag + "_12fps"; out = os.path.join(a.out, tag); os.makedirs(out, exist_ok=True); os.makedirs(a.work, exist_ok=True)
    mp4 = os.path.join(out, "demo_stagec_fuse_%s.mp4" % tag); vw = dm.VideoWriter(mp4, fps=12); ctx = dict(tag=tag, box=box); summ = []
    vw.write(dm.card(["Stage C on Stage B-fuse: forecast, path, brake", "from the fused 3D map"],
                     ["Frozen Stage A + the learned fusion give the current map. A learned dynamics block slides it forward by the planned ego motion and corrects it to predict +1/+2/+3 s. Path and brake heads read only the current map and the past ego state. StageC checkpoint %s, step %s." % (os.path.basename(a.ckpt), step),
                      "Row 1 prediction, row 2 truth (front wedge). Blue ribbon = predicted ego path, white = real path. Brake bar = predicted risk of a pedal press in the next 0.5-2 s, beside the real pedal. The model runs at 2 Hz (keyframes), held for 6 frames at 12 fps. nuScenes val scenes, never trained on."]), 48)
    for si, sn in enumerate(a.scenes.split(",")):
        sub = CF.sub_imageset(cfg, 1, a.work + "/sub_%d.pkl" % si, [sn]); loader = CF.make_loader(cfg, False, workers=2, imageset=sub); t0 = time.time()
        R, meta = collect(stageA, fuse, sc, loader, dev, box, a.max_pos, S, CF, FL, a.can_dir); print("[%s] %d positions %.0fs" % (sn, len(R), time.time() - t0), flush=True)
        for k in range(len(R)): vw.write(compose(R, k, meta, ctx), 6)
        summ.append(dict(scene=sn, positions=len(R), path_l2_3s=float(np.mean([q["l2_3"] for q in R])), const_vel_l2_3s=float(np.mean([q["l2_cv"] for q in R])), brake_max=float(max(q["brake"] for q in R))))
    vw.close(); json.dump(dict(ckpt=a.ckpt, step=step, scenes=summ), open(os.path.join(out, "demo_stagec_fuse_%s_metrics.json" % tag), "w"), indent=1)
    crf, mb = dm.phone_copy(mp4, os.path.join(out, "demo_stagec_fuse_%s_phone.mp4" % tag)); print("video %d frames, phone crf %d %.1f MB" % (vw.n, crf, mb), flush=True)
    if not a.no_drive:
        day = (datetime.datetime.utcnow() + datetime.timedelta(hours=7)).strftime("%Y-%m-%d"); os.makedirs(a.drive_out, exist_ok=True)
        base = "%s_v0-front-r50-stagec-fuse-%s_nuscenes-forecast-demo" % (day, tag.lower().replace("_", "-"))
        for src, suf in ((mp4, ""), (os.path.join(out, "demo_stagec_fuse_%s_phone.mp4" % tag), "_phone")): shutil.copy(src, os.path.join(a.drive_out, base + suf + ".mp4")); print("copied", base + suf + ".mp4", flush=True)

if __name__ == "__main__": main()
