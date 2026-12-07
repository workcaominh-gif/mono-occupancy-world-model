#!/usr/bin/env python3
"""Stage C HUD demo: our front-camera world model forecasts the road 1/2/3 s ahead, plans the ego path and rates the brake risk.
Reuses demo_front.py / demo_v00.py rendering (panel styles, lidar->display axis, top-down comparison map, video writer, phone copy).
Layout 1920x1080: top-left real CAM_FRONT | top-middle top-down map NOW with the predicted PATH RIBBON (blue; thin white dots = what the car really did)
| top-right predicted BRAKE-PEDAL probability bar next to the REAL pedal pressure (CAN bus) | bottom: occupancy forecast at +1 s, +2 s, +3 s (model vs the real map at that time, with copy-last for reference).
Keyframes are 2 Hz and each is held 6 video frames -> 12 fps = real time. Everything shown at time t uses frames <= t; ONLY the forecast panels use
the future ego poses as their plan input (labelled on screen). Output: DATE_v0-front-stagec_TAG_forecast-path-brake-demo[_phone].mp4 (date GMT+7).
Renderer test with no model/data:  python demo_stagec.py --synthetic OUTDIR
Real (cwd = GaussianWorld repo, venv python):  python demo_stagec.py --ckpt STAGEC.pth --cache DIR --tag NAME [--scenes 3] [--out DIR] [--no-drive]"""
import argparse, datetime, json, os, shutil, sys, time
import numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.dirname(HERE), HERE): sys.path.insert(0, _p)
import demo_v00 as dm
import demo_front as df
import stagec_lib as S
from demo_v00 import txt, wrap, center_text, BG, EMPTY
W, H = dm.W, dm.H; TITLE_H = 56; FPS = 12; HOLD = 6
C_RIBBON = (255, 120, 20)          # BGR: blue
BEV_N = 500; BEV_F = 440


def draw_ribbon(img, path, size, color=C_RIBBON, width_m=2.0, truth=None):
    """path (n,2) lidar xy (x right, y forward, metres) from the ego at the image centre; 100 m across `size` px."""
    s = size / 100.0; cx = cy = size // 2
    pts = np.array([[cx, cy - 2.0 * s]] + [[cx + x * s, cy - y * s] for x, y in path], np.float32)
    ov = img.copy(); w = max(3, int(width_m * s))
    for i in range(len(pts) - 1):
        cv2.line(ov, tuple(np.int32(pts[i])), tuple(np.int32(pts[i + 1])), color, w, cv2.LINE_AA)
    cv2.addWeighted(ov, 0.6, img, 0.4, 0, img)
    cv2.polylines(img, [np.int32(pts)], False, (255, 200, 120), 2, cv2.LINE_AA)
    if truth is not None:
        for x, y in truth: cv2.circle(img, (int(cx + x * s), int(cy - y * s)), 3, (255, 255, 255), -1, cv2.LINE_AA)
    return img


def small_panel(img, title, w, h, color=(255, 255, 255)):
    out = np.empty((h, w, 3), np.uint8); out[:] = BG; hh = min(img.shape[0], h - df.LAB_H); x0 = (w - img.shape[1]) // 2
    out[df.LAB_H:df.LAB_H + hh, x0:x0 + img.shape[1]] = img[:hh]
    cv2.rectangle(out, (0, 0), (w, df.LAB_H), (60, 52, 48), -1); txt(out, title, 8, 20, 0.52, color, 1); return out


def brake_hud(p, truth, pedal, a_now, speed, w, h, label="onset"):
    """Predicted brake probability bar (top) next to the REAL pedal pressure bar (bottom, CAN bus brake pressure 0..30, marks at the onset and strong
    thresholds). truth: 1 / 0 / None (None = label ignored here: no CAN data or pedal already down). pedal: raw pressure now or None (no CAN)."""
    out = np.empty((h, w, 3), np.uint8); out[:] = BG
    cv2.rectangle(out, (0, 0), (w, df.LAB_H), (60, 52, 48), -1); txt(out, "BRAKE PEDAL AHEAD (0.5-2 s)", 8, 20, 0.56)
    bx, by, bw, bh = 40, 60, w - 80, 40
    cv2.rectangle(out, (bx, by), (bx + bw, by + bh), (70, 70, 70), 2)
    col = (80, 200, 80) if p < 0.33 else (0, 200, 255) if p < 0.66 else (60, 60, 255)
    cv2.rectangle(out, (bx + 2, by + 2), (bx + 2 + int((bw - 4) * p), by + bh - 2), col, -1)
    cv2.line(out, (bx + bw // 2, by - 6), (bx + bw // 2, by + bh + 6), (255, 255, 255), 2)
    txt(out, "model: %d%% pedal press coming" % round(100 * p), bx, by + bh + 28, 0.62, col, 1)
    y = by + bh + 70; txt(out, "REAL pedal pressure now (CAN bus)", bx, y, 0.5, (210, 210, 210), 1); y += 10
    pmax = 30.0; v = 0.0 if pedal is None else float(pedal); pc = (170, 170, 170) if pedal is None else ((60, 60, 255) if v >= S.STRONG_THR else (0, 200, 255) if v >= S.ONSET_THR else (80, 200, 80))
    cv2.rectangle(out, (bx, y), (bx + bw, y + bh), (70, 70, 70), 2)
    cv2.rectangle(out, (bx + 2, y + 2), (bx + 2 + int((bw - 4) * min(1.0, v / pmax)), y + bh - 2), pc, -1)
    for thr_ in (S.ONSET_THR, S.STRONG_THR): xx = bx + int(bw * thr_ / pmax); cv2.line(out, (xx, y - 5), (xx, y + bh + 5), (255, 255, 255), 1)
    txt(out, "no CAN data" if pedal is None else "%.0f (press >= %.0f, strong >= %.0f)" % (v, S.ONSET_THR, S.STRONG_THR), bx, y + bh + 26, 0.5, pc, 1); y += bh + 62
    if truth is None: msg, tc = "label ignored here (no CAN data or pedal already down)", (170, 170, 170)
    else: msg, tc = ("pedal pressed within 0.5-2 s" if truth else "no pedal press within 0.5-2 s"), ((80, 200, 80) if truth else (170, 170, 170))
    txt(out, "what really happened: " , bx, y, 0.5, (210, 210, 210), 1); y += 24; txt(out, msg, bx, y, 0.5, tc, 1); y += 34
    txt(out, "speed now %.1f m/s | accel now %+.1f m/s2" % (speed, a_now), bx, y, 0.45, (210, 210, 210), 1); y += 26
    for s_ in ("Head reads the 3D map state + past ego", "motion + pedal state (all <= t). Label: %s." % label):
        txt(out, s_, bx, y, 0.4, (170, 170, 170), 1); y += 20
    return out


def compose(fr):
    """fr: dict(cam_bgr, cur_pred, cur_gt, mask, fut=[(pred,gt,mask,name_miou)]*3, path, path_gt, p_brake, brake_true, thr, a_now, speed, t, scene, tag)."""
    c = np.empty((H, W, 3), np.uint8); c[:] = BG
    cv2.rectangle(c, (0, 0), (W, TITLE_H), (70, 56, 40), -1)
    txt(c, "Stage C: forecast + path + brake from our front-camera world model | %s | t = %.1f s | %s" % (fr["scene"], fr["t"], fr["tag"]), 14, 36, 0.7, (255, 255, 255), 2)
    cam = df.cam_view(fr["cam_bgr"], False); c[TITLE_H:TITLE_H + df.CAM_H, 0:df.CAM_W] = cam
    m = df.lidar_to_disp(fr["mask"]); gd = df.lidar_to_disp(np.where(fr["mask"], fr["cur_gt"], EMPTY).astype(np.uint8)); pdp = df.lidar_to_disp(np.where(fr["mask"], fr["cur_pred"], EMPTY).astype(np.uint8))
    bev = dm.bev_compare(pdp, gd, BEV_N); df.wedge_outline(bev, m, BEV_N); draw_ribbon(bev, fr["path"], BEV_N, truth=fr["path_gt"])
    c[TITLE_H:TITLE_H + df.LAB_H + BEV_N + 6, 960:960 + 540] = small_panel(bev, "NOW: map + PREDICTED PATH (blue); white dots = real path", 540, df.LAB_H + BEV_N + 6)
    c[TITLE_H:TITLE_H + 540, 1500:1920] = brake_hud(fr["p_brake"], fr["brake_true"], fr["pedal"], fr["a_now"], fr["speed"], 420, 540, fr.get("label", "onset"))
    y0 = TITLE_H + df.CAM_H
    for k, (pred, gt, mask, ttl) in enumerate(fr["fut"]):
        gd_ = df.lidar_to_disp(np.where(mask, gt, EMPTY).astype(np.uint8)); pd_ = df.lidar_to_disp(np.where(mask, pred, EMPTY).astype(np.uint8))
        b = dm.bev_compare(pd_, gd_, BEV_F); df.wedge_outline(b, df.lidar_to_disp(mask), BEV_F)
        c[y0:H, k * 640:(k + 1) * 640] = small_panel(b, ttl, 640, H - y0, (150, 255, 150))
        txt(c, "forecast input = future ego plan (poses), nothing else from the future", k * 640 + 8, H - 8, 0.4, (255, 220, 120))
    return c


def synthetic(out_dir):
    os.makedirs(out_dir, exist_ok=True); rng = np.random.RandomState(0)
    mask = df.synth_mask(); frames = []
    for k in range(12):
        gt = np.full(S.GRID, EMPTY, np.uint8); gt[:, :, 6] = 11
        gt[96:104, 130 - 4 * k:140 - 4 * k, 7:9] = 4; gt[130:150, 60:62, 7:11] = 15
        pred = gt.copy(); pred[rng.rand(*gt.shape) < 0.01] = 4
        xs = np.arange(1, 7) * 0.5 * 10.0; path = np.stack([0.1 * k * np.arange(1, 7), xs], 1); pg = path + rng.randn(6, 2) * 0.3
        fut = []
        for h in S.HORIZON_S:
            fgt = np.roll(gt, -int(4 * h * 2), axis=1); fp = fgt.copy(); fp[rng.rand(*gt.shape) < 0.02] = 4
            fut.append((fp, fgt, mask, "+%d s forecast vs truth   mIoU model %.2f | copy-last %.2f" % (h, 0.4 - 0.05 * h, 0.3 - 0.05 * h)))
        cam = np.full((540, 960, 3), 70 + 10 * k, np.uint8); cv2.putText(cam, "synthetic camera", (300, 270), df.FONT, 1.5, (255, 255, 255), 3)
        frames.append(dict(cam_bgr=cam, cur_pred=pred, cur_gt=gt, mask=mask, fut=fut, path=path, path_gt=pg, p_brake=min(1.0, k / 11.0), brake_true=(None if k < 2 else k > 7), pedal=(None if k < 2 else max(0.0, 3.0 * (k - 6))), label="onset",
                           a_now=-0.3 * k, speed=10 - 0.5 * k, t=k * 0.5, scene="synthetic-0001", tag="synthetic"))
    return frames


def write_video(frames, mp4):
    vw = dm.VideoWriter(mp4, fps=FPS); ims = []
    for i, fr in enumerate(frames):
        im = compose(fr); vw.write(im, HOLD)
        if i in (3, len(frames) - 1): cv2.imwrite(mp4[:-4] + "_k%d.png" % i, im)
    vw.close(); return vw.n


def real(a):
    import torch, pickle
    sys.path.insert(0, a.repo); sys.path.insert(0, os.getcwd()); os.chdir(a.repo)
    if torch.cuda.is_available(): torch.cuda.set_per_process_memory_fraction(a.gpu_frac)
    import front_lib; from mmengine import Config
    cfg = Config.fromfile(a.config or os.path.join(HERE, "config_front_r50_stream.py")); front_lib.install_cache(a.cache, a.scale)
    c = torch.load(a.ckpt, map_location="cpu"); model, bstep = S.load_stage_b(cfg, a.init_from or c["init_from"])
    sc = S.StageC(anc_dim=c["anc_dim"], feat_dim=c["feat_dim"]).cuda().eval(); sc.load_state_dict(c["stagec"])
    d = pickle.load(open(cfg.val_dataset_config.imageset, "rb")); names = a.scene_names.split(",") if a.scene_names else sorted(d["infos"])[:a.scenes]
    d["infos"] = {k: d["infos"][k] for k in names}; os.makedirs(a.out, exist_ok=True); sub = os.path.join(a.out, "val_sub_demo.pkl"); pickle.dump(d, open(sub, "wb"))
    BK = "brake_" + a.brake_label
    loader = S.make_loader(cfg, False, workers=2, imageset=sub); dev = torch.device("cuda"); frames = []; src = None
    with torch.no_grad():
        for imgs, metas, label in loader:
            imgs, label = imgs.cuda(), label.cuda(); l2g, tg = S.scene_targets_from_metas(metas[0], a.brake_thr, a.can_dir); src = tg["source"]; want = set(tg["t"])
            for i, out in S.stream_states(model, imgs, metas[0], label):
                if i not in want: continue
                j = tg["t"].index(i); anc, feat = S.state_of(out); ego = S.to_t(tg["ego"][j], dev); plan = S.to_t(tg["plan"][j], dev)
                fa = sc.forecast(anc, feat, plan, ego, S.plan_steps(l2g, i, dev)); pp, bl = sc.decide(anc, feat, ego)
                mk = lambda idx: np.asarray(metas[0][idx][0]["front_mask"]).astype(bool)
                def am(o): return o["ce_input"].argmax(1)[-1].cpu().numpy().astype(np.uint8)
                cur = np.where(mk(i), am(out), EMPTY).astype(np.uint8); fut = []
                for h, k in enumerate(S.HK):
                    idx = i + k; m = mk(idx); gt = label[0, idx].cpu().numpy().astype(np.uint8)
                    o = S.decode_future(model.head, fa[h], label[:, idx], m); pr = np.where(m, am(o), EMPTY).astype(np.uint8)
                    mm = dm.frame_metrics(pr, np.where(m, gt, 0).astype(np.uint8)); mc = dm.frame_metrics(cur, np.where(m, gt, 0).astype(np.uint8))
                    fut.append((pr, gt, m, "+%d s forecast vs truth   mIoU model %.2f | copy-last %.2f" % (S.HORIZON_S[h], mm["miou"], mc["miou"])))
                cam = cv2.imread(metas[0][i][0]["img_path"]); cam = cam if cam is not None else np.zeros((900, 1600, 3), np.uint8)
                frames.append(dict(cam_bgr=cam, cur_pred=cur, cur_gt=label[0, i].cpu().numpy().astype(np.uint8), mask=mk(i), fut=fut, path=pp[0].cpu().numpy(), path_gt=tg["path"][j],
                                   p_brake=float(torch.sigmoid(bl)[0]), brake_true=(None if tg[BK][j] < 0 else bool(tg[BK][j])), pedal=(float(tg["pedal_now"][j]) if tg["has_can"] else None), label=a.brake_label, a_now=tg["a_now"][j], speed=float(tg["ego"][j][2]),
                                   t=i * 0.5, scene=metas[0][i][0]["scene_name"], tag=a.tag))
            print("scene done,", len(frames), "frames so far", flush=True)
    return frames, dict(stage_b_step=bstep, stage_c_step=c.get("step"), speed_source=src)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", default=None, help="renderer test, output dir"); ap.add_argument("--repo", default="/content/gw_work/GaussianWorld"); ap.add_argument("--config", default=None)
    ap.add_argument("--ckpt"); ap.add_argument("--init-from", default=None); ap.add_argument("--cache"); ap.add_argument("--scale", type=float, default=0.5)
    ap.add_argument("--scenes", type=int, default=3); ap.add_argument("--scene-names", default=None); ap.add_argument("--tag", default="demo"); ap.add_argument("--out", default="/content/stagec_demo_out")
    ap.add_argument("--drive-out", default=None); ap.add_argument("--no-drive", action="store_true"); ap.add_argument("--gpu-frac", type=float, default=0.4); ap.add_argument("--brake-thr", type=float, default=1.5); ap.add_argument("--brake-label", default="onset", choices=["onset", "any", "strong", "decel"]); ap.add_argument("--can-dir", default=None)
    a = ap.parse_args()
    if a.can_dir: os.environ["STAGEC_CAN_DIR"] = a.can_dir
    assert shutil.which("ffmpeg"), "ffmpeg missing"
    day = (datetime.datetime.utcnow() + datetime.timedelta(hours=7)).strftime("%Y-%m-%d")
    if a.synthetic:
        os.makedirs(a.synthetic, exist_ok=True); mp4 = os.path.join(a.synthetic, "%s_v0-front-stagec_synthetic_forecast-path-brake-demo.mp4" % day)
        n = write_video(synthetic(a.synthetic), mp4); print("wrote", mp4, n, "frames @%d fps, %.1f MB" % (FPS, os.path.getsize(mp4) / 1e6)); return
    assert a.ckpt and a.cache, "--ckpt and --cache required"
    frames, info = real(a); os.makedirs(a.out, exist_ok=True)
    base = "%s_v0-front-stagec_%s_forecast-path-brake-demo" % (day, a.tag.lower().replace("_", "-")); mp4 = os.path.join(a.out, base + ".mp4")
    n = write_video(frames, mp4); crf, mb = dm.phone_copy(mp4, os.path.join(a.out, base + "_phone.mp4")); json.dump(info, open(os.path.join(a.out, base + ".json"), "w"))
    print("video %d frames (%.1f MB), phone crf %d %.1f MB, info %s" % (n, os.path.getsize(mp4) / 1e6, crf, mb, info))
    if not a.no_drive:
        d = a.drive_out or "work/videos"; os.makedirs(d, exist_ok=True)
        for suf in ("", "_phone"): shutil.copy(os.path.join(a.out, base + suf + ".mp4"), os.path.join(d, base + suf + ".mp4")); print("copied", base + suf + ".mp4")

if __name__ == "__main__": main()
