"""Stage C evaluation. cwd = GaussianWorld repo. Everything is printed side by side with its baseline, in ONE run:
  python eval_stagec.py [CONFIG] --ckpt STAGEC.pth [--init-from STAGE_B.pth] --cache DIR [--scenes 20] [--stride 2] [--out results.json]
 * Future occupancy at +1/+2/+3 s, scored on the front wedge of the TARGET keyframe (label 0 = ignored), mIoU over classes 1..16 and geometric IoU:
     model       : learned plan-conditioned roll-forward of the Gaussian state (stagec_lib.StageC.forecast)
     copy-last   : the current predicted occupancy reused for every future time
     const-vel   : current predicted occupancy slid by the constant-velocity ego motion (poses of frames <= t only)
     plan-warp   : current predicted occupancy slid by the TRUE future ego pose (= the plan, no learning; isolates what learning adds)
     gauss-warp  : the Gaussian state ego-warped by the plan with the learned update switched OFF, decoded by the head
     (nowcast    : the current-frame prediction vs the current label, the ceiling for 0 s)
 * Path: L2 at 1/2/3 s (and the ST-P3 average over 0.5..t) for model vs constant-velocity extrapolation.
 * Brake (real pedal, CAN bus expansion): AUROC / AP of the chosen label (default onset: pedal goes down in (t+0.5, t+2] s given it is up now) for model vs accel-now (score = -a_now), pedal-now (score = pressure now), base rate. Label -1 (no CAN scene, pedal already down, no CAN sample) is ignored; --labels-only is a CPU dry mode.
Causal: model inputs use frames <= t; the plan (future poses) goes only into the forecast, never into path/brake."""
import sys, os, time, json, argparse, numpy as np, torch
sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
HERE = os.path.dirname(os.path.abspath(__file__))
p = argparse.ArgumentParser()
p.add_argument("config", nargs="?", default=os.path.join(HERE, "config_front_r50_stream.py"))
p.add_argument("--ckpt", required=True, help="Stage C checkpoint (final.pth / latest.pth / ckpts/step_N.pth)"); p.add_argument("--init-from", default=None, help="Stage B ckpt (default: the one stored in --ckpt)")
p.add_argument("--cache", required=True); p.add_argument("--scale", type=float, default=0.5); p.add_argument("--scenes", type=int, default=150, help="val scenes (>= 40 needed for enough brake positives; 150 = all)"); p.add_argument("--stride", type=int, default=3, help="stride of the occupancy / path eval (expensive); the brake head is scored at every position")
p.add_argument("--out", default=None); p.add_argument("--brake-thr", type=float, default=1.5, help="old brake_decel threshold (m/s^2)"); p.add_argument("--workers", type=int, default=3)
p.add_argument("--brake-label", default="onset", choices=["onset", "any", "strong", "decel"]); p.add_argument("--can-dir", default=None)
p.add_argument("--labels-only", action="store_true", help="CPU dry mode: no model, no GPU; only builds the targets of the selected scenes with the loader-free path (infos) and prints the brake label stats + baselines")
a = p.parse_args()
BK = "brake_" + a.brake_label
if a.can_dir: os.environ["STAGEC_CAN_DIR"] = a.can_dir
import stagec_lib as S
import pickle
if a.labels_only:        # no GPU, no model, no dataset class: label path + baselines (pedal-now, accel-now) from the infos pkl only
    from mmengine import Config
    cfg = Config.fromfile(a.config); d = pickle.load(open(cfg.val_dataset_config.imageset, "rb"))["infos"]; ys, pn, an = [], [], []; nm = 0; n_sc = 0
    for sn in sorted(d)[:a.scenes]:
        fr = d[sn]; ped = S.load_pedal(sn, a.can_dir); n_sc += 1; l2g = [S.l2g_from_info(f) for f in fr]; cb = [f.get("can_bus") for f in fr]
        tg = S.build_targets(l2g, cb if all(c is not None for c in cb) else None, a.brake_thr, ped, [f["timestamp"] for f in fr])
        for j in range(0, len(tg["t"]), a.stride):
            y = tg[BK][j]
            if y < 0: nm += 1; continue
            ys.append(y); pn.append(tg["pedal_now"][j]); an.append(-tg["a_now"][j])
    y = np.array(ys); print("labels-only: %d scenes, %d positions kept, %d masked, label %s: %d positives (rate %.4f)" % (n_sc, len(y), nm, BK, y.sum(), y.mean() if len(y) else float("nan")))
    print("pedal-now AUROC %.3f AP %.3f | accel-now AUROC %.3f AP %.3f" % (S.auroc(y, pn), S.average_precision(y, pn), S.auroc(y, an), S.average_precision(y, an))); sys.exit(0)
import front_lib
from mmengine import Config
cfg = Config.fromfile(a.config); front_lib.install_cache(a.cache, a.scale)
c = torch.load(a.ckpt, map_location="cpu"); b_ck = a.init_from or c["init_from"]
model, b_step = S.load_stage_b(cfg, b_ck); sc = S.StageC(anc_dim=c["anc_dim"], feat_dim=c["feat_dim"]).cuda().eval(); sc.load_state_dict(c["stagec"])
print("Stage B", b_ck, "step", b_step, "| Stage C", a.ckpt, "step", c.get("step"), flush=True)
sub = os.path.join(os.path.dirname(os.path.abspath(a.ckpt)), "val_sub_stagec.pkl")
d = pickle.load(open(cfg.val_dataset_config.imageset, "rb")); ks = sorted(d["infos"])[:a.scenes]; d["infos"] = {k: d["infos"][k] for k in ks}; pickle.dump(d, open(sub, "wb"))
loader = S.make_loader(cfg, False, workers=a.workers, imageset=sub)
dev = torch.device("cuda"); METH = ["model", "copy-last", "const-vel", "plan-warp", "gauss-warp"]
cm = {m: [np.zeros((18, 18), np.int64) for _ in S.HK] for m in METH}; cm_now = np.zeros((18, 18), np.int64)
P = dict(model=[], cv=[], gt=[]); B = dict(y=[], model=[], base=[], acc=[], pedal=[]); src = set(); n_pos = 0; t0 = time.time(); n_nocan = 0; n_mask = 0; n_sc_nocan = 0
def amax(o):
    if o.get("front_box") is not None: front_lib.uncrop(o)
    return o["ce_input"].argmax(1)[-1]
with torch.no_grad():
    for si, (imgs, metas, label) in enumerate(loader):
        imgs, label = imgs.cuda(), label.cuda(); l2g, tg = S.scene_targets_from_metas(metas[0], a.brake_thr, a.can_dir); src.add(tg["source"])
        want_all = set(tg["t"]); want = set(tg["t"][::a.stride]); n_sc_nocan += 0 if tg["has_can"] else 1
        for i, out in S.stream_states(model, imgs, metas[0], label):
            if i not in want_all: continue          # brake needs only the state (cheap): scored at EVERY position; occupancy / path only at the stride
            j = tg["t"].index(i); anc, feat = S.state_of(out); ego = S.to_t(tg["ego"][j], dev)
            pp, bl = sc.decide(anc, feat, ego); yb = tg[BK][j]
            if yb < 0: n_mask += 1; n_nocan += 0 if tg["has_can"] else 1
            else: B["y"].append(yb); B["model"].append(float(torch.sigmoid(bl)[0])); B["base"].append(-tg["a_now"][j]); B["acc"].append(tg["brake_acc"][j]); B["pedal"].append(tg["pedal_now"][j])
            if i not in want: continue
            n_pos += 1; plan = S.to_t(tg["plan"][j], dev); steps = S.plan_steps(l2g, i, dev)
            mk = lambda idx: np.asarray(metas[0][idx][0]["front_mask"]).astype(bool)
            cur = amax(out); cur = torch.where(torch.as_tensor(mk(i), device=dev), cur, torch.full_like(cur, S.EMPTY)).cpu().numpy().astype(np.uint8)
            cm_now += S.conf_matrix(cur, label[0, i].cpu().numpy())
            fa = sc.forecast(anc, feat, plan, ego, steps, learned=True); fw = sc.forecast(anc, feat, plan, ego, steps, learned=False)
            cvp = S.cv_pose_chain(l2g, i, S.HK[-1])
            for h, k in enumerate(S.HK):
                idx = i + k; lab = label[0, idx].cpu().numpy(); m = mk(idx)
                pred = {}
                for name, anchors in (("model", fa[h]), ("gauss-warp", fw[h])):
                    o = S.decode_future(model.head, anchors, label[:, idx], m); g = amax(o)
                    pred[name] = torch.where(torch.as_tensor(m, device=dev), g, torch.full_like(g, S.EMPTY)).cpu().numpy()
                pred["copy-last"] = cur
                pred["const-vel"] = S.warp_grid(cur, np.linalg.inv(cvp[k]) @ l2g[i])
                pred["plan-warp"] = S.warp_grid(cur, np.linalg.inv(l2g[idx]) @ l2g[i])
                for name in METH: cm[name][h] += S.conf_matrix(pred[name], lab)
            P["model"].append(pp[0].cpu().numpy()); P["cv"].append(tg["path_cv"][j]); P["gt"].append(tg["path"][j])
        print(f"scene {si + 1} done, {n_pos} positions, {time.time() - t0:.0f}s", flush=True)

res = dict(brake_label=BK, brake_masked_positions=n_mask, brake_masked_no_can=n_nocan, scenes_no_can=n_sc_nocan, positions=n_pos, speed_source=sorted(src), stage_b_step=b_step, stage_c_step=c.get("step"), brake_thr=a.brake_thr, stride=a.stride, occ={}, path={}, brake={})
print("\n=== FUTURE OCCUPANCY (front wedge; mIoU / geometric IoU), %d positions, speed source %s ===" % (n_pos, sorted(src)))
s0 = S.occ_stats(cm_now); print("nowcast (0 s, current frame vs its own label): mIoU %.3f IoU %.3f" % (s0["miou"], s0["iou_geo"])); res["occ"]["nowcast"] = s0
print("%-12s" % "method" + "".join("   +%ds mIoU  IoU " % h for h in S.HORIZON_S))
for name in METH:
    row = [S.occ_stats(cm[name][h]) for h in range(len(S.HK))]; res["occ"][name] = {"+%ds" % S.HORIZON_S[h]: row[h] for h in range(len(S.HK))}
    print("%-12s" % name + "".join("   %.3f   %.3f " % (r["miou"], r["iou_geo"]) for r in row))
pm, pc, pg = np.array(P["model"]), np.array(P["cv"]), np.array(P["gt"]); r_m, r_c = S.path_l2(pm, pg), S.path_l2(pc, pg); res["path"] = dict(model=r_m, const_vel=r_c)
print("\n=== PATH L2 (m), %d samples ===" % len(pg)); print("%-12s" % "method" + "".join("   L2@%ds  avg<=%ds" % (h, h) for h in S.HORIZON_S))
for n_, r in (("model", r_m), ("const-vel", r_c)): print("%-12s" % n_ + "".join("   %.3f   %.3f  " % (r["L2@%ds" % h], r["L2avg<=%ds" % h]) for h in S.HORIZON_S))
y = np.array(B["y"]); rate = float(y.mean()) if len(y) else float("nan"); res["brake"] = dict(positives=int(y.sum()), n=len(y), base_rate=rate, model=dict(auroc=S.auroc(y, B["model"]), ap=S.average_precision(y, B["model"])),
                                          accel_now=dict(auroc=S.auroc(y, B["base"]), ap=S.average_precision(y, B["base"])),
                                          pedal_now=dict(auroc=S.auroc(y, B["pedal"]), ap=S.average_precision(y, B["pedal"])), base=dict(auroc=0.5, ap=rate))
print("\n=== BRAKE label %s: %d positives of %d valid positions (base rate %.3f). Ignored (label -1): %d positions, of which %d in %d scenes without CAN data ===" % (BK, y.sum(), len(y), rate, n_mask, n_nocan, n_sc_nocan))
print("%-12s  AUROC   AP" % "method")
for n_, k in (("model", "model"), ("accel-now", "accel_now"), ("pedal-now", "pedal_now"), ("base rate", "base")): print("%-12s  %.3f  %.3f" % (n_, res["brake"][k]["auroc"], res["brake"][k]["ap"]))
if a.out: json.dump(res, open(a.out, "w"), indent=1); print("saved", a.out)
