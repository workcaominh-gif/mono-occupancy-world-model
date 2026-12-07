#!/usr/bin/env python3
"""Verification for the 6-camera pipeline. cwd = GaussianWorld repo, PYTHONPATH = repo + this dir, CPU only (CUDA_VISIBLE_DEVICES="").
  geom OUTDIR [BEST_PTH]      mask reproduction, quaternion convention, per-camera projection checks + overlays, anchor-in-wedge fractions
  ident_new OUT.npz           front samples through SixCamDataset+FrontWrapper (on-the-fly JPEG)
  ident_cache OUT.npz         the same frames through the cached path of Stage A (install_cache + front pkl)
  ident_cmp A.npz B.npz       exact comparison"""
import os, sys, json, pickle, numpy as np, torch, cv2
sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("FRONT_BGR", "1")
import front_lib, sixcam_lib
from front_lib import frustum_mask, FrontWrapper
from sixcam_lib import SixCamDataset, CAMS
from dataset import OPENOCC_DATAWRAPPER
SIX_VAL = "/content/work6/data/sixcam_infos_val.pkl"; SIX_TRAIN = "/content/work6/data/sixcam_infos_train.pkl"
IDX = [0, 7, 150, 401, 802, 1500, 3000, 5000]
def mk_new(cams, phase_val=False, flip=False, pkl=SIX_VAL):
    ds = SixCamDataset(data_path="data/nuscenes/", num_frames=1, offset=0, imageset=pkl, phase="val", cams=cams, scale=0.5)
    kw = dict(phase="val") if phase_val else {}
    return FrontWrapper(ds, final_dim=[448, 800], resize_lim=[1., 1.], flip=flip, **kw)
def dump(w, idxs, out, seed=0):
    R = {}
    for n, i in enumerate(idxs):
        np.random.seed(seed + n); torch.manual_seed(seed + n)
        im, me, oc = w[i]
        R[f"img{n}"] = im; R[f"mask{n}"] = me["front_mask"]; R[f"occ{n}"] = oc; R[f"l2i{n}"] = np.array(me["lidar2img"][0]); R[f"aug{n}"] = np.array(me["img_aug_matrix"])
    np.savez(out, **R); print("saved", out, len(idxs))
def nominal_mask(inf, cam, H=448, W=800, s=0.5):   # exactly make_mask.py's arithmetic, per camera
    c = inf["cams"][cam]; r = np.linalg.inv(c["sensor2lidar_rotation"]); t = c["sensor2lidar_translation"] @ r.T
    rt = np.eye(4); rt[:3, :3] = r.T; rt[3, :3] = -t
    K = np.eye(4); K[:3, :3] = c["cam_intrinsic"]; l2i = K @ rt.T
    crop_h = int(900 * s) - H; ida = np.eye(4); ida[0, 0] = ida[1, 1] = s; ida[1, 3] = -crop_h
    return frustum_mask(l2i, ida, (H, W))
def main():
    m = sys.argv[1]
    if m == "ident_new":
        w = mk_new([0]); dump(w, IDX, sys.argv[2]); w = mk_new([0], phase_val=True); dump(w, IDX, sys.argv[2].replace(".npz", "_valphase.npz"))
        w = mk_new([0], flip=True, pkl=SIX_TRAIN); dump(w, [0, 1, 2, 3, 4, 5, 6, 7], sys.argv[2].replace(".npz", "_trainflip.npz"), seed=100)
    elif m == "ident_cache":
        from dataset import OPENOCC_DATASET
        front_lib.install_cache("/content/cache", 0.5)
        def mk(pkl, flip, phase_val):
            ds = OPENOCC_DATASET.build(dict(type="NuScenes_Scene_SurroundOcc_Dataset", data_path="data/nuscenes/", num_frames=1, offset=0, imageset=pkl, phase="val"))
            return FrontWrapper(ds, final_dim=[448, 800], resize_lim=[1., 1.], flip=flip, **(dict(phase="val") if phase_val else {}))
        dump(mk("data/front_infos_val.pkl", False, False), IDX, sys.argv[2]); dump(mk("data/front_infos_val.pkl", False, True), IDX, sys.argv[2].replace(".npz", "_valphase.npz"))
        dump(mk("data/front_infos_train.pkl", True, False), [0, 1, 2, 3, 4, 5, 6, 7], sys.argv[2].replace(".npz", "_trainflip.npz"), seed=100)
    elif m == "ident_cmp":
        ok = True
        for suf in ("", "_valphase", "_trainflip"):
            a = np.load(sys.argv[2].replace(".npz", suf + ".npz")); b = np.load(sys.argv[3].replace(".npz", suf + ".npz"))
            for k in a.files:
                e = np.array_equal(a[k], b[k]); ok &= e
                if not e: print("DIFF", suf, k, a[k].shape, b[k].shape, float(np.abs(a[k].astype(np.float64) - b[k]).max()) if a[k].shape == b[k].shape else "")
            print("compared", suf or "default", len(a.files), "arrays")
        print("IDENTICAL" if ok else "NOT IDENTICAL")
    elif m == "geom":
        out = sys.argv[2]; os.makedirs(out, exist_ok=True); rep = {}
        d = pickle.load(open(SIX_VAL, "rb"))["infos"]; inf0 = next(iter(d.values()))[0]
        # 1. front mask bit-for-bit
        saved = np.load("/content/front_out/front_mask.npy"); nm = nominal_mask(inf0, "CAM_FRONT")
        rep["front_mask_bitexact"] = bool(np.array_equal(saved, nm)); rep["front_mask_frac"] = float(nm.mean())
        rep["nominal_mask_frac"] = {c: float(nominal_mask(inf0, c).mean()) for c in CAMS}
        # 2. quaternion convention
        from model.encoder.gaussian_encoder.utils import get_rotation_matrix
        torch.manual_seed(0); q = torch.nn.functional.normalize(torch.randn(5, 4), dim=-1); dd = 0.7
        Rz = torch.tensor([[np.cos(dd), -np.sin(dd), 0], [np.sin(dd), np.cos(dd), 0], [0, 0, 1]], dtype=torch.float32)
        qz = torch.tensor([np.cos(dd / 2), 0, 0, np.sin(dd / 2)], dtype=torch.float32).expand(5, 4)
        R0 = get_rotation_matrix(q)[..., :3, :3] if get_rotation_matrix(q).shape[-1] > 3 else get_rotation_matrix(q)
        cand = {}
        for nme, qq in (("left", sixcam_lib._qmul(qz, q)), ("right", sixcam_lib._qmul(q, qz)), ("left_conj", sixcam_lib._qmul(qz * torch.tensor([1, -1, -1, -1.]), q)), ("right_conj", sixcam_lib._qmul(q, qz * torch.tensor([1, -1, -1, -1.])))):
            R1 = get_rotation_matrix(qq); R1 = R1[..., :3, :3] if R1.shape[-1] > 3 else R1
            cand[nme] = dict(R_Rz=float((R1 - R0 @ Rz).abs().max()), R_RzT=float((R1 - R0 @ Rz.T).abs().max()), Rz_R=float((R1 - Rz @ R0).abs().max()), RzT_R=float((R1 - Rz.T @ R0).abs().max()))
        rep["quat_candidates (want one entry ~1e-7; Cov=R^T S^2 R rotates by Rz iff R' = R Rz^T)"] = cand
        # 3. per camera: sample, mask, projection, overlay, anchors
        anchors = None
        if len(sys.argv) > 3:
            sd = torch.load(sys.argv[3], map_location="cpu"); sd = sd.get("model", sd); anchors = sd["lifter.anchor"].float()[None]
        names = sorted(d); scene = names[3]; fi = None
        ds = SixCamDataset(data_path="data/nuscenes/", num_frames=1, offset=0, imageset=SIX_VAL, phase="val", cams=[0, 1, 2, 3, 4, 5], scale=0.5)
        fi = [k for k in range(ds.n_frames) if ds.scene_name_table[k] == scene][20]
        tiles = []; rep["per_cam"] = {}
        for ci, cn in enumerate(CAMS):
            w = FrontWrapper(SixCamDataset(data_path="data/nuscenes/", num_frames=1, offset=0, imageset=SIX_VAL, phase="val", cams=[ci], scale=0.5), final_dim=[448, 800], resize_lim=[1., 1.], flip=False, phase="val")
            im, me, oc = w[fi]; info = d[scene][ds.scene_idx_table[fi]]; msk = me["front_mask"]; aug = me["img_aug_matrix"][0, 0]; l2i = np.array(me["lidar2img"][0])[0]
            r = dict(mask_frac=float(msk.mean()), labelled_voxels_in_wedge=int(((oc[0] != 0) & msk).sum()), occupied_voxels=int(((oc[0] > 0) & (oc[0] < 17)).sum()))
            # projection of occupied voxels with the pipeline matrices
            occ = (oc[0] > 0) & (oc[0] < 17); P = front_lib._VC[occ.reshape(-1)] if False else front_lib._VC.reshape(200, 200, 16, 4)[occ]
            ida = aug.copy(); ida[:2, 2] = ida[:2, 3]; ida[:2, 3] = 0; Pm = ida @ l2i; p = P @ Pm.T; u = p[:, 0] / p[:, 2]; v = p[:, 1] / p[:, 2]
            # independent chain: cam->ego->global->ego_lidar->lidar from the raw pkl fields
            from pyquaternion import Quaternion
            def T(rot, tr):
                M = np.eye(4); M[:3, :3] = Quaternion(rot).rotation_matrix; M[:3, 3] = tr; return M
            l2g = T(info["ego2global_rotation"], info["ego2global_translation"]) @ T(info["lidar2ego_rotation"], info["lidar2ego_translation"])
            raw = pickle.load(open("work/ckpt/nuscenes_temporal_infos_val.pkl", "rb"))["infos"][scene][ds.scene_idx_table[fi]] if ci == 0 else raw
            c = raw["cams"][cn]; c2g = T(c["ego2global_rotation"], c["ego2global_translation"]) @ T(c["sensor2ego_rotation"], c["sensor2ego_translation"])
            l2c = np.linalg.inv(c2g) @ l2g; K = np.array(c["cam_intrinsic"]); pc = P @ l2c.T; px = (K @ pc[:, :3].T).T; u2 = px[:, 0] / px[:, 2] * 0.5; v2 = px[:, 1] / px[:, 2] * 0.5
            ida0 = aug.copy(); u2 = (u2 * aug[0, 0] / 0.5 * 0 + u2) if False else u2
            # apply the crop/flip part of img_aug to the independent pixels (aug = scale 1 here, translation = -crop, flip sign)
            u2 = aug[0, 0] * u2 + aug[0, 3]; v2 = aug[1, 1] * v2 + aug[1, 3]
            ok = (pc[:, 2] > 0.1)
            r["max_pixel_err_vs_independent_chain"] = float(max(np.abs(u - u2)[ok].max(), np.abs(v - v2)[ok].max())) if ok.any() else None
            r["occupied_in_image_frac"] = float(((u > 0) & (u < 800) & (v > 0) & (v < 448) & (p[:, 2] > 0)).mean())
            r["aug"] = dict(scale=float(aug[0, 0]), tx=float(aug[0, 3]), ty=float(aug[1, 3]))
            # overlay
            bgr = im[0, 0].transpose(1, 2, 0) * np.array([58.395, 57.12, 57.375]) + np.array([123.675, 116.28, 103.53])   # to_rgb False: channels are still BGR -> mean/std applied as given
            vis = np.clip(bgr, 0, 255).astype(np.uint8).copy(); cl = oc[0][occ]; pal = np.array([[0, 0, 0], [255, 120, 50], [255, 190, 100], [170, 60, 200], [255, 80, 80], [90, 90, 255], [255, 220, 0], [255, 0, 255], [0, 200, 255], [200, 200, 0], [0, 255, 0], [60, 160, 60], [0, 120, 0], [120, 120, 120], [90, 90, 90], [170, 170, 255], [255, 255, 255]], np.uint8)
            for uu, vv, cc, dz in sorted(zip(u, v, cl, p[:, 2]), key=lambda t: -t[3]):
                if 0 <= uu < 800 and 0 <= vv < 448 and dz > 0: cv2.circle(vis, (int(uu), int(vv)), 2, tuple(int(x) for x in pal[int(cc) % 17][::-1]), -1)
            cv2.putText(vis, f"{cn} wedge={msk.mean():.3f}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2); tiles.append(vis)
            # anchors
            if anchors is not None:
                a = anchors.clone(); a2 = a if ci == 0 else sixcam_lib.rotate_anchor(a, sixcam_lib.cam_xf(info, cn))
                pr = torch.tensor(sixcam_lib.PC_RANGE); xyz = torch.sigmoid(a2[0, :, :3]) * (pr[3:] - pr[:3]) + pr[:3]
                vx = ((xyz - pr[:3]) / 0.5).floor().long().clamp(min=0); vx[:, 0].clamp_(max=199); vx[:, 1].clamp_(max=199); vx[:, 2].clamp_(max=15)
                inside = torch.as_tensor(msk)[vx[:, 0], vx[:, 1], vx[:, 2]].float().mean().item()
                # same test with pure rotation about the ego origin (no camera pivot) for comparison
                xf0 = sixcam_lib.cam_xf(info, cn).copy(); xf0[2:] = 0; a3 = a if ci == 0 else sixcam_lib.rotate_anchor(a, xf0)
                xyz3 = torch.sigmoid(a3[0, :, :3]) * (pr[3:] - pr[:3]) + pr[:3]; vx3 = ((xyz3 - pr[:3]) / 0.5).floor().long().clamp(min=0); vx3[:, 0].clamp_(max=199); vx3[:, 1].clamp_(max=199); vx3[:, 2].clamp_(max=15)
                r["anchors_in_wedge_pivot"] = inside; r["anchors_in_wedge_origin_rot_only"] = torch.as_tensor(msk)[vx3[:, 0], vx3[:, 1], vx3[:, 2]].float().mean().item()
                r["delta_yaw_deg"] = float(np.degrees(np.arctan2(sixcam_lib.cam_xf(info, cn)[1], sixcam_lib.cam_xf(info, cn)[0])))
            rep["per_cam"][cn] = r
        grid = np.concatenate([np.concatenate(tiles[:3], 1), np.concatenate(tiles[3:], 1)], 0); cv2.imwrite(out + "/overlay_6cam.png", cv2.resize(grid, None, fx=0.6, fy=0.6))
        json.dump(rep, open(out + "/geom_report.json", "w"), indent=1); print(json.dumps(rep, indent=1))
if __name__ == "__main__": main()
