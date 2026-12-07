"""Nominal CAM_FRONT frustum mask (BEV PNG + npy + Gaussian count). usage (cwd=repo, venv python): make_mask.py FRONT_PKL OUT_DIR [img_h img_w scale]"""
import sys, pickle, json, numpy as np
sys.path.insert(0, "/content/wm0/front")
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from front_lib import frustum_mask
from pyquaternion import Quaternion
pkl, out = sys.argv[1], sys.argv[2]; H, W, s = (int(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5])) if len(sys.argv) > 5 else (448, 800, 0.5)
inf = next(iter(pickle.load(open(pkl, "rb"))["infos"].values()))[0]; c = inf["cams"]["CAM_FRONT"]
r = np.linalg.inv(c["sensor2lidar_rotation"]); t = c["sensor2lidar_translation"] @ r.T
rt = np.eye(4); rt[:3, :3] = r.T; rt[3, :3] = -t
K = np.eye(4); K[:3, :3] = c["cam_intrinsic"]; l2i = K @ rt.T
crop_h = int(900 * s) - H; ida = np.eye(4); ida[0, 0] = ida[1, 1] = s; ida[1, 3] = -crop_h        # ImageAug3D: rotation*=resize, translation -= crop
m = frustum_mask(l2i, ida, (H, W)); frac = float(m.mean())
np.save(out + "/front_mask.npy", m)
bev = m.any(2).astype(float); col = m.sum(2)
fig, ax = plt.subplots(1, 2, figsize=(11, 5.2))
ax[0].imshow(col.T, origin="lower", extent=[-50, 50, -50, 50], cmap="viridis"); ax[0].plot(0, 0, "r^"); ax[0].set_xlabel("x (lidar, right) m"); ax[0].set_ylabel("y (lidar, forward) m")
ax[0].set_title(f"front-frustum mask, voxels per BEV column; frac={frac:.3f}")
ax[1].imshow(m[:, :, 4].T, origin="lower", extent=[-50, 50, -50, 50], cmap="gray"); ax[1].plot(0, 0, "r^"); ax[1].set_title("z-slice 4 (z=-2.75..-2.25 m)")
plt.tight_layout(); plt.savefig(out + "/front_mask_bev.png", dpi=110)
ys, xs = np.nonzero(bev); yy = (np.arange(200) * .5 - 49.75)
info = dict(frac=frac, voxels=int(m.sum()), anchors=int(round(25600 * frac / 100) * 100), y_min=float(yy[np.nonzero(bev.any(0))[0].min()]), y_max=float(yy[np.nonzero(bev.any(0))[0].max()]),
            x_extent_at_y40=[float(-50 + .5 * i) for i in np.nonzero(bev[:, 180])[0][[0, -1]]] if bev[:, 180].any() else None)
json.dump(info, open(out + "/front_mask_info.json", "w")); print(info)
