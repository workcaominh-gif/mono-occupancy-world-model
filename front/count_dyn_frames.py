"""Per-frame dynamic-voxel score for oversampling. cwd = GaussianWorld repo (venv python). Frame order = dataset index order (scene dict order, frames in scene order).
usage: count_dyn_frames.py OUT.npy [front_infos_train.pkl]. Counts labelled voxels of dynamic classes inside the nominal front wedge (front_mask.npy);
score = other_dyn + 3*vru (bicycle 2, motorcycle 6, pedestrian 7); weight = 1 + 4*clip(score / q90 of non-zero scores, 0, 1) -> range [1, 5]."""
import sys, os, pickle, json, numpy as np
from multiprocessing import Pool
out = sys.argv[1]; pkl = sys.argv[2] if len(sys.argv) > 2 else "data/front_infos_train.pkl"
mask = np.load(os.environ.get("FRONT_MASK_NPY", "/content/front_out/front_mask.npy")).astype(bool).reshape(-1)
d = pickle.load(open(pkl, "rb"))["infos"]; files = []
for sn in d:
    for info in d[sn]: files.append("data/surroundocc/" + info["lidar_path"].split("/")[-1] + ".npy")
def one(f):
    a = np.load(f); flat = (a[:, 0] * 200 + a[:, 1]) * 16 + a[:, 2]; k = mask[flat]; c = a[k, 3]
    vru = np.isin(c, [2, 6, 7]).sum(); oth = np.isin(c, [3, 4, 5, 9, 10]).sum(); return oth + 3 * vru, int(np.isin(c, [2, 3, 4, 5, 6, 7, 9, 10]).sum())
with Pool(int(os.environ.get("NPROC", "4"))) as p: r = np.array(p.map(one, files, chunksize=256))
sc, cnt = r[:, 0].astype(np.float64), r[:, 1]; nz = sc[sc > 0]; q = np.quantile(nz, 0.9) if len(nz) else 1.0
w = 1 + 4 * np.clip(sc / q, 0, 1); np.save(out, w.astype(np.float32)); np.save(out.replace(".npy", "_dynvox.npy"), cnt)
print(json.dumps(dict(frames=len(w), frames_with_dyn=int((sc > 0).sum()), q90=float(q), w_mean=float(w.mean()), w_min=float(w.min()), w_max=float(w.max()), dyn_vox_total=int(cnt.sum()))))
