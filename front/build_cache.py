#!/usr/bin/env python3
"""Pre-resize every CAM_FRONT keyframe once to uint8 BGR (int(900*s) x int(1600*s)) in a single local memmap, so training never decodes
1600x900 JPEGs. Same cv2 bilinear resize mmcv.imresize uses. usage (venv python): build_cache.py OUT_DIR SCALE PKL... (cwd any)
Writes OUT_DIR/front_s{S}.u8 (N,H,W,3) and OUT_DIR/front_s{S}.json {basename(path)->row, H, W}."""
import sys, os, json, pickle, cv2, numpy as np
from multiprocessing import Pool
out, s, pkls = sys.argv[1], float(sys.argv[2]), sys.argv[3:]
H, W = int(round(900 * s)), int(round(1600 * s))
paths = []
for p in pkls:
    for infos in pickle.load(open(p, "rb"))["infos"].values():
        for inf in infos: paths.append(inf["cams"]["CAM_FRONT"]["data_path"])
paths = sorted(set(paths)); idx = {os.path.basename(p): i for i, p in enumerate(paths)}
os.makedirs(out, exist_ok=True); tag = f"{s:g}"
mm_path = f"{out}/front_s{tag}.u8"
root = os.environ.get("NUSC_ROOT", "/content/data/nuscenes")
def fix(p): return os.path.join(root, p[p.find("samples/"):])
def work(a):
    lo, hi = a; mm = np.memmap(mm_path, np.uint8, "r+", shape=(len(paths), H, W, 3))
    for i in range(lo, hi):
        im = cv2.imread(fix(paths[i]), cv2.IMREAD_UNCHANGED); assert im is not None and im.shape[:2] == (900, 1600), paths[i]
        mm[i] = cv2.resize(im, (W, H), interpolation=cv2.INTER_LINEAR)
    mm.flush(); return hi - lo
if __name__ == "__main__":
    n = len(paths); print(n, "images ->", mm_path, H, W, flush=True)
    np.memmap(mm_path, np.uint8, "w+", shape=(n, H, W, 3)).flush()
    ch = [(i, min(i + 200, n)) for i in range(0, n, 200)]; done = 0
    with Pool(min(16, os.cpu_count())) as pl:
        for k in pl.imap_unordered(work, ch):
            done += k
            if done % 2000 < 200: print(done, "/", n, flush=True)
    json.dump(dict(idx=idx, H=H, W=W, n=n), open(f"{out}/front_s{tag}.json", "w")); print("CACHEDONE")
