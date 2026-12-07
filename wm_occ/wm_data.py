"""Light nuScenes SurroundOcc dataset for the occupancy world model: reads ONLY labels + lidar2global poses (no images).
Labels: 0 = noise/ignore, 1..16 classes, 17 = empty; grid 200x200x16 at 0.5 m, pc range [-50,-50,-5,50,50,3]."""
import os, pickle, numpy as np, torch
from pyquaternion import Quaternion

GRID = (200, 200, 16); EMPTY = 17
DATA = os.environ.get("WM_DATA", "/content/gw_work/GaussianWorld/data")
OCC_DIR = os.environ.get("WM_OCC_DIR", "/content/data/surroundocc")
CACHE = os.environ.get("WM_INDEX_CACHE", "/content/wm_occ")

def _l2g(info):
    l2e = np.eye(4); l2e[:3, :3] = Quaternion(info['lidar2ego_rotation']).rotation_matrix; l2e[:3, 3] = info['lidar2ego_translation']
    e2g = np.eye(4); e2g[:3, :3] = Quaternion(info['ego2global_rotation']).rotation_matrix; e2g[:3, 3] = info['ego2global_translation']
    return e2g @ l2e

def build_index(split):
    """{'scenes': [name], 'paths': [[label path per frame]], 'poses': [(F,4,4) lidar2global]} in scene order from the front_infos pkl."""
    cp = os.path.join(CACHE, f"index_{split}.pkl")
    if os.path.exists(cp):
        return pickle.load(open(cp, "rb"))
    d = pickle.load(open(os.path.join(DATA, f"front_infos_{split}.pkl"), "rb"))["infos"]
    idx = dict(scenes=[], paths=[], poses=[])
    for sn, frames in d.items():
        idx["scenes"].append(sn)
        idx["paths"].append([os.path.join(OCC_DIR, os.path.basename(i['lidar_path']) + '.npy') for i in frames])
        idx["poses"].append(np.stack([_l2g(i) for i in frames]).astype(np.float64))
    os.makedirs(CACHE, exist_ok=True); pickle.dump(idx, open(cp, "wb"))
    return idx

def load_label(path):
    a = np.load(path)
    occ = np.full(GRID, EMPTY, np.uint8)
    occ[a[:, 0], a[:, 1], a[:, 2]] = a[:, 3]
    return occ

class OccFrames(torch.utils.data.Dataset):
    """Flat per-frame dataset: returns (uint8 (200,200,16) label, float32 (4,4) lidar2global)."""
    def __init__(self, split, sub=None):
        idx = build_index(split)
        self.items = [(p, idx["poses"][s][i], s, i) for s, ps in enumerate(idx["paths"]) for i, p in enumerate(ps)]
        if sub:   # evenly spaced fixed subset
            sel = np.linspace(0, len(self.items) - 1, sub).astype(int); self.items = [self.items[i] for i in sel]
    def __len__(self): return len(self.items)
    def __getitem__(self, i):
        p, pose, s, f = self.items[i]
        return torch.from_numpy(load_label(p)), torch.from_numpy(pose.astype(np.float32))

class OccScenes:
    """Scene-ordered access for the forecaster / baselines: .scenes, .poses[s] (F,4,4), .get(s, f) -> uint8 (200,200,16)."""
    def __init__(self, split):
        self.idx = build_index(split); self.scenes = self.idx["scenes"]; self.poses = self.idx["poses"]
    def n(self, s): return len(self.idx["paths"][s])
    def get(self, s, f): return torch.from_numpy(load_label(self.idx["paths"][s][f]))
