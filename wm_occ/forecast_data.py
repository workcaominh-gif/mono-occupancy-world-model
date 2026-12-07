"""Window dataset over the latent cache (forecast_cache.py). A window = 10 consecutive keyframes of one scene: 4 history + 6 future."""
import os, pickle, numpy as np, torch

def normalise(lat, mean, std): return (lat - mean[None, None, :, None, None]) / std[None, None, :, None, None] if lat.dim() == 5 else (lat - mean[None, :, None, None]) / std[None, :, None, None]

class WinData(torch.utils.data.Dataset):
    def __init__(s, root, split, train=False, n_dec=1):
        s.m = pickle.load(open(f"{root}/meta_{split}.pkl", "rb")); s.root, s.split, s.train, s.n_dec = root, split, train, n_dec
        s.lat = s.lab = None; s.w = s.m["windows"]
    def _open(s):
        if s.lat is None:
            s.lat = np.load(f"{s.root}/lat_{s.split}.npy", mmap_mode="r"); s.lab = np.load(f"{s.root}/lab_{s.split}.npy", mmap_mode="r")
    def __len__(s): return len(s.w)
    def get(s, i, all_labels=False):
        s._open(); o = int(s.w[i]); sl = slice(o, o + 10)
        d = dict(lat=torch.from_numpy(np.asarray(s.lat[sl])), P=torch.from_numpy(s.m["poses"][sl].copy()))
        if all_labels: d["lab"] = torch.from_numpy(np.asarray(s.lab[o + 3:o + 10]))          # frame 3 (last history) + 6 future labels
        else:
            ks = np.random.choice(6, s.n_dec, replace=False); d["ks"] = torch.from_numpy(ks); d["lab"] = torch.from_numpy(np.stack([s.lab[o + 4 + int(k)] for k in ks]))
        return d
    def __getitem__(s, i): return s.get(i)
