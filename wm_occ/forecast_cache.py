"""Latent cache for the forecaster: encode every train/val keyframe ONCE with the frozen VAE (posterior mean).
Writes to --out (default /dev/shm/wm_latents):  lat_{split}.npy fp16 (N,64,50,50)   lab_{split}.npy uint8 (N,200,200,16) (dense GT, for the decoded loss + eval)
meta_{split}.pkl: poses (N,4,4) lidar2global float64, scene (N) int, frame (N) int, scenes [names], windows (W,) flat index of the first of 10 consecutive frames
in one scene (4 history + 6 future).  lat_stats.pt: per-channel mean/std of the train latents (the forecaster works on normalised latents).
Ego alignment is done on the fly in latent space (forecast_model.prepare), so exactly one latent per frame is stored.
  python forecast_cache.py [--vae CKPT | --stub] [--max_scenes N] [--out DIR] [--splits train val]"""
import os, sys, time, pickle, argparse, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wm_data import build_index, load_label

VAE_DIR = "work/runs/wm_occ/vae"

class StubVAE(torch.nn.Module):
    """shape-compatible stand-in for wm_vae.OccVAE (smoke tests only): encode -> mu (B,64,50,50), decode -> logits (B,18,200,200,16)"""
    def __init__(s, lat=64):
        super().__init__(); s.emb = torch.nn.Embedding(18, 4); s.e = torch.nn.Conv2d(64, lat, 4, 4); s.d = torch.nn.ConvTranspose2d(lat, 16 * 18, 4, 4)
    def encode(s, occ):
        o = occ.long(); e = s.emb(o); B, X, Y, Z, E = e.shape
        mu = s.e(e.permute(0, 3, 4, 1, 2).reshape(B, Z * E, X, Y)); return mu, torch.zeros_like(mu)
    def decode(s, z):
        o = s.d(z); B, _, X, Y = o.shape; return o.reshape(B, 16, 18, X, Y).permute(0, 2, 3, 4, 1)

def load_vae(path=None, stub=False, dev="cuda"):
    if stub: return StubVAE().to(dev).eval()
    from wm_vae import OccVAE
    net = OccVAE(); ck = torch.load(path or os.path.join(VAE_DIR, "best.pt"), map_location="cpu")
    net.load_state_dict(ck["net"]); net = net.to(dev).eval()
    for p in net.parameters(): p.requires_grad_(False)
    return net

class _Frames(torch.utils.data.Dataset):
    def __init__(s, paths): s.p = paths
    def __len__(s): return len(s.p)
    def __getitem__(s, i): return torch.from_numpy(load_label(s.p[i]))

def build_split(split, vae, out, max_scenes=None, bs=16, workers=4, dev="cuda"):
    idx = build_index(split); ns = len(idx["scenes"]) if not max_scenes else min(max_scenes, len(idx["scenes"]))
    paths, poses, scene, frame, windows = [], [], [], [], []
    for s in range(ns):
        F = len(idx["paths"][s]); o = len(paths)
        paths += idx["paths"][s]; poses.append(idx["poses"][s]); scene += [s] * F; frame += list(range(F)); windows += list(range(o, o + F - 9))
    N = len(paths); poses = np.concatenate(poses)
    pickle.dump(dict(poses=poses, scene=np.array(scene), frame=np.array(frame), scenes=idx["scenes"][:ns], windows=np.array(windows), N=N), open(f"{out}/meta_{split}.pkl", "wb"))
    lat = np.lib.format.open_memmap(f"{out}/lat_{split}.npy", "w+", np.float16, (N, 64, 50, 50))
    lab = np.lib.format.open_memmap(f"{out}/lab_{split}.npy", "w+", np.uint8, (N, 200, 200, 16))
    dl = torch.utils.data.DataLoader(_Frames(paths), batch_size=bs, num_workers=workers, shuffle=False, prefetch_factor=4)
    i = 0; t0 = time.time()
    with torch.no_grad():
        for occ in dl:
            with torch.autocast("cuda", dtype=torch.bfloat16): mu, _ = vae.encode(occ.to(dev))
            lat[i:i + len(occ)] = mu.float().cpu().numpy().astype(np.float16); lab[i:i + len(occ)] = occ.numpy(); i += len(occ)
            if (i // bs) % 100 == 0: print(f"{split} {i}/{N} {i / (time.time() - t0):.0f} fr/s", flush=True)
    lat.flush(); lab.flush(); return N, len(windows)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--vae", default=None); ap.add_argument("--stub", action="store_true"); ap.add_argument("--max_scenes", type=int, default=None)
    ap.add_argument("--out", default="/dev/shm/wm_latents"); ap.add_argument("--splits", nargs="+", default=["val", "train"]); ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--gpu_frac", type=float, default=0.0)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    if a.gpu_frac: torch.cuda.set_per_process_memory_fraction(a.gpu_frac)
    vae = load_vae(a.vae, a.stub)
    for sp in a.splits:
        N, W = build_split(sp, vae, a.out, a.max_scenes, workers=a.workers); print(f"{sp}: {N} frames {W} windows", flush=True)
        if sp == "train":
            l = np.load(f"{a.out}/lat_train.npy", mmap_mode="r"); sub = np.asarray(l[::max(1, N // 2000)]).astype(np.float32)
            torch.save(dict(mean=torch.tensor(sub.mean((0, 2, 3))), std=torch.tensor(sub.std((0, 2, 3)) + 1e-6)), f"{a.out}/lat_stats.pt")
        open(f"{a.out}/DONE_{sp}", "w").write("ok")
