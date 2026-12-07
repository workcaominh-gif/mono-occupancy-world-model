"""Runs ON THE CUDA BOX (venv_gw): dump reference inputs / intermediates / outputs of the front Stage A model for the phone port.

  cd /content/gw_work/GaussianWorld && PYTHONPATH=$PWD python <this> CKPT_MODEL_ONLY.pth OUT_DIR

Reference = fp32 everywhere (TF32 off), FRONT_GPU_INV=1 (same covariance inverse as the training evals), FRONT_BGR=1.
Also records, for every spconv call, which row won each voxel's hash slot: spconv 2.3.6 SubMConv3d is order-dependent when
two Gaussians share a voxel (and the winner is a GPU race), so the Mac replica can only be compared bit-for-bit-ish with
the winners this very run used. Small GPU footprint: batch 1, no dataloader workers, <= 4 threads."""
import os, sys, json, time, hashlib
os.environ["FRONT_BGR"] = "1"; os.environ["FRONT_AMP"] = "fp32"; os.environ["FRONT_GPU_INV"] = "1"
os.environ.pop("FRONT_CROP", None); os.environ.pop("FRONT_TF32", None); os.environ.pop("SPCONV_ALLOW_TF32", None)
import numpy as np, torch
sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.environ.get("FRONT_DIR", "/content/wm0/front"))
torch.set_num_threads(4)
import cv2; cv2.setNumThreads(1)
torch.cuda.set_per_process_memory_fraction(float(os.environ.get("GPU_FRAC", "0.2")))
torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True
torch.backends.cudnn.allow_tf32 = False; torch.backends.cuda.matmul.allow_tf32 = False
import front_lib
from mmengine import Config
import spconv.pytorch as spconv
from spconv.pytorch import ops as spops

ckpt, out = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok=True)
N_EVAL = int(os.environ.get("N_EVAL", "40")); N_REF = 5; N_FULL = 2

# ---- spconv winner capture
CALLS = []
_orig = spops.get_indice_pairs
def _cap(indices, *a, **k):
    r = _orig(indices, *a, **k)
    CALLS.append((indices.detach().cpu().numpy().copy(), r[1].detach().cpu().numpy().copy(), r[2].detach().cpu().numpy().copy()))
    return r
spops.get_indice_pairs = _cap

def winners(call):
    """winner[i] = the row stored in the hash table for row i's voxel (lowest row if the voxel has no occupied neighbour, where it does not matter)."""
    idx, pairs, num = call; n = len(idx)
    key = (idx[:, 1].astype(np.int64) * 1000 + idx[:, 2]) * 1000 + idx[:, 3]
    uk, inv = np.unique(key, return_inverse=True)
    low = np.full(len(uk), n, np.int64); np.minimum.at(low, inv, np.arange(n))
    win = np.full(len(uk), -1, np.int64); c = pairs.shape[1] // 2
    for f in range(pairs.shape[1]):
        if f == c or num[f] == 0: continue
        w = pairs[0, f, :num[f]] if f > c else pairs[1, f, :num[f]]
        u = inv[w]
        assert np.all((win[u] == -1) | (win[u] == w)), "two winners for one voxel"
        win[u] = w
        assert np.all(win[u] == w), "inconsistent winners inside one filter"
    cnt = np.bincount(inv, minlength=len(uk))
    stats = dict(rows=n, voxels=int(len(uk)), dup_voxels=int((cnt > 1).sum()), dup_rows=int(cnt[cnt > 1].sum()),
                 dup_voxels_with_neighbour=int(((cnt > 1) & (win >= 0)).sum()), win_is_min=int(((cnt > 1) & (win == low)).sum()))
    win = np.where(win >= 0, win, low)
    return win[inv].astype(np.int32), stats

cfg = Config.fromfile(os.environ.get("CONFIG", "/content/wm0/front/config_front_cached.py")); cfg.model.backbone.init_cfg = None
from model import build_model
from dataset import OPENOCC_DATASET, OPENOCC_DATAWRAPPER, custom_collate_fn
meta_cache = front_lib.install_cache("/content/cache", 0.5)
model = build_model(cfg.model)
sd = torch.load(ckpt, map_location="cpu"); step = sd.get("step"); sd = sd.get("model", sd)
sd = {k.replace("module.", "", 1): v for k, v in sd.items()}
r = model.load_state_dict(sd, strict=True); print("loaded step", step, r, flush=True)
model.cuda().eval()
ds = OPENOCC_DATASET.build(cfg.val_dataset_config)
wr = OPENOCC_DATAWRAPPER.build(cfg.val_wrapper_config, default_args={'in_dataset': ds})
n = len(wr); print("val frames", n, flush=True)
# 5 reference frames spread over the val set first, then more frames (argmax + inputs only) for a wider agreement / IoU check
ref_ids = [int(round(n * (i + 0.5) / N_REF)) for i in range(N_REF)]
more = [int(round(n * (i + 0.25) / N_EVAL)) for i in range(N_EVAL)]
ids = ref_ids + [i for i in more if i not in ref_ids][:N_EVAL - N_REF]

CAP = {}
def hook(name):
    def f(mod, inp, o): CAP[name] = o.detach().float().cpu().numpy().copy()   # .copy(): the encoder adds anchor_embed in place afterwards
    return f
for i, (op, l) in enumerate(zip(model.encoder.operation_order, model.encoder.layers)):
    l.register_forward_hook(hook(f"enc{i:02d}_{op}"))
def neck_hook(mod, inp, o):
    for i, x in enumerate(o): CAP[f"fpn{i}"] = x.detach().float().cpu().numpy().copy()
model.neck.register_forward_hook(neck_hook)
_pga = model.head.prepare_gaussian_args
def pga(g):
    r = _pga(g)
    for k, v in zip(("means", "origi_opa", "opacities", "scales", "covinv"), r): CAP["gauss_" + k] = v.detach().float().cpu().numpy().copy()
    return r
model.head.prepare_gaussian_args = pga

@torch.no_grad()
def forward(imgs, metas, label):
    CALLS.clear(); CAP.clear()
    o = model(imgs=imgs, metas=[dict(metas[0])], label=label, test_mode=True)
    m = torch.as_tensor(metas[0]["front_mask"]).cuda()
    logits = o["ce_input"][:, :, m]              # (2 returned layers, 18, M)
    anchors = np.stack([CAP[k] for k in sorted(CAP) if k.endswith("_refine")])
    w = [winners(c) for c in CALLS]
    return logits.cpu().numpy(), anchors, np.stack([x[0] for x in w]), [x[1] for x in w], o["ce_label"][:, m].cpu().numpy()

info = dict(ckpt_step=step, val_len=n, ref_ids=ref_ids, ids=ids, torch=torch.__version__, spconv=spconv.__version__ if hasattr(spconv, "__version__") else "2.3.6",
            gpu=torch.cuda.get_device_name(), frames=[])
for k, i in enumerate(ids):
    t0 = time.time()
    dsi = wr.dataset
    imgs_np, metas, occ = wr[i]
    fn = dsi.nusc_infos[dsi.scene_name_table[i]][dsi.scene_idx_table[i]]["cams"]["CAM_FRONT"]["data_path"]
    import dataset.dataset_nusc_surroundocc as d1
    raw = np.asarray(d1.imread(fn, "unchanged"))
    imgs, metas_l, label = custom_collate_fn([(imgs_np, metas, occ)])
    imgs, label = imgs.cuda(), label.cuda()
    os.environ["FRONT_AMP"] = "fp32"
    logits, anchors, win, wstats, lab = forward(imgs, metas_l, label)
    cap = dict(CAP)
    d = dict(raw_bgr=np.array(raw, np.uint8), lidar2img=np.array(metas["lidar2img"][0][0], np.float64), img_aug_matrix=np.array(metas["img_aug_matrix"][0, 0], np.float64),
             img_shape=np.array(metas["img_shape"][0][:2], np.int64), front_mask=np.packbits(metas["front_mask"].reshape(-1)),
             label=np.array(occ[0], np.uint8), winners=win, argmax_fp32=logits[-1].argmax(0).astype(np.uint8))
    rec = dict(k=k, index=i, file=os.path.basename(fn), scene=metas["scene_name"], mask_voxels=int(metas["front_mask"].sum()), spconv=wstats)
    os.environ["FRONT_AMP"] = "bf16"
    lb16 = forward(imgs, metas_l, label)[0]
    d["argmax_bf16"] = lb16[-1].argmax(0).astype(np.uint8)
    rec["bf16_vs_fp32_argmax"] = float((d["argmax_bf16"] == d["argmax_fp32"]).mean())
    if k < N_REF:
        os.environ["FRONT_AMP"] = "fp32"
        d.update(imgs=imgs[0, 0].cpu().numpy(), logits=logits.astype(np.float32), anchors=anchors.astype(np.float32))
        for key in cap:
            if key.startswith("gauss_"): d[key] = cap[key]
        if k < N_FULL:
            for key in cap:
                if key.startswith(("enc", "fpn")): d[key] = cap[key]
        # CUDA run-to-run repeatability (the floor any replica can be compared against)
        reps = []
        for _ in range(3):
            l2, a2, w2, _, _ = forward(imgs, metas_l, label)
            reps.append(dict(max_abs_logit=float(np.abs(l2 - logits).max()), argmax_agree=float((l2[-1].argmax(0) == logits[-1].argmax(0)).mean()),
                             winners_changed=int((w2 != win).sum()), max_abs_anchor=float(np.abs(a2 - anchors).max())))
        rec["cuda_repeat"] = reps
    np.savez(f"{out}/frame_{k:03d}.npz", **d)
    rec["seconds"] = round(time.time() - t0, 2); info["frames"].append(rec)
    print(json.dumps(rec), flush=True)
info["peak_mem_GB"] = torch.cuda.max_memory_allocated() / 1e9
json.dump(info, open(f"{out}/info.json", "w"), indent=1)
print("DONE peak GB", info["peak_mem_GB"])
