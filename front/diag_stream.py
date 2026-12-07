"""Per-frame streaming diagnosis (kept from the Colab diag2.py): per-frame-index mIoU / loss / fill_num and in-wedge Gaussian counts. Env FRONT_WEDGE_FILL=1 etc. as for training. python diag_stream.py --ckpt X --n 3 --modes nohist,stream (cwd = GaussianWorld repo)."""
import sys, os, json, argparse, pickle, numpy as np, torch
sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.environ.get("WM_DIR","/content/wmB")+"/front")
from mmengine import Config
import front_lib
p = argparse.ArgumentParser(); p.add_argument("--ckpt"); p.add_argument("--n", type=int, default=3); p.add_argument("--modes", default="nohist,stream"); p.add_argument("--maxf", type=int, default=40)
p.add_argument("--cfg", default="/content/wmB/front/config_front_r50_stream.py")
a = p.parse_args()
cfg = Config.fromfile(a.cfg)
from model import build_model
from dataset import OPENOCC_DATASET, OPENOCC_DATAWRAPPER, custom_collate_fn
from loss import GPD_LOSS
from torch.utils.data import DataLoader
loss_func = GPD_LOSS.build(cfg.loss).cuda()
front_lib.install_cache("/content/cache", 0.5)
model = build_model(cfg.model)
c = torch.load(a.ckpt, map_location="cpu"); sdw = c.get("model", c.get("state_dict", c)); sdw = {k.replace("module.", "", 1): v for k, v in sdw.items()}
msd = model.state_dict(); print("ckpt keys", len(sdw), "model keys", len(msd), "missing", [k for k in msd if k not in sdw][:10], "unexpected", [k for k in sdw if k not in msd][:10], "step", c.get("step"))
sdw = {k: v for k, v in sdw.items() if k in msd and msd[k].shape == v.shape}
print(model.load_state_dict(sdw, strict=False)); model = model.cuda().eval()
d = pickle.load(open(cfg.val_dataset_config.imageset, "rb")); ks = sorted(d["infos"])[:20]
sel = ks[::max(1, 20 // a.n)][:a.n] if False else ks[:a.n]
d["infos"] = {k: d["infos"][k] for k in sel}; pickle.dump(d, open("/content/work/diag_val_sub.pkl", "wb"))
vdc = dict(cfg.val_dataset_config); vdc["imageset"] = "/content/work/diag_val_sub.pkl"
w = OPENOCC_DATAWRAPPER.build(cfg.val_wrapper_config, default_args={'in_dataset': OPENOCC_DATASET.build(vdc)})
vl = DataLoader(w, batch_size=1, shuffle=False, num_workers=2, collate_fn=custom_collate_fn)
def miou(conf):
    iou = []
    for cl in range(1, 17):
        tp = conf[cl, cl]; fn = conf[cl].sum() - tp; fp = conf[:, cl].sum() - tp
        if tp + fn > 0: iou.append(tp / max(tp + fp + fn, 1))
    return 100 * float(np.mean(iou)) if iou else float('nan')
for mode in a.modes.split(","):
    tot = np.zeros((18, 18)); perf = {}; losses = {}; nfill = {}
    with torch.no_grad():
        for si, (imgs, metas, label) in enumerate(vl):
            imgs, label = imgs.cuda(), label.cuda(); h = None
            for i in range(min(imgs.shape[1], a.maxf)):
                mt = metas[0][i][0]
                if i > 0 and "lidar2global" in mt:
                    L = [np.array(x) for x in mt["lidar2global"]]
                    if i == 1 and si == 0: print("PRE-POSE prev->cur translation", (np.linalg.inv(L[1]) @ L[0])[:3, 3], "rot trace", np.trace((np.linalg.inv(L[1]) @ L[0])[:3,:3]), flush=True)
                    if mode.endswith("ident"): mt["lidar2global"] = [L[1], L[1]]
                    if mode.endswith("inv"): mt["lidar2global"] = [L[1], L[0]]
                out = model(imgs=imgs[:, i], metas=metas[0][i], label=label[:, i:i+1], history_anchor=h)
                h = out["history_anchor"] if mode.startswith("stream") else None
                if mode == "stream_drop5" and i % 5 == 4: h = None
                if mode.startswith("stream") and i in (0,1,2,5,10,20,30,39):
                    an = out["history_anchor"][0].reshape(-1, out["history_anchor"][0].shape[-1]); xyz = model.future_decoder.get_xyz(an[None, None])[0, 0]; vox = ((xyz - torch.tensor([-50.,-50.,-5.], device=xyz.device)) / 0.5).floor().long().clamp(0,199); vox[:,2] = ((xyz[:,2]+5)/0.5).floor().long().clamp(0,15)
                    mk = torch.as_tensor(metas[0][i][0]["front_mask"]).cuda(); inw = mk[vox[:,0],vox[:,1],vox[:,2]]
                    print(f"  ANCHORS scene{si} frame{i}: in-wedge {int(inw.sum())}/{an.shape[0]}; q|scale|(50/99/99.9/max) {[round(float(x),1) for x in torch.quantile(an[:,3:6].abs().flatten()[:2000000].float(), torch.tensor([.5,.99,.999],device=an.device))]+[round(float(an[:,3:6].abs().max()),1)]} sem q(.1/50/99/99.9/max) {[round(float(x),1) for x in torch.quantile(an[:,10:].flatten()[:2000000].float(), torch.tensor([.001,.5,.99,.999],device=an.device))]+[round(float(an[:,10:].max()),1)]} mean|scale| {float(an[:,3:6].abs().mean()):.2f} mean|sem| {float(an[:,10:].abs().mean()):.2f} max|sem| {float(an[:,10:].abs().max()):.1f}; y range {float(xyz[:,1].min()):.0f}..{float(xyz[:,1].max()):.0f}", flush=True)
                try: l = float(loss_func(out)[0])
                except Exception as e: l = float('nan')
                pr = out["ce_input"][-1:].argmax(1).long().flatten(); lb = out["ce_label"][-1:].long().flatten()
                m = torch.as_tensor(metas[0][i][0]["front_mask"]).cuda().flatten(); pr, lb = pr[m].cpu().numpy(), lb[m].cpu().numpy()
                cf = np.bincount(lb * 18 + pr, minlength=324).reshape(18, 18).astype(float)
                tot += cf; perf.setdefault(i, np.zeros((18, 18))); perf[i] += cf; losses.setdefault(i, []).append(l); nfill.setdefault(i, []).append(metas[0][i].get("fill_num", -1) if isinstance(metas[0][i], dict) else metas[0][i][0].get("fill_num", -1))
    print(f"MODE {mode} overall mIoU {miou(tot):.2f}")
    print("per-frame idx: mIoU | loss | fill_num")
    bins = [(0, 1), (1, 2), (2, 3), (3, 5), (5, 10), (10, 20), (20, 40), (5, 40)]
    for lo, hi in bins:
        cf = sum(perf[i] for i in range(lo, hi) if i in perf); ls = [x for i in range(lo, hi) if i in losses for x in losses[i]]; fl = [x for i in range(lo, hi) if i in nfill for x in nfill[i]]
        if isinstance(cf, np.ndarray): print(f"  frames {lo}-{hi-1}: mIoU {miou(cf):.2f} loss {np.nanmean(ls):.3f} fill {np.mean(fl):.0f}")
