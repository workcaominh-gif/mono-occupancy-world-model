"""Stage-B (streaming, history carried) FRONT_CROP equivalence: 1 val scene, first N frames, same seeds, crop off vs on.
 bench_stream.py STREAM_CONFIG CKPT OUT [--frames 10]   (cwd = GaussianWorld repo, venv python)"""
import sys, os, json, pickle, argparse, random, numpy as np, torch
sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mmengine import Config
import front_lib
from utils.iou_eval import IOUEvalBatch
p = argparse.ArgumentParser(); p.add_argument("config"); p.add_argument("ckpt"); p.add_argument("out"); p.add_argument("--frames", type=int, default=10); p.add_argument("--cache", default="/content/cache"); a = p.parse_args()
os.makedirs(a.out, exist_ok=True); cfg = Config.fromfile(a.config)
from model import build_model
from dataset import OPENOCC_DATASET, OPENOCC_DATAWRAPPER, custom_collate_fn
from torch.utils.data import DataLoader
from loss import GPD_LOSS
front_lib.install_cache(a.cache, 0.5)
d = pickle.load(open(cfg.val_dataset_config.imageset, "rb")); ks = sorted(d["infos"])[:1]; d["infos"] = {k: d["infos"][k] for k in ks}; pickle.dump(d, open(a.out + "/v1.pkl", "wb"))
vdc = dict(cfg.val_dataset_config); vdc["imageset"] = a.out + "/v1.pkl"
w = OPENOCC_DATAWRAPPER.build(cfg.val_wrapper_config, default_args={'in_dataset': OPENOCC_DATASET.build(vdc)})
imgs, metas, label = next(iter(DataLoader(w, batch_size=1, shuffle=False, num_workers=0, collate_fn=custom_collate_fn)))
imgs, label = imgs.cuda(), label.cuda(); N = min(a.frames, imgs.shape[1]); print("scene frames", imgs.shape[1], "using", N, flush=True)
if os.environ.get("FRONT_BACKBONE_INIT"): cfg.model.backbone.init_cfg = None
model = build_model(cfg.model); c = torch.load(a.ckpt, map_location="cpu"); sd = {k.replace("module.", "", 1): v for k, v in c.get("model", c).items()}
msd = model.state_dict(); print("WARM", model.load_state_dict({k: v for k, v in sd.items() if k in msd and msd[k].shape == v.shape}, strict=False))
model = model.cuda().eval(); loss_func = GPD_LOSS.build(cfg.loss).cuda()
ng = []; model.head.aggregator.register_forward_pre_hook(lambda m, i: ng.append((i[1].shape[1], i[0].shape[1])))   # (#Gaussians incl. empty, #query voxels)
def run(crop):
    front_lib.CROP = crop; random.seed(0); np.random.seed(0); torch.manual_seed(0); ng.clear()
    sem = IOUEvalBatch(18, bs=2, ignore=[0]); geo = IOUEvalBatch(2, bs=2, ignore=[]); h = None; rows = []; hist = []
    with torch.no_grad():
        for i in range(N):
            out = model(imgs=imgs[:, i], metas=metas[0][i], label=label[:, i:i+1], history_anchor=h); h = out["history_anchor"]; hist.append(h[0].clone())
            loss, ld = loss_func(out); bx = out["front_box"]; m = metas[0][i][0]["front_mask"]; m = m[bx] if bx is not None else m
            m = torch.as_tensor(m).cuda().flatten(); pr = out["ce_input"].argmax(1).long().flatten(1)[:, m].cpu(); lb = out["ce_label"].long().flatten(1)[:, m].cpu()
            s1 = IOUEvalBatch(18, bs=2, ignore=[0]); g1 = IOUEvalBatch(2, bs=2, ignore=[]); s1.addBatch(pr, lb); g1.addBatch(((pr > 0) & (pr < 17)).long(), ((lb > 0) & (lb < 17)).long())
            sem.addBatch(pr, lb); geo.addBatch(((pr > 0) & (pr < 17)).long(), ((lb > 0) & (lb < 17)).long())
            rows.append(dict(frame=i, loss=float(loss), CE=ld["CELoss"], Lovasz=ld["LovaszLoss"], cropped=bx is not None, mIoU_frame=float(s1.getIoU()[-1, 1:17].mean()), IoU_frame=float(g1.getIoU()[-1, 1]), n_gauss=ng[-1][0], n_query=ng[-1][1], fill_num=metas[0][i][0].get("fill_num")))
    return rows, float(sem.getIoU()[-1, 1:17].mean()), float(geo.getIoU()[-1, 1]), hist
ro, mo, io_, ho = run(False); rn, mn, in_, hn = run(True)
ro2, mo2, io2, ho2 = run(False)   # noise floor
res = dict(old=ro, new=rn, cum_mIoU_old=mo, cum_mIoU_new=mn, cum_IoU_old=io_, cum_IoU_new=in_, cum_mIoU_old_rerun=mo2,
           max_frame_mIoU_absdiff=max(abs(x["mIoU_frame"] - y["mIoU_frame"]) for x, y in zip(ro, rn)), max_frame_IoU_absdiff=max(abs(x["IoU_frame"] - y["IoU_frame"]) for x, y in zip(ro, rn)),
           max_loss_absdiff=max(abs(x["loss"] - y["loss"]) for x, y in zip(ro, rn)), history_anchor_max_absdiff=max(float((x - y).abs().max()) for x, y in zip(ho, hn)),
           history_anchor_old_vs_old_rerun=max(float((x - y).abs().max()) for x, y in zip(ho, ho2)), all_frames_cropped=all(r["cropped"] for r in rn))
for x, y in zip(ro, rn): print(x["frame"], "old loss %.6f mIoU %.6f IoU %.6f | new loss %.6f mIoU %.6f IoU %.6f | G %d/%d q %d/%d fill %s" % (x["loss"], x["mIoU_frame"], x["IoU_frame"], y["loss"], y["mIoU_frame"], y["IoU_frame"], x["n_gauss"], y["n_gauss"], x["n_query"], y["n_query"], x["fill_num"]))
print({k: v for k, v in res.items() if k not in ("old", "new")}); json.dump(res, open(a.out + "/stream.json", "w"), indent=1); print("DONE")
