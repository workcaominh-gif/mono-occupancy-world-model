"""Score Stage A + several Stage B-fuse checkpoints in ONE streaming pass (shared Stage A logits), per-scene confusion + per-scene flicker counts,
then scene-level paired bootstrap (fused - Stage A) of mIoU, IoU and relative static flicker change, plus per-scene win counts.
  python eval_fuse_multi.py STREAM_CONFIG STAGEA_CKPT --ckpts name=path,name=path --out out.json [--gpu-frac 0.3]"""
import os, sys, json, argparse, numpy as np, torch
sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mmengine import Config
import front_lib, fuse_lib as FL, stageB_eval as SB
from stream_eval_lib import EMPTY, GRID
p = argparse.ArgumentParser(); p.add_argument("config"); p.add_argument("stagea_ckpt"); p.add_argument("--ckpts", required=True); p.add_argument("--out", required=True)
p.add_argument("--stagea-config", default="/content/wm0/front/config_front_cached.py"); p.add_argument("--scenes", type=int, default=20); p.add_argument("--boot", type=int, default=5000)
p.add_argument("--cache", default="/content/cache"); p.add_argument("--scale", type=float, default=0.5); p.add_argument("--work", default="/dev/shm/ci/eval"); p.add_argument("--workers", type=int, default=3); p.add_argument("--gpu-frac", type=float, default=0.3)
a = p.parse_args()
torch.cuda.set_per_process_memory_fraction(a.gpu_frac); torch.backends.cudnn.benchmark = False; dev = torch.device("cuda")
front_lib.install_cache(a.cache, a.scale); cfg_s = Config.fromfile(a.config); _, stageA, info = FL.load_frozen_stageA(a.stagea_config, a.stagea_ckpt)
nets = {}
for kv in a.ckpts.split(","):
    n, pth = kv.split("=", 1); c = torch.load(pth, map_location="cpu"); C = c.get("C", 48); net = FL.FuseNet(C=C).to(dev).eval(); net.load_state_dict(c["net"]); nets[n] = (net, C, c.get("step"))
    print(n, "C", C, "step", c.get("step"), flush=True)
names = ["single"] + list(nets); acc = {n: SB.Acc(dev) for n in names}; pair_sc = {n: [] for n in names}
vl = FL.make_stream_loader(cfg_s, a.scenes, a.work, a.workers); box = FL.get_box(); nsc = 0
with torch.no_grad():
    for imgs, metas, label in vl:
        nsc += 1; imgs, label = imgs.to(dev), label.to(dev); n, masks, l2g = FL.scene_meta(metas, label, dev); labs = [label[0, i].long() for i in range(n)]
        sts = {k: FL.Stream() for k in nets}; preds = {k: [] for k in names}
        for i in range(n):
            np.random.seed(1000 + i); torch.manual_seed(1000 + i)
            L = FL.stageA_logits(stageA, imgs, metas, label, i)
            pe = lambda lg: torch.where(masks[i], lg.argmax(0), torch.full_like(labs[i], EMPTY)).to(torch.uint8)
            out = {"single": pe(L)}
            for k, (net, _, _) in nets.items(): out[k] = pe(FL.full_logits(L, FL.fuse_step(net, sts[k], L, masks[i], l2g[i], box), box))
            for k in names: preds[k].append(out[k]); acc[k].add(out[k], labs[i], i)
        for k in names: acc[k].end_scene()
        ps = {k: torch.zeros(8, dtype=torch.float64, device=dev) for k in names}
        for i in range(1, n):
            fi = SB.pull_idx(l2g[i - 1], l2g[i], dev); R = masks[i] & SB.warp(masks[i - 1], fi, False) & fi[1].reshape(GRID); Lw = SB.warp(labs[i - 1], fi, 0)
            for k in names: ps[k] += SB.pair_counts(preds[k][i], SB.warp(preds[k][i - 1], fi, EMPTY), labs[i], Lw, R)
        for k in names: pair_sc[k].append(ps[k].cpu().numpy())
        print("scene", nsc, n, flush=True)
cm = {k: np.stack(acc[k].scene) for k in names}; pr = {k: np.stack(pair_sc[k]) for k in names}
S = len(cm["single"]); rng = np.random.RandomState(0); ix_all = [rng.randint(0, S, S) for _ in range(a.boot)]
def met(c): s = SB.cm_stats(c); return 100 * s["miou"], 100 * s["iou_geo"]
def flk(x): return x[:, 0].sum() / x[:, 1].sum()
res = {"info": str(info), "scenes": S, "boot": a.boot, "cands": {}}
bA = [(met(cm["single"][ix].sum(0)), flk(pr["single"][ix])) for ix in ix_all]
pa = met(cm["single"].sum(0)); res["single"] = dict(miou=pa[0], iou=pa[1], flicker=float(flk(pr["single"])))
sc = lambda c: [met(c[i]) for i in range(S)]; scA = sc(cm["single"])
for k in nets:
    bF = [(met(cm[k][ix].sum(0)), flk(pr[k][ix])) for ix in ix_all]
    dm = np.array([f[0][0] - b[0][0] for f, b in zip(bF, bA)]); di = np.array([f[0][1] - b[0][1] for f, b in zip(bF, bA)]); df = np.array([f[1] / b[1] - 1 for f, b in zip(bF, bA)]) * 100
    pf = met(cm[k].sum(0)); scF = sc(cm[k]); ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    res["cands"][k] = dict(step=nets[k][2], C=nets[k][1], miou=pf[0], iou=pf[1], flicker=float(flk(pr[k])), d_miou=pf[0] - pa[0], d_miou_boot_mean=float(dm.mean()), d_miou_ci=ci(dm),
        d_iou=pf[1] - pa[1], d_iou_boot_mean=float(di.mean()), d_iou_ci=ci(di), d_flick_rel_pct=float(100 * (flk(pr[k]) / flk(pr["single"]) - 1)), d_flick_boot_mean=float(df.mean()), d_flick_ci=ci(df),
        wins_miou=int(sum(f[0] > b[0] for f, b in zip(scF, scA))), wins_iou=int(sum(f[1] > b[1] for f, b in zip(scF, scA))),
        scene_d_miou=[f[0] - b[0] for f, b in zip(scF, scA)], scene_d_iou=[f[1] - b[1] for f, b in zip(scF, scA)])
json.dump(res, open(a.out, "w"), indent=1, default=float)
for k, v in res["cands"].items(): print(k, {x: (round(y, 3) if isinstance(y, float) else y) for x, y in v.items() if not x.startswith("scene")}, flush=True)
print("A", res["single"])
