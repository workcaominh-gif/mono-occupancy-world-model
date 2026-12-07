"""Profile + FRONT_CROP equivalence/speed benchmark (dev tool; never touches a running job). cwd = GaussianWorld repo, venv python.
 bench_crop.py CONFIG CKPT OUT_DIR [--scenes 4] [--steps 24] [--cache /content/cache]
Phases: (1) coverage of the crop box by per-sample wedge masks (train loader, flip aug) (2) eval equivalence + interleaved speed old vs new
(3) train-loss/grad equivalence (no optimizer step) + interleaved fwd+loss+bwd speed (4) component profile (train steps incl. optimizer, eval frames)."""
import sys, os, time, json, argparse, pickle, numpy as np, torch
sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mmengine import Config
import front_lib
from utils.iou_eval import IOUEvalBatch
p = argparse.ArgumentParser(); p.add_argument("config"); p.add_argument("ckpt"); p.add_argument("out")
p.add_argument("--scenes", type=int, default=4); p.add_argument("--steps", type=int, default=24); p.add_argument("--cache", default="/content/cache")
p.add_argument("--cover", type=int, default=300); p.add_argument("--workers", type=int, default=2)
a = p.parse_args(); os.makedirs(a.out, exist_ok=True)
torch.backends.cudnn.benchmark = True; torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
cfg = Config.fromfile(a.config)
from model import build_model
from dataset import OPENOCC_DATASET, OPENOCC_DATAWRAPPER, custom_collate_fn
from torch.utils.data import DataLoader
from loss import GPD_LOSS
R = {}
def P(*s): print(*s, flush=True)
front_lib.install_cache(a.cache, 0.5)
def loader(dc, wc, shuffle):
    w = OPENOCC_DATAWRAPPER.build(wc, default_args={'in_dataset': OPENOCC_DATASET.build(dc)})
    return DataLoader(w, batch_size=1, shuffle=shuffle, num_workers=a.workers, collate_fn=custom_collate_fn, pin_memory=False, persistent_workers=False)
d = pickle.load(open(cfg.val_dataset_config.imageset, "rb")); ks = sorted(d["infos"])[:a.scenes]; d["infos"] = {k: d["infos"][k] for k in ks}
sub = a.out + "/val_sub.pkl"; pickle.dump(d, open(sub, "wb")); vdc = dict(cfg.val_dataset_config); vdc["imageset"] = sub
if os.environ.get("FRONT_BACKBONE_INIT"): cfg.model.backbone.init_cfg = None
model = build_model(cfg.model); c = torch.load(a.ckpt, map_location="cpu"); sd = c.get("model", c.get("state_dict", c))
P("load", model.load_state_dict({k.replace("module.", "", 1): v for k, v in sd.items()}, strict=False), "ckpt step", c.get("step"))
model = model.cuda(); loss_func = GPD_LOSS.build(cfg.loss).cuda()
box = front_lib.crop_box(); bs_ = tuple(s.stop - s.start for s in box); nom = np.load(os.environ.get("FRONT_MASK_NPY", "/content/front_out/front_mask.npy"))
R["box"] = dict(slices=[[s.start, s.stop] for s in box], shape=bs_, voxels=int(np.prod(bs_)), frac_of_grid=float(np.prod(bs_) / 640000), wedge_voxels=int(nom.sum()), wedge_frac_of_box=float(nom.sum() / np.prod(bs_)),
                tight_nominal_only=[[int(np.nonzero(nom.any(tuple(j for j in range(3) if j != ax)))[0][i]) for i in (0, -1)] for ax in range(3)])
P("BOX", R["box"])
def sync(): torch.cuda.synchronize(); return time.perf_counter()

# ---------------------------------------------------------------- (1) coverage on train-aug samples (flip on) + val
front_lib.CROP = True; n = inside = 0; over = 0; U = np.zeros((200, 200, 16), bool); tl = loader(cfg.train_dataset_config, cfg.train_wrapper_config, True)
for i, (imgs, metas, label) in enumerate(tl):
    m = metas[0]["front_mask"]; U |= m; n += 1; o = int(m.sum() - m[box].sum()); inside += o == 0; over = max(over, o)
    if n >= a.cover: break
R["union_bbox_train_samples"] = [[int(np.nonzero(U.any(tuple(j for j in range(3) if j != ax)))[0][i]) for i in (0, -1)] for ax in range(3)]
R["coverage_train"] = dict(samples=n, fully_inside_box=int(inside), max_voxels_outside=over); P("COVERAGE", R["coverage_train"]); del tl

# ---------------------------------------------------------------- frames for equivalence/speed
vl = loader(vdc, cfg.val_wrapper_config, False); frames = []
for imgs, metas, label in vl: frames.append((imgs.cuda(), metas, label.cuda()))
P("frames", len(frames)); R["frames"] = len(frames)

def run_eval_frame(f, crop):
    front_lib.CROP = crop; imgs, metas, label = f
    out = model(imgs=imgs, metas=metas, label=label, test_mode=True)
    pr = out["ce_input"].argmax(1).long(); lb = out["ce_label"].long(); bx = out.get("front_box")
    mm = metas[0]["front_mask"]; mm = mm[bx] if bx is not None else mm
    m = torch.as_tensor(mm).cuda().flatten(); return pr.flatten(1)[:, m], lb.flatten(1)[:, m], out, m
model.eval(); acc = {k: dict(sem=IOUEvalBatch(18, bs=2, ignore=[0]), geo=IOUEvalBatch(2, bs=2, ignore=[])) for k in ("old", "new")}
tt = {"old": [], "new": []}; mism = 0; tot = 0; maxlogit = 0.0; fallback = 0; order = ["old", "new"]; nf_logit = 0.0; nf_mism = 0; nf_tot = 0
with torch.no_grad():
    for fi, f in enumerate(frames):        # interleaved: alternate which goes first
        res = {}
        for k in (order if fi % 2 == 0 else order[::-1]):
            t0 = sync(); pr, lb, out, m = run_eval_frame(f, k == "new"); t1 = sync(); tt[k].append(t1 - t0); res[k] = (pr, lb, out, m)
            if k == "new" and out.get("front_box") is None: fallback += 1
        for k in ("old", "new"):
            pr, lb = res[k][0].cpu(), res[k][1].cpu(); acc[k]["sem"].addBatch(pr, lb); acc[k]["geo"].addBatch(((pr > 0) & (pr < 17)).long(), ((lb > 0) & (lb < 17)).long())
        mism += int((res["old"][0] != res["new"][0]).sum()); tot += res["old"][0].numel()
        # logits on the wedge voxels: old (full) vs new (box)
        oo, nn_ = res["old"][2], res["new"][2]
        if nn_.get("front_box") is not None:
            lo = oo["ce_input"][(slice(None), slice(None)) + nn_["front_box"]]; mk = torch.as_tensor(f[1][0]["front_mask"][nn_["front_box"]]).cuda()
            maxlogit = max(maxlogit, float((lo[:, :, mk] - nn_["ce_input"][:, :, mk]).abs().max()))
        if fi % 4 == 0:   # noise floor: the same old (full-grid) path run a second time (atomicAdd order / cudnn autotune)
            _, _, o2, _ = run_eval_frame(f, False); nf_logit = max(nf_logit, float((o2["ce_input"] - oo["ce_input"]).abs().max())); nf_mism += int((o2["ce_input"].argmax(1) != oo["ce_input"].argmax(1)).sum())
            nf_tot += oo["ce_input"].argmax(1).numel(); del o2
        del res
def summ(k):
    s = acc[k]["sem"].getIoU(); g = acc[k]["geo"].getIoU()
    return dict(mIoU=float(s[:, 1:17].mean(-1)[-1]), IoU=float(g[-1, 1]), per_class=[float(x) for x in s[-1, 1:17]])
so, sn = summ("old"), summ("new")
R["eval_equiv"] = dict(old=so, new=sn, mIoU_absdiff=abs(so["mIoU"] - sn["mIoU"]), IoU_absdiff=abs(so["IoU"] - sn["IoU"]), per_class_max_absdiff=float(np.abs(np.array(so["per_class"]) - np.array(sn["per_class"])).max()),
                       pred_mismatch_voxels=mism, voxels_compared=tot, max_logit_absdiff=maxlogit, fallback_frames=fallback, noise_floor_old_vs_old=dict(max_logit_absdiff=nf_logit, pred_mismatch_voxels_fullgrid=nf_mism, voxels=nf_tot))
w = 3; R["eval_speed_ms"] = {k: dict(mean=1000 * float(np.mean(v[w:])), median=1000 * float(np.median(v[w:]))) for k, v in tt.items()}
R["eval_speed_ms"]["speedup_mean"] = R["eval_speed_ms"]["old"]["mean"] / R["eval_speed_ms"]["new"]["mean"]
P("EVAL_EQUIV", json.dumps(R["eval_equiv"])); P("EVAL_SPEED", json.dumps(R["eval_speed_ms"]))

# ---------------------------------------------------------------- (3) train: loss/grad equivalence + speed
model.train(); model.backbone.train(); params = [q for q in model.parameters() if q.requires_grad]
def train_step(f, crop, seed=0):
    front_lib.CROP = crop; imgs, metas, label = f; torch.manual_seed(seed); np.random.seed(seed)
    t0 = sync(); out = model(imgs=imgs, metas=metas, label=label); loss, ld = loss_func(out); t1 = sync()
    for q in params: q.grad = None
    loss.backward(); t2 = sync(); return float(loss), ld, t1 - t0, t2 - t1
eq = []
for fi in range(min(5, len(frames))):
    f = frames[fi * (len(frames) // 5)]
    lo, ldo, _, _ = train_step(f, False, fi); go = torch.cat([q.grad.flatten() for q in params if q.grad is not None]).clone()
    ln, ldn, _, _ = train_step(f, True, fi); gn = torch.cat([q.grad.flatten() for q in params if q.grad is not None])
    eq.append(dict(loss_old=lo, loss_new=ln, ce_old=ldo.get("CELoss"), ce_new=ldn.get("CELoss"), lovasz_old=ldo.get("LovaszLoss"), lovasz_new=ldn.get("LovaszLoss"), loss_absdiff=abs(lo - ln),
                   gradnorm_old=float(go.norm()), gradnorm_new=float(gn.norm()), grad_max_absdiff=float((go - gn).abs().max()), grad_rel_l2=float((go - gn).norm() / go.norm()),
                   grad_cos=float(torch.nn.functional.cosine_similarity(go, gn, dim=0))))
R["train_equiv"] = eq; P("TRAIN_EQUIV", json.dumps(eq))
tf = {"old": [], "new": []}; tb = {"old": [], "new": []}; torch.cuda.reset_peak_memory_stats(); pk = {}
for si in range(a.steps + 4):
    f = frames[(si * 7) % len(frames)]
    for k in (order if si % 2 == 0 else order[::-1]):
        torch.cuda.reset_peak_memory_stats(); _, _, df, db = train_step(f, k == "new", si); pk[k] = max(pk.get(k, 0), torch.cuda.max_memory_allocated() / 1e9)
        if si >= 4: tf[k].append(df); tb[k].append(db)
R["train_speed_ms"] = {k: dict(fwd_loss=1000 * float(np.mean(tf[k])), bwd=1000 * float(np.mean(tb[k])), total=1000 * float(np.mean(tf[k]) + np.mean(tb[k])), peak_mem_GB=pk[k]) for k in tf}
R["train_speed_ms"]["speedup_total"] = R["train_speed_ms"]["old"]["total"] / R["train_speed_ms"]["new"]["total"]
P("TRAIN_SPEED", json.dumps(R["train_speed_ms"]))

# ---------------------------------------------------------------- (4) component profile (old path = what runs today), sync timers via hooks
class Tm:
    def __init__(s): s.d = {}; s.t = {}
    def hook(s, mod, name):
        def pre(m, i, *k): s.t[name] = sync()
        def post(m, i, o, *k): s.d.setdefault(name, []).append(sync() - s.t[name])
        mod.register_forward_pre_hook(pre); mod.register_forward_hook(post)
    def wrap(s, obj, meth, name):
        o = getattr(obj, meth)
        def f(*a_, **k_):
            t0 = sync(); r = o(*a_, **k_); s.d.setdefault(name, []).append(sync() - t0); return r
        setattr(obj, meth, f)
tm = Tm(); front_lib.CROP = False
tm.hook(model.backbone, "backbone(ResNet)"); tm.hook(model.neck, "neck(FPN)"); tm.hook(model.lifter, "lifter"); tm.hook(model.encoder, "encoder total"); tm.hook(model.encoder.anchor_encoder, "  enc: anchor_encoder")
for i, (op, l) in enumerate(zip(model.encoder.operation_order, model.encoder.layers)):
    nm = {"spconv": "  enc: sparse 3D conv", "deformable": "  enc: deformable cross-attn", "refine": "  enc: refine", "norm": "  enc: norm", "ffn": "  enc: ffn"}[op]
    if l is not None: tm.hook(l, nm + "")
tm.hook(model.head, "head total"); tm.wrap(model.head, "prepare_gaussian_args", "  head: gaussian prep (+CPU 3x3 inverse)"); tm.hook(model.head.aggregator, "  head: localagg (splat to voxels)")
tm.hook(loss_func.losses[0], "loss CE"); tm.hook(loss_func.losses[1], "loss Lovasz")
def prof(mode, n):
    tm.d.clear(); wl = 5; extra = {"data": [], "backward": [], "optimizer": [], "argmax+mask+idx": []}
    if mode == "train":
        opt = torch.optim.AdamW(params, lr=0.0, weight_decay=0.0); model.train(); model.backbone.train()
        tl = loader(cfg.train_dataset_config, cfg.train_wrapper_config, True); it = iter(tl)
        for i in range(n + wl):
            t0 = sync(); imgs, metas, label = next(it); t1 = sync(); imgs, label = imgs.cuda(), label.cuda()
            out = model(imgs=imgs, metas=metas, label=label); loss, ld = loss_func(out); t2 = sync()
            opt.zero_grad(set_to_none=True); loss.backward(); t3 = sync(); torch.nn.utils.clip_grad_norm_(params, 35); opt.step(); t4 = sync()
            if i == wl - 1:
                for k_ in tm.d: tm.d[k_] = []
            if i >= wl: extra["data"].append(t1 - t0); extra["backward"].append(t3 - t2); extra["optimizer"].append(t4 - t3)
        tot = np.mean(extra["data"]) + np.mean([sum(v[i] for k_, v in tm.d.items() if k_ in ("backbone(ResNet)", "neck(FPN)", "lifter", "encoder total", "head total", "loss CE", "loss Lovasz")) for i in range(n)]) + np.mean(extra["backward"]) + np.mean(extra["optimizer"])
    else:
        model.eval(); fr = frames
        with torch.no_grad():
            for i in range(n + wl):
                f = fr[i % len(fr)]; imgs, metas, label = f
                out = model(imgs=imgs, metas=metas, label=label, test_mode=True); t0 = sync(); pr = out["ce_input"].argmax(1).long(); lb = out["ce_label"].long(); m = torch.as_tensor(metas[0]["front_mask"]).cuda().flatten(); pr.flatten(1)[:, m]; lb.flatten(1)[:, m]; t1 = sync()
                if i == wl - 1:
                    for k_ in tm.d: tm.d[k_] = []
                if i >= wl: extra["argmax+mask+idx"].append(t1 - t0)
        tot = np.mean([sum(v[i] for k_, v in tm.d.items() if k_ in ("backbone(ResNet)", "neck(FPN)", "lifter", "encoder total", "head total")) for i in range(n)]) + np.mean(extra["argmax+mask+idx"])
    rows = [(k_, 1000 * float(np.sum(v)) / n) for k_, v in tm.d.items()] + [(k_, 1000 * float(np.mean(v))) for k_, v in extra.items() if v]
    return dict(rows=[dict(part=k_, ms=ms, pct=100 * ms / (1000 * tot)) for k_, ms in rows], total_ms=1000 * float(tot))
R["profile_train"] = prof("train", 20); R["profile_eval"] = prof("eval", 20)
for nm in ("profile_train", "profile_eval"):
    P("==", nm, "total %.0f ms" % R[nm]["total_ms"])
    for r in R[nm]["rows"]: P("  %-44s %8.1f ms %6.1f %%" % (r["part"], r["ms"], r["pct"]))
json.dump(R, open(a.out + "/bench.json", "w"), indent=1); P("DONE")
