"""SOLO component profile for the fast-training flags: 80 warm micro-steps, then ~40 timed micro-steps (accum 8: optimizer step every 8th), with sync timers.
 solo_profile.py CKPT OUT TAG   (flags FRONT_TF32/GPU_INV/FUSED_ADAMW/EMA from env; run once old (all unset) and once new). cwd = GaussianWorld repo."""
import os
if os.environ.get("FRONT_TF32") == "1": os.environ["SPCONV_ALLOW_TF32"] = "1"
import sys, time, json, pickle, numpy as np, torch
sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import front_lib
from mmengine import Config
ck, out, tag = sys.argv[1:4]; os.makedirs(out, exist_ok=True)
torch.backends.cudnn.benchmark = True; torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
if os.environ.get("FRONT_TF32") == "1": torch.set_float32_matmul_precision("high")
cfg = Config.fromfile("/content/wm0/front/config_front_cached.py"); cfg.model.backbone.init_cfg = None
from model import build_model
from dataset import OPENOCC_DATASET, OPENOCC_DATAWRAPPER, custom_collate_fn
from torch.utils.data import DataLoader
from loss import GPD_LOSS
front_lib.install_cache("/content/cache", 0.5)
model = build_model(cfg.model); c = torch.load(ck, map_location="cpu"); model.load_state_dict(c["model"], strict=False); model = model.cuda(); lf = GPD_LOSS.build(cfg.loss).cuda()
params = [q for q in model.parameters() if q.requires_grad]
bb = [q for n, q in model.named_parameters() if q.requires_grad and n.startswith("backbone")]; rest = [q for n, q in model.named_parameters() if q.requires_grad and not n.startswith("backbone")]
fused = os.environ.get("FRONT_FUSED_ADAMW") == "1"
opt = torch.optim.AdamW([dict(params=rest, lr=4e-4), dict(params=bb, lr=4e-5)], weight_decay=0.01, **(dict(fused=True) if fused else {}))
if "opt" in c:
    opt.load_state_dict(c["opt"])
    if fused:
        for q_, st_ in opt.state.items(): st_["step"] = torch.as_tensor(st_["step"], dtype=torch.float32, device=q_.device)
ema_d = float(os.environ.get("FRONT_EMA", "0") or 0); msd = model.state_dict()
fk = [k for k, v in msd.items() if v.is_floating_point()]; ef = [msd[k].detach().clone() for k in fk]; mf = [msd[k] for k in fk]
w = OPENOCC_DATAWRAPPER.build(cfg.train_wrapper_config, default_args={'in_dataset': OPENOCC_DATASET.build(cfg.train_dataset_config)})
dl = DataLoader(w, batch_size=1, shuffle=True, num_workers=6, collate_fn=custom_collate_fn, pin_memory=True, persistent_workers=True, prefetch_factor=4, drop_last=True)
def sync(): torch.cuda.synchronize(); return time.perf_counter()
T = {}
def add(k, v): T.setdefault(k, []).append(v)
class Hk:
    def __init__(s, mod, name):
        def pre(m, i): s.t = sync()
        def post(m, i, o): add(name, sync() - s.t)
        mod.register_forward_pre_hook(pre); mod.register_forward_hook(post)
for mod, nm in ((model.backbone, "backbone"), (model.neck, "neck"), (model.lifter, "lifter"), (model.encoder, "encoder"), (model.head, "head"), (model.head.aggregator, "  localagg")):
    Hk(mod, nm)
for op, l in zip(model.encoder.operation_order, model.encoder.layers):
    if l is not None and op in ("spconv", "deformable"): Hk(l, "  enc:" + op)
o = model.head.prepare_gaussian_args
def pw(*a, **k):
    t = sync(); r = o(*a, **k); add("  gauss_prep(+inverse)", sync() - t); return r
model.head.prepare_gaussian_args = pw
for i, l_ in enumerate(lf.losses): Hk(l_, "loss" + str(i))
model.train(); model.backbone.train(); it = iter(dl); opt.zero_grad(set_to_none=True); WARM, N = 80, 40; ts = []
for i in range(WARM + N):
    if i == WARM: T.clear()
    t0 = sync(); imgs, metas, label = next(it); imgs, label = imgs.cuda(non_blocking=True), label.cuda(non_blocking=True); t1 = sync()
    o_ = model(imgs=imgs, metas=metas, label=label); loss, ld = lf(o_); t2 = sync()
    (loss / 8).backward(); t3 = sync(); t4 = t3
    if (i + 1) % 8 == 0:
        torch.nn.utils.clip_grad_norm_(params, 35); opt.step(); opt.zero_grad(set_to_none=True)
        if ema_d > 0:
            with torch.no_grad(): torch._foreach_mul_(ef, ema_d); torch._foreach_add_(ef, mf, alpha=1 - ema_d)
        t4 = sync()
    if i >= WARM: add("data_wait", t1 - t0); add("fwd+loss", t2 - t1); add("backward", t3 - t2); add("optimizer(+ema)", t4 - t3); ts.append(t4 - t0)
res = {k: 1000 * float(np.sum(v)) / N for k, v in T.items()}; tot = 1000 * float(np.sum(ts)) / N
res["TOTAL_ms_per_micro_step"] = tot; print("SOLO", tag, json.dumps({k: round(v, 1) for k, v in res.items()})); json.dump(res, open(f"{out}/solo_{tag}.json", "w"), indent=1)
