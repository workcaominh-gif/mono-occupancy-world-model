"""Whole-scene streaming eval of Stage B-fuse vs Stage A (single) vs the zero-parameter ego-warped EMA (T4), stageB_eval T1/T2/T4/T5 conventions
(every frame scored once, front-wedge mask, classes 1..16, pooled confusion, per-frame-index bins, static flicker, scene-level paired bootstrap).
  python eval_fuse.py STREAM_CONFIG STAGEA_CKPT --fuse FUSE_CKPT|init --scenes 20 --out out.json [--alphas 0.5,0.75] [--gpu-frac 0.15]
--fuse init = the zero-initialised net (must reproduce Stage A: the json carries fuse_vs_single = number of differing predicted voxels and max |logit diff|)."""
import os, sys, json, argparse, torch
sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mmengine import Config
import front_lib, fuse_lib as FL
p = argparse.ArgumentParser(); p.add_argument("config"); p.add_argument("stagea_ckpt"); p.add_argument("--fuse", default="init"); p.add_argument("--scenes", type=int, default=20); p.add_argument("--out", required=True)
p.add_argument("--stagea-config", default="/content/wm0/front/config_front_cached.py"); p.add_argument("--alphas", default="0.75"); p.add_argument("--boot", type=int, default=2000); p.add_argument("--C", type=int, default=48)
p.add_argument("--cache", default="/content/cache"); p.add_argument("--scale", type=float, default=0.5); p.add_argument("--work", default="/dev/shm/fuse/eval"); p.add_argument("--workers", type=int, default=3); p.add_argument("--gpu-frac", type=float, default=0.15)
a = p.parse_args()
if a.gpu_frac: torch.cuda.set_per_process_memory_fraction(a.gpu_frac)
torch.backends.cudnn.benchmark = False; dev = torch.device("cuda")
front_lib.install_cache(a.cache, a.scale); cfg_s = Config.fromfile(a.config); _, stageA, info = FL.load_frozen_stageA(a.stagea_config, a.stagea_ckpt); print("stage A", info, flush=True)
net = FL.FuseNet(C=a.C).to(dev).eval(); step = 0
if a.fuse != "init": c = torch.load(a.fuse, map_location="cpu"); net.load_state_dict(c["net"]); step = c.get("step", 0)
print("fuse", a.fuse, "step", step, f"{FL.nparams(net) / 1e6:.3f}M params", flush=True)
vl = FL.make_stream_loader(cfg_s, a.scenes, a.work, a.workers); box = FL.get_box()
R = FL.stream_eval(stageA, net, vl, dev, box, alphas=tuple(float(x) for x in a.alphas.split(",")), boot=a.boot, check_equal=(a.fuse == "init"), log=lambda *s: print(*s, flush=True))
R["fuse_ckpt"] = a.fuse; R["fuse_step"] = step; json.dump(dict(config=a.config, stagea_ckpt=a.stagea_ckpt, result=R), open(a.out, "w"), indent=1, default=float)
print("HEADLINE", json.dumps(FL.headline(R)), flush=True)
if "fuse_vs_single" in R: print("INIT CHECK", R["fuse_vs_single"], flush=True)
