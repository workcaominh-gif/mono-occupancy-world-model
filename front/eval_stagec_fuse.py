"""Stage C-fuse evaluation. cwd = GaussianWorld repo. One run prints every number next to its baseline:
  python eval_stagec_fuse.py STREAM_CONFIG --ckpt SC.pth [--fuse-ckpt F.pth --stagea-ckpt A.pth] --scenes 150 --stride 2 --out res.json   (--ckpt init = untrained StageCFuse)
 * future occupancy +1/+2/+3 s on the front wedge of the target keyframe: model vs copy-last, const-vel (causal), plan-warp (TRUE future pose, = untrained model). mIoU (classes 1-16) AND geometric IoU.
 * path L2 at 1/2/3 s vs const-vel. * brake (pedal onset, CAN) AUROC/AP vs accel-now, pedal-now, base rate (scored at EVERY position)."""
import os, sys, json, argparse, torch
sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
p = argparse.ArgumentParser(); p.add_argument("config"); p.add_argument("--ckpt", required=True); p.add_argument("--fuse-ckpt", default=None); p.add_argument("--stagea-ckpt", default="work/runs/front_r50_stageA/stageA/best.pth")
p.add_argument("--stagea-config", default="/content/wm0/front/config_front_cached.py"); p.add_argument("--cache", default="/content/cache"); p.add_argument("--scale", type=float, default=0.5)
p.add_argument("--scenes", type=int, default=150); p.add_argument("--stride", type=int, default=2); p.add_argument("--out", default=None); p.add_argument("--workers", type=int, default=3)
p.add_argument("--brake-label", default="onset"); p.add_argument("--can-dir", default=None); p.add_argument("--brake-thr", type=float, default=1.5); p.add_argument("--C", type=int, default=32)
p.add_argument("--gate", action="store_true"); p.add_argument("--work", default="/dev/shm/c2/eval"); p.add_argument("--gpu-frac", type=float, default=0.0)
a = p.parse_args()
if a.gpu_frac: torch.cuda.set_per_process_memory_fraction(a.gpu_frac)
if a.can_dir: os.environ["STAGEC_CAN_DIR"] = a.can_dir
import front_lib, fuse_lib as FL, stagec_fuse_lib as CF
from mmengine import Config
dev = torch.device("cuda"); torch.backends.cudnn.benchmark = False; front_lib.install_cache(a.cache, a.scale); cfg = Config.fromfile(a.config)
step = 0; C = a.C; gate = a.gate; fuse_ck = a.fuse_ckpt
if a.ckpt != "init":
    c = torch.load(a.ckpt, map_location="cpu"); C = c["C"]; gate = c.get("gate", gate); step = c["step"]; fuse_ck = fuse_ck or c["fuse_ckpt"]
assert fuse_ck, "need --fuse-ckpt with --ckpt init"
stageA, fuse, info = CF.load_stack(cfg, a.stagea_ckpt, a.stagea_config, fuse_ck, dev); print("STATE", info, flush=True)
sc = CF.StageCFuse(C=C, gate=gate).to(dev).eval()
if a.ckpt != "init": sc.load_state_dict(c["net"])
print("StageC-fuse", a.ckpt, "step", step, "%.3fM" % (CF.nparams(sc) / 1e6), flush=True)
os.makedirs(a.work, exist_ok=True); sub = CF.sub_imageset(cfg, a.scenes, a.work + "/val_sub.pkl"); loader = CF.make_loader(cfg, False, workers=a.workers, imageset=sub); box = FL.get_box()
res = CF.evaluate(stageA, fuse, sc, loader, dev, box, a.brake_label, a.stride, can_dir=a.can_dir, brake_thr=a.brake_thr, log=lambda *s: print(*s, flush=True))
res.update(ckpt=a.ckpt, step=step, fuse_ckpt=fuse_ck, state=info)
if a.out: json.dump(res, open(a.out, "w"), indent=1, default=float); print("saved", a.out)
