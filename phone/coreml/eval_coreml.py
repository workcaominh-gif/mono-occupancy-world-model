"""Accuracy of the Core ML parts against the fp32 PyTorch reference, and their op placement / latency on this Mac.

  .venv/bin/python coreml/eval_coreml.py [--models build/models] [--units ALL CPU_AND_NE ...] [--frames 40]

Coordinate maths, sampling, sparse conv and splat run in PyTorch fp32 here, so the numbers isolate the Core ML graphs.
(The Metal side is checked by the Swift runtime, see ios/.)
"per part" = each graph fed the reference inputs; "chain" = graphs fed each other's outputs over the whole model."""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
import coremltools as ct

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "coreml")]
from gwphone import data, model as M, ops                  # noqa: E402
from gwphone.geometry import IMG_H, IMG_W                  # noqa: E402
from PIL import Image                                      # noqa: E402

N = M.NUM_ANCHOR
PARTS = ["backbone"] + [f"step{s}{k}" for k in range(4) for s in "ABC"]


def tok(t):            # (N,C) -> (1,C,1,N) numpy
    return t.T[None, :, None].contiguous().numpy()


def untok(a):          # (1,C,1,N) -> (N,C)
    return torch.from_numpy(np.asarray(a, np.float32))[0, :, 0].T.contiguous()


def err(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return dict(max_abs=float(np.abs(a - b).max()), rel_rms=float(np.sqrt(((a - b) ** 2).mean() / max((b ** 2).mean(), 1e-30))))


class Runner:
    def __init__(self, folder, units):
        unit = getattr(ct.ComputeUnit, units)
        self.m = {n: ct.models.MLModel(str(folder / f"{n}.mlpackage"), compute_units=unit) for n in PARTS}
        self.t = {n: [] for n in PARTS}

    def __call__(self, name, feed):
        t0 = time.perf_counter()
        out = self.m[name].predict(feed)
        self.t[name].append(1000 * (time.perf_counter() - t0))
        return out


def image_input(raw_bgr):
    # ImageType(BGR) takes a PIL RGB image and gives the graph channels in B,G,R order: hand it the BGR array re-ordered.
    return Image.fromarray(raw_bgr[-IMG_H:][:, :, ::-1])


@torch.no_grad()
def run_frame(net, run, d, per_part=None):
    """Full forward with the Core ML graphs; returns argmax over the masked voxels. per_part dict collects teacher-forced errors."""
    img, proj, mask = data.inputs(d)
    cam = proj[:3].reshape(1, 12).numpy()
    wh = proj.new_tensor([float(IMG_W), float(IMG_H)])
    ref_feats = [f[0] for f in net.features(img)]
    out = run("backbone", {"image": image_input(d["raw_bgr"])})
    feats = [torch.from_numpy(np.asarray(out[f"fpn{i}"], np.float32))[0] for i in range(4)]
    if per_part is not None:
        for i in range(4):
            per_part.setdefault(f"backbone.fpn{i}", []).append(err(feats[i], ref_feats[i]))
    anchor = ref_anchor = net.lifter.anchor
    x = ref_x = None
    for k in range(4):
        enc = net.encoder
        deform, ffn, norm, sp, refine = (enc.layers[5 * k + i] for i in range(5))
        # reference
        r_embed = enc.anchor_encoder(ref_anchor)
        r_x = r_embed if k == 0 else ref_x + r_embed
        r_uv, r_w = deform.prepare(r_x, ref_anchor, r_embed, proj, wh)
        r_sampled = ops.deformable_aggregation(ref_feats, r_uv, r_w).sum(1)
        r_b = norm(ffn(deform.finish(ops.deformable_aggregation(ref_feats, r_uv, r_w), r_x)))
        r_sp = sp(r_b, ref_anchor)
        r_delta = refine.output_layers(torch.cat([r_sp, r_embed], -1))

        def feed_a(xp, a):
            f = {"anchor": tok(a), "cam": cam}
            if k:
                f["x_prev"] = tok(xp)
            return f

        # chain
        a = run(f"stepA{k}", feed_a(x, anchor))
        embed = untok(a["embed"])
        cx = untok(a["x"]) if k else embed
        offsets, logits = untok(a["offsets"]), untok(a["logits"])
        # geometry in fp32 from the Core ML network outputs
        kp = deform.kps_generator
        s_off = (ops.safe_sigmoid(offsets.reshape(N, 6, 3)) * 2 - 1) * 5.0
        uv, w = _prepare(kp, anchor, s_off, logits, proj, wh)
        sampled = ops.deformable_aggregation(feats, uv, w).sum(1)
        b = untok(run(f"stepB{k}", {"sampled": tok(sampled), "x": tok(cx)})["y"])
        s = sp(b, anchor)
        delta = untok(run(f"stepC{k}", {"x": tok(s), "embed": tok(embed)})["delta"])
        if per_part is not None:
            ta = run(f"stepA{k}", feed_a(ref_x, ref_anchor))
            checks = [("embed", r_embed), ("offsets", deform.kps_generator.learnable_fc(r_x))] + ([("x", r_x)] if k else [])
            for n_, ref_ in checks:
                per_part.setdefault(f"stepA{k}.{n_}", []).append(err(untok(ta[n_]), ref_))
            ref_logits = deform.weights_fc(r_x + r_embed + deform.camera_encoder(proj[:3].reshape(1, 12)))
            per_part.setdefault(f"stepA{k}.logits", []).append(err(untok(ta["logits"]), ref_logits))
            per_part.setdefault(f"stepB{k}.y", []).append(
                err(untok(run(f"stepB{k}", {"sampled": tok(r_sampled), "x": tok(r_x)})["y"]), r_b))
            per_part.setdefault(f"stepC{k}.delta", []).append(
                err(untok(run(f"stepC{k}", {"x": tok(r_sp), "embed": tok(r_embed)})["delta"]), r_delta))
        anchor = _update(refine, delta, anchor)
        ref_anchor = refine(r_sp, ref_anchor, r_embed)
        x, ref_x = s, r_sp
    logits = net.head(anchor, mask)
    return logits.argmax(1).numpy().astype(np.uint8), anchor, ref_anchor


def _prepare(kp, anchor, offsets, wlogits, proj, wh):
    """KeyPoints + the geometry half of DeformableAttention.prepare, starting from the two network outputs."""
    from gwphone.geometry import PC_MIN, PC_MAX, SCALE_RANGE
    scale = torch.cat([kp.fix_scale[None].expand(N, -1, -1), offsets], 1)
    s = SCALE_RANGE[0] + (SCALE_RANGE[1] - SCALE_RANGE[0]) * ops.safe_sigmoid(anchor[:, None, 3:6])
    R = ops.rotation_matrix(anchor[:, 6:10]).transpose(-1, -2)
    lo, hi = anchor.new_tensor(PC_MIN), anchor.new_tensor(PC_MAX)
    key = torch.matmul(R[:, None], (scale * s)[..., None]).squeeze(-1) + (ops.safe_sigmoid(anchor[:, :3]) * (hi - lo) + lo)[:, None]
    p = key @ proj[:3, :3].T + proj[:3, 3]
    uv = p[..., :2] / torch.clamp(p[..., 2:3], min=1e-5) / wh
    m = ((p[..., 2] > 1e-5) & (uv[..., 0] > 0) & (uv[..., 0] < 1) & (uv[..., 1] > 0) & (uv[..., 1] < 1))[..., None, None]
    w = wlogits.reshape(N, 4, 13, 4).permute(0, 2, 1, 3)
    w = torch.where(m, w, torch.full_like(w, float("-inf")))
    w = torch.where((~m.any(1, keepdim=True)).expand_as(w), torch.zeros_like(w), w)
    return uv, w.flatten(1, 2).softmax(1).unflatten(1, (13, 4))


def _update(refine, delta, anchor):
    """Refine.forward with the MLP output already computed."""
    seq = refine.output_layers
    refine.output_layers = _Const(delta)
    try:
        return refine(delta.new_zeros(N, 128), anchor, delta.new_zeros(N, 128))
    finally:
        refine.output_layers = seq


class _Const(torch.nn.Module):
    def __init__(self, v):
        super().__init__()
        self.v = v

    def forward(self, _):
        return self.v


def placement(folder, units):
    """How many ops (and what share of Core ML's estimated cost) each graph places on each device on this machine."""
    from coremltools.models.compute_plan import MLComputePlan
    out = {}
    for n in PARTS:
        tmp = ct.models.MLModel(str(folder / f"{n}.mlpackage"), compute_units=getattr(ct.ComputeUnit, units))
        path = tmp.get_compiled_model_path()
        plan = MLComputePlan.load_from_path(path=path, compute_units=getattr(ct.ComputeUnit, units))
        ops_ = plan.model_structure.program.functions["main"].block.operations
        count, cost = {}, {}
        for op in ops_:
            u = plan.get_compute_device_usage_for_mlprogram_operation(op)
            if u is None:
                continue
            dev = type(u.preferred_compute_device).__name__.replace("ML", "").replace("ComputeDevice", "")
            count[dev] = count.get(dev, 0) + 1
            c = plan.get_estimated_cost_for_mlprogram_operation(op)
            cost[dev] = cost.get(dev, 0) + (c.weight if c else 0.0)
        out[n] = dict(ops=count, cost={k: round(v, 3) for k, v in cost.items()})
        print("placement", units, n, out[n], flush=True)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", default=str(ROOT / "build/models"))
    p.add_argument("--units", nargs="*", default=["CPU_AND_NE", "CPU_AND_GPU", "CPU_ONLY"])
    p.add_argument("--frames", type=int, default=10)
    p.add_argument("--part-frames", type=int, default=3)
    p.add_argument("--out", default=str(ROOT / "results/coreml_mac_fp16.json"))
    p.add_argument("--no-placement", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(6)
    net = M.load(data.CHECKPOINT)
    folder = Path(a.models)
    result = {}
    for units in a.units:
        run = Runner(folder, units)
        per_part, agree, anchor_err = {}, [], []
        ref_conf, ml_conf = data.Confusion(), data.Confusion()
        for k in range(a.frames):
            d = data.frame(k)
            pred, anchor, ref_anchor = run_frame(net, run, d, per_part if k < a.part_frames else None)
            img, proj, mask = data.inputs(d)
            with torch.no_grad():
                ref = net(img, proj, mask)[0][-1].argmax(1).numpy().astype(np.uint8)
            agree.append(float((pred == ref).mean()))
            anchor_err.append(float((anchor - ref_anchor).abs().max()))
            lab = d["label"][d["mask"]]
            ref_conf.add(ref, lab)
            ml_conf.add(pred, lab)
            print(units, "frame", k, "argmax agree vs fp32 reference", round(agree[-1], 5), flush=True)
        worst = {n: {m: max(e[m] for e in v) for m in ("max_abs", "rel_rms")} for n, v in per_part.items()}
        # the first call of each model includes warm-up: drop it from the latency statistics
        lat = {n: float(np.median(v[1:] if len(v) > 1 else v)) for n, v in run.t.items()}
        result[units] = dict(argmax_agree_mean=float(np.mean(agree)), argmax_agree_min=min(agree), frames=a.frames,
                             reference_metrics=ref_conf.scores(), coreml_metrics=ml_conf.scores(),
                             anchor_max_abs=max(anchor_err), per_part=worst, latency_ms_python_median=lat,
                             latency_ms_sum=float(sum(lat.values())))
        print(units, json.dumps({k_: v for k_, v in result[units].items() if k_ not in ("per_part", "latency_ms_python_median")}))
        for n, v in worst.items():
            print(f"   {n:18s} rel_rms {v['rel_rms']:.2e} max_abs {v['max_abs']:.3e}")
        print("   latency", {n: round(v, 2) for n, v in lat.items()})
        if not a.no_placement:
            result[units]["placement"] = placement(folder, units)
        json.dump(result, open(a.out, "w"), indent=1)
    shutil.rmtree(ROOT / "build/tmp", ignore_errors=True)


if __name__ == "__main__":
    main()
