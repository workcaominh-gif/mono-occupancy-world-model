"""Can Core ML carry the three irregular ops? Converts one instance of each, checks accuracy, placement and latency
on this Mac. Used to decide between a Core ML graph and a Metal kernel.

  .venv/bin/python coreml/probe_irregular_ops.py"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import coremltools as ct
from coremltools.models.compute_plan import MLComputePlan

ROOT = Path(__file__).resolve().parents[1]
N, P, C = 3800, 13, 128
LEVELS = ((56, 100), (28, 50), (14, 25), (7, 13))
PAIRS = 400_000


class Sampling(nn.Module):
    """Deformable aggregation: 4 grid_samples at 49,400 points, weighted per group, summed over levels and points."""
    def forward(self, f0, f1, f2, f3, grid, weights):
        # grid (1, N, P, 2) in [-1,1]; weights (1, 4*4, N, P): [level*4+group]
        out = 0
        for l, f in enumerate((f0, f1, f2, f3)):
            s = F.grid_sample(f, grid, mode="bilinear", padding_mode="zeros", align_corners=False)    # 1,128,N,P
            w = weights[:, 4 * l:4 * l + 4]                                                            # 1,4,N,P
            w = w.repeat_interleave(32, dim=1)
            out = out + s * w
        return out.sum(dim=3, keepdim=True)                                                            # 1,128,N,1


class GatherConv(nn.Module):
    """One sparse convolution as gather + matmul over a fixed list of the 125 kernel offsets (row N = zero padding)."""
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(125, 128, 128) * 0.01)

    def forward(self, x, nbr):
        # x (N+1,128) with a zero last row; nbr (125,N) int
        g = torch.index_select(x, 0, nbr.reshape(-1).long()).reshape(125, N, 128)
        return torch.bmm(g, self.weight.transpose(1, 2)).sum(0)


class Splat(nn.Module):
    """Scatter-add splat for a CUT-DOWN problem (pairs = PAIRS); the real one has ~7M pairs inside the wedge."""
    def __init__(self, voxels):
        super().__init__()
        self.voxels = voxels

    def forward(self, values, index):
        out = torch.zeros(self.voxels, 18)
        return out.scatter_add(0, index.long().unsqueeze(1).expand(PAIRS, 18), values)


def probe(name, module, example, inputs, check):
    res = dict(name=name)
    try:
        with torch.no_grad():
            traced = torch.jit.trace(module.eval(), example)
        m = ct.convert(traced, inputs=inputs, minimum_deployment_target=ct.target.iOS17,
                       compute_precision=ct.precision.FLOAT16, convert_to="mlprogram")
    except Exception as e:                                          # report, do not hide
        res["converted"] = False
        res["error"] = f"{type(e).__name__}: {str(e)[:300]}"
        return res
    res["converted"] = True
    path = ROOT / f"build/probe/{name}.mlpackage"
    path.parent.mkdir(parents=True, exist_ok=True)
    m.save(str(path))
    with torch.no_grad():
        want = module(*example).numpy()
    feed = {i.name: e.numpy() for i, e in zip(inputs, example)}
    for units in ("CPU_AND_NE", "CPU_AND_GPU", "CPU_ONLY"):
        try:
            mm = ct.models.MLModel(str(path), compute_units=getattr(ct.ComputeUnit, units))
            times = []
            for _ in range(6):
                t0 = time.perf_counter()
                out = mm.predict(feed)
                times.append(1000 * (time.perf_counter() - t0))
            o = np.asarray(list(out.values())[0], np.float64)
            plan = MLComputePlan.load_from_path(mm.get_compiled_model_path(), compute_units=getattr(ct.ComputeUnit, units))
            count = {}
            for op in plan.model_structure.program.functions["main"].block.operations:
                u = plan.get_compute_device_usage_for_mlprogram_operation(op)
                if u:
                    k = type(u.preferred_compute_device).__name__.replace("ML", "").replace("ComputeDevice", "")
                    count[k] = count.get(k, 0) + 1
            res[units] = dict(ms=float(np.median(times[1:])), rel_rms=float(np.sqrt(((o - want) ** 2).mean() / (want ** 2).mean())), ops=count)
        except Exception as e:
            res[units] = dict(error=f"{type(e).__name__}: {str(e)[:200]}")
        print(name, units, res[units], flush=True)
    if check:
        res["note"] = check
    return res


def main():
    torch.manual_seed(0)
    out = []
    feats = [torch.randn(1, C, h, w) for h, w in LEVELS]
    grid = torch.rand(1, N, P, 2) * 2 - 1
    weights = torch.rand(1, 16, N, P) / 52
    inp = [ct.TensorType(name=f"f{i}", shape=f.shape) for i, f in enumerate(feats)]
    inp += [ct.TensorType(name="grid", shape=grid.shape), ct.TensorType(name="weights", shape=weights.shape)]
    out.append(probe("deformable_sampling", Sampling(), (*feats, grid, weights), inp, "one of 4 per frame"))

    x = torch.randn(N + 1, C)
    x[-1] = 0
    nbr = torch.full((125, N), N, dtype=torch.int32)
    nbr[62] = torch.arange(N, dtype=torch.int32)
    for f in np.random.RandomState(0).choice(125, 5, replace=False):
        nbr[f] = torch.randint(0, N, (N,), dtype=torch.int32)
    inp = [ct.TensorType(name="x", shape=x.shape), ct.TensorType(name="nbr", shape=nbr.shape, dtype=np.int32)]
    out.append(probe("sparse_conv_gather", GatherConv(), (x, nbr), inp,
                     "one of 12 per frame; 7.8 GMAC of which ~0.3 GMAC are real neighbour pairs"))

    pairs, voxels = PAIRS, 96_000
    values = torch.rand(pairs, 18)
    index = torch.randint(0, voxels, (pairs,), dtype=torch.int32)
    inp = [ct.TensorType(name="values", shape=values.shape), ct.TensorType(name="index", shape=index.shape, dtype=np.int32)]
    out.append(probe("splat_scatter_add_400k_pairs", Splat(voxels), (values, index), inp,
                     "cut-down size (the real frame has millions of pairs, plus the exp() per pair); duplicate indices must accumulate"))
    (ROOT / "results").mkdir(exist_ok=True)
    json.dump(out, open(ROOT / "results/coreml_probe_irregular.json", "w"), indent=1)
    for r in out:
        if not r["converted"]:
            print(r)


if __name__ == "__main__":
    main()
