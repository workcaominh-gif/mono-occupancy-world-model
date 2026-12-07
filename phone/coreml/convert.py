"""Convert the dense parts to Core ML and export the weights of the Metal kernels.

  .venv/bin/python coreml/convert.py [--out build] [--precision fp16|fp32]

Writes build/models/*.mlpackage (backbone + 4 x stepA/B/C), build/metal/weights.bin + weights.json."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import coremltools as ct

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "coreml")]
from gwphone import data, model as M                      # noqa: E402
from gwphone.geometry import IMG_H, IMG_W                  # noqa: E402
import wrappers as W                                       # noqa: E402

N = M.NUM_ANCHOR
TARGET = ct.target.iOS17


def convert(module, example, inputs, outputs, path, precision):
    module.eval()
    with torch.no_grad():
        traced = torch.jit.trace(module, example, check_trace=False)
    prec = ct.precision.FLOAT16 if precision == "fp16" else ct.precision.FLOAT32
    io = np.float16 if precision == "fp16" else np.float32
    outs = [ct.TensorType(name=n, dtype=io) for n in outputs]
    m = ct.convert(traced, inputs=inputs, outputs=outs, minimum_deployment_target=TARGET,
                   compute_precision=prec, convert_to="mlprogram")
    m.save(str(path))
    print("saved", path.name, flush=True)


def tensor(name, shape, precision):
    return ct.TensorType(name=name, shape=shape, dtype=np.float16 if precision == "fp16" else np.float32)


def export_models(net, out, precision):
    out.mkdir(parents=True, exist_ok=True)
    convert(W.Backbone(net), torch.zeros(1, 3, IMG_H, IMG_W),
            [ct.ImageType(name="image", shape=(1, 3, IMG_H, IMG_W), color_layout=ct.colorlayout.BGR)],
            ["fpn0", "fpn1", "fpn2", "fpn3"], out / "backbone.mlpackage", precision)
    x = torch.zeros(1, 128, 1, N)
    anchor = net.lifter.anchor.detach().T[None, :, None].clone()
    cam = torch.zeros(1, 12)
    for k in range(4):
        first = k == 0
        ex = (anchor, cam) if first else (x, anchor, cam)
        inp = [tensor("anchor", (1, 29, 1, N), precision), tensor("cam", (1, 12), precision)]
        if not first:
            inp = [tensor("x_prev", (1, 128, 1, N), precision)] + inp
        convert(W.StepA(net, k, first), ex, inp, ([] if first else ["x"]) + ["embed", "offsets", "logits"],
                out / f"stepA{k}.mlpackage", precision)
        convert(W.StepB(net, k), (x, x), [tensor("sampled", (1, 128, 1, N), precision), tensor("x", (1, 128, 1, N), precision)],
                ["y"], out / f"stepB{k}.mlpackage", precision)
        convert(W.StepC(net, k), (x, x), [tensor("x", (1, 128, 1, N), precision), tensor("embed", (1, 128, 1, N), precision)],
                ["delta"], out / f"stepC{k}.mlpackage", precision)


def export_metal_weights(net, out):
    """Raw little-endian blobs for the Metal runtime. Sparse-conv weights: fp16 [offset f][in][out], i.e. one
    128x128 matrix per kernel offset, ready to be the right-hand side of rows(pairs, in) @ W_f."""
    out.mkdir(parents=True, exist_ok=True)
    blobs, manifest, pos = [], {}, 0

    def add(name, arr):
        nonlocal pos
        arr = np.ascontiguousarray(arr)
        raw = arr.tobytes()
        manifest[name] = dict(offset=pos, bytes=len(raw), shape=list(arr.shape), dtype=str(arr.dtype))
        pad = (-len(raw)) % 256
        blobs.append(raw + b"\0" * pad)
        pos += len(raw) + pad

    npf = lambda t: t.detach().numpy().astype(np.float32)
    add("anchor", npf(net.lifter.anchor))
    add("empty_scalar", npf(net.head.empty_scalar))
    for b in range(4):
        sp = net.encoder.layers[5 * b + 3]
        for c in range(3):
            conv, ln = sp.layers[3 * c], sp.layers[3 * c + 1]
            w = npf(conv.weight).reshape(128, 125, 128).transpose(1, 2, 0)      # f, in, out
            add(f"sp{b}.{c}.weight", w.astype(np.float16))
            add(f"sp{b}.{c}.bias", npf(conv.bias))
            add(f"sp{b}.{c}.ln_weight", npf(ln.weight))
            add(f"sp{b}.{c}.ln_bias", npf(ln.bias))
        pw = npf(sp.output_proj.weight).reshape(32, 4, 32, 4).transpose(0, 2, 3, 1)   # ob, ib, in(column), out(row)
        add(f"sp{b}.proj_weight", pw)
        add(f"sp{b}.proj_bias", npf(sp.output_proj.bias))
    (out / "weights.bin").write_bytes(b"".join(blobs))
    json.dump(manifest, open(out / "weights.json", "w"), indent=1)
    print("saved weights.bin", pos / 1e6, "MB")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=str(ROOT / "build"))
    p.add_argument("--precision", default="fp16", choices=("fp16", "fp32"))
    p.add_argument("--skip-weights", action="store_true")
    p.add_argument("--skip-models", action="store_true")
    a = p.parse_args()
    net = M.load(data.CHECKPOINT)
    out = Path(a.out)
    if not a.skip_models:
        export_models(net, out / ("models" if a.precision == "fp16" else "models_fp32"), a.precision)
    if not a.skip_weights:
        export_metal_weights(net, out / "metal")


if __name__ == "__main__":
    main()
