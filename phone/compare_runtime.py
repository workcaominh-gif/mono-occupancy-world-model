"""Score the argmax files written by the Swift runtime (Mac CLI or the iPhone app) against both references.

  .venv/bin/python compare_runtime.py build/dump_ane [--out results/runtime_accuracy_ane.json]

Reports voxel agreement with the fp32 PyTorch replica and the CUDA model, and pooled mIoU / IoU over all frames."""
import argparse
import json
from pathlib import Path

import numpy as np

from gwphone import data


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dump")
    p.add_argument("--assets", default=str(data.ROOT / "build/assets/Frames"))
    p.add_argument("--out", default="")
    a = p.parse_args()
    conf = {n: data.Confusion() for n in ("phone_runtime", "cuda_fp32", "cuda_bf16", "pytorch_replica")}
    agree = {n: [] for n in ("vs_cuda_fp32", "vs_pytorch_replica", "cuda_bf16_vs_cuda_fp32", "vs_cuda_fp32_occupied")}
    for f in sorted(Path(a.dump).glob("frame_*.u8")):
        k = int(f.stem.split("_")[1])
        d = data.frame(k)
        raw = (Path(a.assets) / f"{f.stem}.bin").read_bytes()
        m = int(np.frombuffer(raw, np.uint32, 1, 450 * 800 * 3 + 64 + 128)[0])
        at = 450 * 800 * 3 + 64 + 128 + 4
        ref, cuda, lab = (np.frombuffer(raw, np.uint8, m, at + i * m) for i in range(3))
        pred = np.frombuffer(f.read_bytes(), np.uint8)
        assert len(pred) == m
        for n, v in (("phone_runtime", pred), ("cuda_fp32", cuda), ("cuda_bf16", d["argmax_bf16"]), ("pytorch_replica", ref)):
            conf[n].add(v, lab)
        agree["vs_cuda_fp32"].append(np.mean(pred == cuda))
        agree["vs_pytorch_replica"].append(np.mean(pred == ref))
        agree["cuda_bf16_vs_cuda_fp32"].append(np.mean(d["argmax_bf16"] == cuda))
        occ = (cuda < 17) | (pred < 17)                       # voxels either side calls non-empty
        agree["vs_cuda_fp32_occupied"].append(np.mean(pred[occ] == cuda[occ]))
    out = dict(frames=len(agree["vs_cuda_fp32"]),
               agreement={n: dict(mean=float(np.mean(v)), min=float(np.min(v))) for n, v in agree.items()},
               pooled={n: c.scores() for n, c in conf.items()})
    print(json.dumps(out, indent=1))
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
