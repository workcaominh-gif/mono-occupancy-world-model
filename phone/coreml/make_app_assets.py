"""Assets for the Swift runtime: Core ML packages, Metal weights and sample frames with their PyTorch reference.

  .venv/bin/python coreml/make_app_assets.py [--app-frames 0 1 2 3 4]

build/assets/{Models,Metal,Frames}  -> used by the Mac command-line runner (all dumped frames)
ios/Resources/{Models,Metal,Frames} -> bundled into the app (a few frames). Both are generated and git-ignored.
Frame file: raw BGR u8 450x800x3 | proj f32[16] | ida@lidar2img f64[16] | u32 M | reference argmax u8[M] |
CUDA argmax u8[M] | label u8[M]. "reference" = the fp32 PyTorch replica with the deterministic winner rule."""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "coreml")]
from gwphone import data, model as M, ops                  # noqa: E402


def rotation_check():
    """The Swift / Metal code uses the closed-form rotation matrix; it must equal the model's."""
    q = torch.nn.functional.normalize(torch.randn(100, 4, dtype=torch.float64), dim=-1)
    w, x, y, z = q.unbind(-1)
    R = torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                     2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                     2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).reshape(-1, 3, 3)
    assert torch.allclose(R, ops.rotation_matrix(q), atol=1e-12)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--app-frames", type=int, nargs="*", default=[0, 1, 2, 3, 4])
    a = p.parse_args()
    rotation_check()
    torch.set_num_threads(6)
    net = M.load(data.CHECKPOINT)
    models = ROOT / "build/models"
    metal = ROOT / "build/metal"
    assert models.is_dir() and (metal / "weights.bin").exists(), "run coreml/convert.py first"
    out = ROOT / "build/assets"
    app = ROOT / "ios/Resources"
    for base in (out, app):
        shutil.rmtree(base, ignore_errors=True)
        (base / "Frames").mkdir(parents=True)
        shutil.copytree(metal, base / "Metal")
        shutil.copytree(models, base / "Models")
    info = data.info()
    index = []
    for k in range(len(info["ids"])):
        d = data.frame(k)
        img, proj, mask = data.inputs(d)
        with torch.no_grad():
            ref = net(img, proj, mask)[0][-1].argmax(1).numpy().astype(np.uint8)
        ida = np.array(d["img_aug_matrix"], np.float64)
        ida[:2, 2] = ida[:2, 3]
        ida[:2, 3] = 0
        P = ida @ np.array(d["lidar2img"], np.float64)
        m = int(d["mask"].sum())
        blob = b"".join([d["raw_bgr"].tobytes(), proj.numpy().astype(np.float32).tobytes(), P.tobytes(),
                         np.uint32(m).tobytes(), ref.tobytes(), d["argmax_fp32"].tobytes(),
                         d["label"][d["mask"]].astype(np.uint8).tobytes()])
        name = f"frame_{k:03d}"
        (out / "Frames" / f"{name}.bin").write_bytes(blob)
        entry = dict(file=f"{name}.bin", scene=info["frames"][k]["scene"], voxels=m)
        index.append(entry)
        if k in a.app_frames:
            shutil.copy(out / "Frames" / f"{name}.bin", app / "Frames" / f"{name}.bin")
    json.dump(index, open(out / "Frames/frames.json", "w"), indent=1)
    json.dump([e for k, e in enumerate(index) if k in a.app_frames], open(app / "Frames/frames.json", "w"), indent=1)
    print("frames", len(index), "in app", len(a.app_frames))


if __name__ == "__main__":
    main()
