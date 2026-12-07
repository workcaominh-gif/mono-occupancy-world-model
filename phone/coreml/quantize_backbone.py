"""Int8-weight probe for the backbone + FPN graph. Writes a complete asset folder for the Mac runner with only the
backbone swapped (build/assets_w8). Activation quantisation is not included: coremltools 9.0
linear_quantize_activations stopped with KeyError 'rmin' during calibration of this graph (26/11/2026).

  .venv/bin/python coreml/quantize_backbone.py
  build/occbench-cli build/assets_w8 ios/OccRuntime/Shaders.metal --dump build/dump_w8"""
import shutil
from pathlib import Path

import coremltools as ct
import coremltools.optimize.coreml as cto

ROOT = Path(__file__).resolve().parents[1]


def assets(name, backbone):
    base = ROOT / "build" / name
    shutil.rmtree(base, ignore_errors=True)
    shutil.copytree(ROOT / "build/assets", base, ignore=shutil.ignore_patterns("compiled"))
    shutil.rmtree(base / "Models/backbone.mlpackage")
    backbone.save(str(base / "Models/backbone.mlpackage"))
    print("wrote", base)


def main():
    weights = cto.OptimizationConfig(global_config=cto.OpLinearQuantizerConfig(mode="linear_symmetric", dtype="int8"))
    m = ct.models.MLModel(str(ROOT / "build/assets/Models/backbone.mlpackage"), compute_units=ct.ComputeUnit.CPU_ONLY)
    assets("assets_w8", cto.linear_quantize_weights(m, weights))


if __name__ == "__main__":
    main()
