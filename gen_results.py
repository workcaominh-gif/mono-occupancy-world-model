#!/usr/bin/env python3
"""Build RESULTS.md from metrics JSONs. usage: gen_results.py OUT.md COMMIT base.json [stream.json]"""
import json, sys
out, commit, *js = sys.argv[1:]
L = ["# V0.0 results: GaussianWorld reproduction on nuScenes val (eval only)", "",
     f"Pipeline commit: `{commit}`; GaussianWorld `b43629ea` (cloned at runtime); A100-40GB Colab, torch 2.0.0+cu118, py3.8 uv venv.",
     "Protocol: official `eval.py` (`scripts/eval_base.sh` / `eval_stream.sh --stream-test`), 6019 val keyframes (150 scenes), SurroundOcc labels (unofficial HF mirror `sangramrout/surroundOCC`), keyframe JPEGs only, fp32, 16 classes, mIoU over classes 1..16, label 0 ignored. Streaming: num_frames=30 sliding windows. Pass = |mIoU - README number| <= 0.15.", ""]
for j in js:
    d = json.load(open(j)); o, p = d["ours"], d["paper_table1"]
    L += [f"## {d['mode']} (ckpt {d['extra'].get('ckpt')}, {d['extra'].get('seconds')} s)", "",
          f"| metric | ours | paper Table 1 | README target | delta vs README |", "|---|---|---|---|---|",
          f"| mIoU | {o['mIoU']} | {p['mIoU']} | {d['readme_ckpt_mIoU']} | {d['delta_mIoU_vs_readme']} |",
          f"| IoU | {o['IoU']} | {p['IoU']} | | |", "",
          "| class | ours | paper | delta |", "|---|---|---|---|"]
    L += [f"| {c} | {v} | {p['per_class'][c]} | {v - p['per_class'][c]:+.2f} |" for c, v in o["per_class"].items()]
    L += ["", f"**PASS: {d['pass']}**", ""]
open(out, "w").write("\n".join(L) + "\n")
