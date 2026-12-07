# V0 results (nuScenes val, SurroundOcc labels, official GaussianWorld eval code @ b43629e)

| Stage | Model | Protocol | mIoU (ours) | mIoU (paper) | IoU (ours) | IoU (paper) | Status |
|---|---|---|---|---|---|---|---|
| V0.0 | GaussianFormer-B single frame (released ckpt) | official full val, 6019 frames | **19.85** | 19.85 README / 19.73 Table 1 | **31.19** | 30.68 | PASS (Δ 0.00 vs README) |
| V0.0 | GaussianWorld streaming (released ckpt) | official, num_frames=30 | not run | 22.13 | — | 33.40 | cancelled (owner: no overnight run; ~5 h on A100) |

Per-class values are in `results/base_metrics.json`. The A100 run took 1909 s.

Demo (not a benchmark): 3 val scenes with a 3 s camera blackout, per-frame mIoU (0–1 scale), mean of 3 scenes:
- cameras on: 0.217;
- blackout, all classes: model 0.168, slide-map-only 0.191, frozen 0.098, cameras-on control 0.220;
- blackout, dynamic classes: model 0.083, slide-only 0.147, frozen 0.048.

Files: the demo video is not included in this repository.
