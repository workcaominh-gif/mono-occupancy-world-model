# Stage B-fuse: is the gain over Stage A real? (2026-11-27)

Setup: 20 val scenes, 794 frames, front wedge, whole-scene streaming, pooled confusion. Stage A = 20.38 mIoU / 35.85 IoU / static flicker 0.1664.
Scene-level paired bootstrap, 5000 resamples of the 20 scenes (same scenes and frames for both), fused minus Stage A. Code: `front/eval_fuse_multi.py`; raw numbers (incl. per-scene deltas): `front/results/stageB_fuse_final_bootstrap.json`.
Stage A and all candidates were scored in one pass sharing the same Stage A logits.

| cand | checkpoint | mIoU / IoU / flicker | d mIoU [95% CI] | d IoU [95% CI] | flicker change [95% CI] | wins mIoU / IoU (of 20) |
|---|---|---|---|---|---|---|
| a | fuse1/best.pth (step 38000, C=48) | 20.70 / 35.91 / 0.121 | +0.32 [+0.17, +0.54] | +0.05 [-0.25, +0.34] | -27.5% [-30.9, -24.2] | 15 / 12 |
| b | fuse1/eval_ckpts/step_63344 (C=48) | 20.65 / 35.87 / 0.117 | +0.26 [+0.10, +0.46] | +0.01 [-0.26, +0.28] | -29.6% [-33.3, -25.8] | 15 / 14 |
| c | fuse1/step_76000 final (C=48) | 20.66 / 35.71 / 0.116 | +0.27 [+0.10, +0.50] | -0.15 [-0.46, +0.16] | -30.4% [-34.3, -26.4] | 14 / 11 |
| d | fuse2/eval_ckpts/step_36672 (C=96) | 20.63 / 35.91 / 0.121 | +0.24 [+0.10, +0.41] | +0.05 [-0.16, +0.25] | -27.3% [-30.3, -24.2] | 15 / 13 |

fuse2 final (step_44000) had not been written when scoring finished (training was at step ~41000), so it is not scored.

## Choice
Rule: CI lower bound of d mIoU > 0 and d IoU mean >= 0, then highest d mIoU. All four have a mIoU CI above 0; c fails the IoU condition (-0.15). Among a, b, d the highest d mIoU is **a = fuse1/best.pth (step 38000)**. Copied to `work/runs/front_r50_stageB_fuse/FINAL_stageB.pth` (+ `FINAL_stageB.txt`).
The mIoU differences between candidates (0.24 to 0.32) are far smaller than their CIs, so the pick among a/b/d is not statistically meaningful; b and c have lower flicker if smoother output matters more.

## Verdict, plain words
Yes, memory gives a real but small gain. Fused beats Stage A on mIoU in about 15 of 20 scenes, and the 95% interval stays above zero for every candidate (about +0.1 to +0.5 mIoU). The clear win is stability: static flicker drops by roughly 27 to 30%, with intervals nowhere near zero. Geometric IoU does not change reliably (intervals straddle zero), so memory improves class labels and temporal consistency, not occupancy shape. The scene count is only 20, so the size of the mIoU gain is uncertain (as small as +0.1).
