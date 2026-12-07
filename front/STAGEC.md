# Stage C: action-conditioned forecasting (front camera world model)

Built on the **frozen Stage B** streaming model (`run_stream.py`). Files: `stagec_lib.py` (targets, model, metrics), `run_stagec.py` (trainer),
`eval_stagec.py` (eval with baselines), `demo_stagec.py` (HUD video), `smoke_stagec.py` (CPU synthetic smoke test). Nothing in `run_front.py` / `run_stream.py` / `front_lib.py` was changed.

## Design
State = Stage B's carried Gaussians after frame t: `history_anchor = [anchor (1,1,G,29), instance_feature (1,1,G,128)]`, detached. All of Stage B (backbone, neck, lifter, encoder, head) is frozen; only the Stage C module trains (0.87M params, from scratch).

1. **Forecast head (plan-conditioned roll-forward).** Three 1-s steps, the rolled state is carried to the next step. Each step: (a) ego-warp the Gaussian centres by the *planned* motion (true future pose, `inv(l2g[t+k1]) @ l2g[t+k0]`; Gaussians that leave the 100 m box get opacity logit -9), (b) a **learned per-Gaussian update** (`DynBlock`: input = Gaussian parameters + instance feature + warped position, FiLM-conditioned on the action embedding, one global self-attention layer over all Gaussians, MLP) that moves the centres (max 12 m per step) and adds residuals to scale / rotation / opacity / semantics logits, (c) decode with the existing `FrontHead` against the **future keyframe's label and front mask**. Action embedding = full plan (6 poses at 0.5 s steps) + this step's own motion segment in its own frame + past-only ego state + horizon embedding. The last layer is zero-initialised, so an untrained forecast equals the plain ego-warp. Loss = the config's CE + Lovasz (same as Stage B), mean over the 3 horizons.
2. **Path head.** 8 learned queries (+ past-only ego state) cross-attend over the Gaussians -> MLP -> 6 xy points (0.5 .. 3 s) in the lidar frame at t; L1 loss in metres. No plan input.
3. **Brake head (real pedal).** Same pooling (own queries) -> logit. Label = the REAL brake pedal from the nuScenes CAN bus expansion (not a speed-derived deceleration). Default `--brake-label onset`: **1 if the pedal is up at t (no `vehicle_monitor` sample in [t-0.5 s, t] with `brake_switch != 1` or `brake > 0`) and a sample with `brake >= 5` occurs in (t+0.5 s, t+2.0 s]**; 0 if up and no such sample; **-1 (ignored) if the pedal is already down at t** (an onset is undefined then), if the scene has no CAN data, or if no CAN sample falls in the window. BCE with `pos_weight = (1-r)/r` from the measured train positive rate r (`--brake-pw auto`, clipped to [1, 50]; r = 0.0204 -> 48). Ignored positions contribute no brake loss. No plan input.

**CAN fields.** `vehicle_monitor` (~2 Hz, irregular): `brake` (pressure 0..126), `brake_switch` (data has 1 = up, 2 and 4 = pressed; no 3), `utime` (us, same clock as the sample timestamp in the infos). `zoesensors` (~794 Hz) `brake_sensor` is loaded for the causal pedal state's diagnostic field only and **not used in labels**: it is not clean (of samples with pressure >= 5 only 67 % have sensor > 0.25, and of sensor > 0.25 only 52 % are presses; it also rises with other pedal/regen activity). So timing resolution of the label is the 2 Hz `vehicle_monitor` grid (+-0.5 s). Raw files: Drive `khoang-cach-fcw/nuscenes/raw/can_bus.zip` (extract; box path `/content/work/stagec_brake/can/can_bus`, or set `STAGEC_CAN_DIR` / `--can-dir`).

**Threshold choice (on all 979 scenes with CAN, 38,952 samples).** Pressure when `brake_switch != 1`: 2,918 samples have pressure 0 (switch only), 339 are 1, 357 are 2, 663 are 3-4, then 1,649 in 5-7, 2,262 in 8-11, 716 in 12-15, 2,266 above 16. 81 % of samples with pressure >= 5 are with the car stopped (holding the pedal). Among moving samples with pressure >= 1 the median is 5, p75 8, p90 13. **`ONSET_THR = 5`**: above the 0-4 band of switch-only touches / light dragging / ramp-up, and about the median real press while driving. **`STRONG_THR = 12`**: about the p90 of moving presses (hard press). Both are constants in `stagec_lib.py`.

**Label variants** (`--brake-label`, all computed by `build_targets`): `onset` (above, primary), `any` = `brake >= 5` at any sample in (t+0.5, t+2.0] regardless of the pedal now, `strong` = `brake >= 12` at any sample in the window (same window, no pedal-up condition), `decel` = the old label (decel > 1.5 m/s^2 at any keyframe in t+1..t+2 s, central difference of 2 Hz speed), kept as `brake_decel`.

Positive rates (positions = keyframes t in [3, T-7], what the trainer samples; `stagec_labelstats.py`):

| label | train valid / positives / rate | val valid / positives / rate |
|---|---|---|
| onset (primary) | 14,527 / 297 / 2.04 % | 3,507 / 67 / 1.91 % |
| any | 21,168 / 4,631 / 21.9 % | 4,632 / 771 / 16.7 % |
| strong | 21,168 / 1,971 / 9.3 % | 4,632 / 361 / 7.8 % |
| decel (old, CAN scenes only) | 21,336 / 359 / 1.68 % | 4,669 / 82 / 1.76 % |

**Masking.** Train: 16 of 700 scenes have no CAN data (scene-0161..0168, 0170..0176, 0419), 494 positions masked; 168 more positions have no CAN sample in the window; 6,641 positions have the pedal already down (30 %) and are ignored for `onset` only. Val: 0 of 150 scenes without CAN; 37 positions without a sample in the window; 1,125 pedal-already-down. There is no fallback to decel. Because `onset` positives are rare (~2 %), the eval scores the brake head at every position (not only at the stride) so a full val run has ~67 positives; a stride-3 subsample would have only ~25.

**Causality.** Inputs at t use frames <= t. The only future information fed to a network is the **plan** (future ego poses) into the forecast head, as in OccWorld / Drive-OccWorld. Path and brake never see it.

**Pedal as past-only input.** The ego state fed to all heads is now 7-dim: the 5 earlier values + `pedal pressed now` (pressure >= 5) + `pedal pressure now` (raw), taken from the last `vehicle_monitor` sample with `utime <= t` (older than 1 s -> 0). This uses only samples <= t, so it is causal, and is the pedal analogue of speed / acceleration now. Scenes without CAN data get zeros. Future pedal samples are used only to build labels. Future labels are only targets.

**Speed / acceleration source.** `can_bus` (vel = [13:16] of the BEVFormer-style vector in the infos) if every frame of the scene has a non-zero one, otherwise `ego_pose` finite differences (2 Hz). The trainer, eval and demo print which was used (`speed_src` / `speed_source`). Both are keyframe-rate (2 Hz), so the old `decel` label is coarse (an acceleration over ~1 s).

## Baselines (printed side by side by `eval_stagec.py`)
- Future occupancy +1/+2/+3 s (front wedge of the target keyframe, label 0 ignored; mIoU over classes 1..16 + geometric IoU): `model`, `copy-last` (current prediction reused), `const-vel` (current prediction slid by constant-velocity ego motion from frames <= t), plus two reference rows: `plan-warp` (current prediction slid by the true future pose; what the plan alone gives without learning) and `gauss-warp` (Gaussian state ego-warped, learned update off, decoded by the head); `nowcast` = 0 s ceiling.
- Path: L2 at 1/2/3 s and the ST-P3 average over 0.5..t, `model` vs `const-vel`.
- Brake (chosen `--brake-label`, default onset; valid positions only, label -1 ignored): AUROC and AP, `model` vs `accel-now` (score = -(speed_t - speed_{t-1})/0.5 s), `pedal-now` (score = pressure now) and the base rate (AP of a random scorer). Default `--scenes 150` (all val) so there are enough positives; `--labels-only` is a CPU dry mode (no model/GPU) that prints the label stats and the two heuristic baselines. Note `pedal-now` is a constant (AUROC 0.5) for `onset` by construction, and strong for `any` / `strong` (val AUROC 0.90 / 0.91 at stride 1).

## Run (on the box; cwd = GaussianWorld repo, venv python, same env as Stage B)
```
cd $GW && python $FRONT/run_stagec.py $FRONT/config_front_r50_stream.py --init-from $RUN/stageB/best.pth --cache $CACHE --out $RUN/stagec \
   --drive $DRIVE/stagec --can-dir /content/work/stagec_brake/can/can_bus --steps 6000 --lr 2e-4 --ckpt-every 500
cd $GW && python $FRONT/eval_stagec.py $FRONT/config_front_r50_stream.py --ckpt $RUN/stagec/final.pth --cache $CACHE --can-dir /content/work/stagec_brake/can/can_bus --scenes 150 --stride 3 --out $RUN/stagec/eval.json
cd $GW && python $FRONT/demo_stagec.py --ckpt $RUN/stagec/final.pth --cache $CACHE --tag stagec1 --scenes 3 --can-dir /content/work/stagec_brake/can/can_bus
```
`--steps` counts optimizer steps; each is `--accum 4` keyframe positions (4 positions per 20-frame window by default). One position = 1 frozen Stage B forward per frame of the window + 3 head decodes with gradients. `--max-minutes` stops and saves. `--resume` continues from `latest.pth`.

## Tests done / not done
`python smoke_stagec.py` (CPU, synthetic poses + synthetic Gaussians + toy head): target builder (both speed sources), baselines, AUROC/AP, grid warp, zero-init forecast == ego-warp, gradients reach every Stage C module, loss decreases. `python demo_stagec.py --synthetic DIR` renders the HUD. **Not run locally:** anything with the real Stage B model/head/dataset (no GaussianWorld deps, nuScenes or GPU here); `run_stagec.py`, `eval_stagec.py` and the real branch of `demo_stagec.py` are only compile-checked. Expect to fix small integration issues on the first box run (use `--steps 5 --ckpt-every 0` first).

## Known limitations
No Gaussian re-filling for newly visible area in the future (the forecast has a fixed Gaussian budget, so unseen wedge regions are predicted empty); Gaussian rotations are not rotated by the ego yaw (same as the official warp); 2 Hz keyframes only; `onset` positives are few (~2 %, 297 in train): expect a noisy AUROC / AP, and CAN pressure is only sampled at ~2 Hz.
