# mono-occupancy-world-model

A 3D semantic-occupancy world model for nuScenes that sees the road through **one front camera** and can also forecast the occupancy grid up to 3 seconds ahead. The perception model follows the GaussianFormer / GaussianWorld design (the scene is a set of 3,800 3D Gaussians, ResNet-50 image backbone, SurroundOcc labels on a 200 x 200 x 16 grid at 0.5 m). It was built in three stages in late November 2026: Stage A (single-frame occupancy), Stage B (temporal memory) and Stage C (an occupancy VAE plus a latent forecaster). The repo also contains the reproduction of the GaussianFormer-B evaluation, a failed experiment that fed the 3D features to a collision classifier, and a pure-PyTorch port of Stage A with an iPhone runtime benchmark app. This is research code from a few days of work, not a product.

## Demo

<!-- inline-videos -->
These play right here on GitHub (smaller copies; the full-quality files are in `media/`).

**Stage B-fuse (temporal memory), checkpoint at step 40,000** ([full-quality file](media/stageB_fuse1_step40000_demo.mp4))

https://github.com/user-attachments/assets/51c2f986-ecd5-4cfe-86ab-18829fbd298c

**Stage A, one camera, 12 Hz, checkpoint at step 78,000 (the reported best is step 77,000)** ([full-quality file](media/stageA_step78000_demo.mp4))

https://github.com/user-attachments/assets/2a737237-2150-484d-8751-77894dad6e43

**VAE + latent forecaster, final model, input = true past maps (upper bound), +0.5 to +3 s** ([full-quality file](media/forecast_gt_input_final.mp4))

https://github.com/user-attachments/assets/30db34ef-8f70-4d26-844c-698094fde899

**same forecaster fed with our camera-based maps (the weak case, see Results)** ([full-quality file](media/forecast_camera_input_final.mp4))

https://github.com/user-attachments/assets/e8368b3d-8444-4f3e-8145-11ea11821559

**the V0.0 reproduction demo: 3 val scenes, 3 s camera blackout, per-frame mIoU (the blackout test the model did not pass)** ([full-quality file](media/v00_camera_blackout.mp4))

https://github.com/user-attachments/assets/fe723b27-c07d-4b45-90b0-9588b7609b0d

**first Stage C: forecast, path and brake head from the fused map** ([full-quality file](media/stageC_forecast_from_fused.mp4))

https://github.com/user-attachments/assets/89b57d20-e173-4cd1-a9df-191b28ec0b1e

**VAE + forecaster, input is our camera-based maps** ([full-quality file](media/forecast_camera_input.mp4))

https://github.com/user-attachments/assets/724cf5a1-38bc-43a4-b809-4c3717738c4c

**Stage A, one camera, 3 val scenes, truth vs prediction** ([full-quality file](media/stageA_nuscenes_val.mp4))

https://github.com/user-attachments/assets/1def1f71-2aaf-4519-bc2e-12b286a5097f

**Stage A vs Stage A + learned memory, flicker chart** ([full-quality file](media/stageB_fuse_memory.mp4))

https://github.com/user-attachments/assets/539e1d3a-fec6-48ac-b6cb-2971a815b1f6

**same forecaster, input is the true past maps (upper bound)** ([full-quality file](media/forecast_gt_input.mp4))

https://github.com/user-attachments/assets/75b055ed-515e-40a8-8f1a-b6efd6d53693

**Stage A on a Ho Chi Minh City phone drive (the author's own recording, no ground truth)** ([full-quality file](media/vn_q1_occupancy.mp4))

https://github.com/user-attachments/assets/43d7ea3c-f018-4866-858e-c6b5bada2065

**Stage A on a highway near Vung Tau (the author's own recording, no ground truth)** ([full-quality file](media/vn_vungtau_highway_occupancy.mp4))

https://github.com/user-attachments/assets/f52defdb-6108-4c07-a42b-809d98953e45


Hero video: [media/stageB_fuse1_step40000_demo.mp4](media/stageB_fuse1_step40000_demo.mp4). Stage B-fuse (frozen Stage A plus the learned fusion layer) from one front camera on nuScenes val scenes, shown at the full 12 Hz camera rate (the extra frames come from the nuScenes-mini sweeps of scenes that are in our val split). The checkpoint is the fuse1 run at training step 40,000, the closest rendered step to the reported best (step 38,000, 20.70 mIoU, see Results). Footage: nuScenes (CC BY-NC-SA 4.0, credit nuScenes).

### More demos

| Video | What it shows | Footage |
|---|---|---|
| [stageA_step78000_demo.mp4](media/stageA_step78000_demo.mp4) | Stage A, one camera, 12 Hz, checkpoint at step 78,000 (the reported best is step 77,000) | nuScenes val scenes |
| [forecast_gt_input_final.mp4](media/forecast_gt_input_final.mp4) | VAE + latent forecaster, final model, input = true past maps (upper bound), +0.5 to +3 s | nuScenes val scenes |
| [forecast_camera_input_final.mp4](media/forecast_camera_input_final.mp4) | same forecaster fed with our camera-based maps (the weak case, see Results) | nuScenes val scenes |
| [v00_camera_blackout.mp4](media/v00_camera_blackout.mp4) | the V0.0 reproduction demo: 3 val scenes, 3 s camera blackout, per-frame mIoU (the blackout test the model did not pass) | nuScenes val scenes |

These four files are on the owner's cloud drive and are copied into `media/` by the release script (`media/DRIVE_MEDIA_WANTED.txt`). Captions are taken from the cloud index and file names; the step numbers follow the run folders (unverified for the 12 Hz series).

Also in `media/` (earlier, 2 Hz renders):


The GIF is a preview of `media/stageC_forecast_from_fused.mp4` (first Stage C design, see "How it works"). Top row: fused map now and the forecast at +1, +2, +3 s. Bottom row: the lidar-based truth.


Preview of `media/forecast_camera_input.mp4` (VAE + latent forecaster reading the camera-based maps).

| Video | What it shows |
|---|---|
| [stageA_nuscenes_val.mp4](media/stageA_nuscenes_val.mp4) | Stage A, one camera, 3 val scenes, truth vs prediction |
| [stageB_fuse_memory.mp4](media/stageB_fuse_memory.mp4) | Stage A vs Stage A + learned memory, flicker chart |
| [stageC_forecast_from_fused.mp4](media/stageC_forecast_from_fused.mp4) | first Stage C: forecast, path and brake head from the fused map |
| [forecast_camera_input.mp4](media/forecast_camera_input.mp4) | VAE + forecaster, input is our camera-based maps |
| [forecast_gt_input.mp4](media/forecast_gt_input.mp4) | same forecaster, input is the true past maps (upper bound) |
| [vn_q1_occupancy.mp4](media/vn_q1_occupancy.mp4) | Stage A on a Ho Chi Minh City phone drive (the author's own recording, no ground truth) |
| [vn_vungtau_highway_occupancy.mp4](media/vn_vungtau_highway_occupancy.mp4) | Stage A on a highway near Vung Tau (the author's own recording, no ground truth) |

The first Vietnam clip has a caption burned into the video that names a training run directory; it is the Stage A checkpoint at step 77,000.
A browsable version of the videos with the captions is in `docs/index.html` (it loads `../media/`, so serve the repository root, for example `python -m http.server` and open `/docs/`).

## Results

nuScenes val, SurroundOcc labels, mIoU over the 16 classes (label 0 ignored), IoU = occupied vs empty. "Wedge" = only the voxels the front camera can see (about 15% of the map), 20 val scenes (794 frames) unless noted. Wedge and full-val numbers are not comparable with each other.

### Perception

| Model | Setup | mIoU | IoU | Source |
|---|---|---|---|---|
| GaussianFormer-B, released weights (reproduction) | 6 cameras, full val (6019 frames) | 19.85 | 31.19 | [1] |
| GaussianFormer-B, published | 6 cameras, full val | 19.85 (README) / 19.73 (paper Table 1) | 30.68 | [1] |
| GaussianWorld streaming, published | 6 cameras, full val | 22.13 | 33.40 | [1] (not re-run by us) |
| GaussianWorld single-frame weights | 6 cameras, scored on the front wedge | 20.98 | 38.45 | [2] |
| **Stage A** (ours) | 1 front camera, wedge | **20.38** | **35.85** | [3] |
| **Stage B-fuse** (ours) | Stage A + learned memory, wedge | **20.70** | **35.91** | [3] |
| Stage B, GaussianWorld-style streaming (ours, failed) | 1 front camera, ~2 epochs | 17.53 vs about 18.6 single-frame on the same frames | not measured | [4] |

Stage A is about 97% of the GaussianWorld single-frame mIoU on the same wedge (20.38 / 20.98), with a smaller backbone and fewer pixels, while its IoU is 2.6 points lower (35.85 vs 38.45). Stage B-fuse paired bootstrap over the 20 scenes (5000 resamples), fused minus Stage A:

| | Delta | 95% interval |
|---|---|---|
| mIoU | +0.32 | +0.17 to +0.54 (better in 15 of 20 scenes) |
| IoU | +0.05 | -0.25 to +0.34 (not reliable) |
| static flicker (0.1664 to 0.121) | -27.5% | -30.9% to -24.2% |

Memory gives a small, real gain in class labels and a clear gain in temporal stability. It does not change the shape of the map. [3]

### Forecast (Stage C, VAE + latent forecaster), +3 s

| Input | Metric | Model | Copy-last | Source |
|---|---|---|---|---|
| true past maps, full grid | mIoU / IoU | **36.1 / 51.6** | 11.5 / 24.4 (from a mid-training evaluation, see note) | [5], [6] |
| our camera-based maps, wedge | mIoU / IoU | **9.6 / 24.1** | not recorded in the same file | [5] |

Object classes only (moving-class mIoU, 3 val scenes, +3 s, `results/obj_measure_report.txt`):

| Input / area | Model | Copy-last | Plan-warp (slide old map by the true future ego motion) |
|---|---|---|---|
| true past maps, full grid | 29.2 | 7.5 | **32.0** |
| true past maps, wedge | 22.2 | 6.9 | **23.7** |
| camera maps, full grid | 4.1 | 1.3 | 4.2 |
| camera maps, wedge | 6.2 | 3.0 | 6.5 |

[7] **The learned forecaster does not beat plain plan-warp.** Plan-warp is a no-learning baseline that only needs the future ego pose. The same ordering shows in the demo videos (3 scenes, whole map, +3 s, from true maps: model 28.0 / 46.2, plan-warp 35.9 / 53.1, copy-last 5.0 / 18.4; from camera maps on the wedge: model 8.2 / 23.7, copy-last 4.7 / 21.2, plan-warp 6.4 / 15.9) [8]. With camera input, perception is the bottleneck: pedestrians and bicycles are found only about 20% of the time [9].

### Other experiments

| Experiment | Result | Source |
|---|---|---|
| joint3d: 3D map features + ViT-S collision student, fine-tuned together, Nexar official test public / private mAP | 0.892 / 0.888 vs 0.9069 / 0.8997 for the student alone: no gain | [10] |
| same with frozen features | private 0.899 vs 0.900 (a wash); the world-model corridor alone reaches 0.69 AP | [8] |
| iPhone 15 Pro runtime of Stage A (Core ML + Metal), 448 x 800 frame | 6.7 fps all units (149 ms median), 9.1 fps CPU only (110 ms), 8.7 fps ANE "fast" variant | [11] |
| phone-runtime pipeline (run on a Mac, all compute units) vs CUDA fp32, 40 val frames, step-56,000 weights | argmax agreement 99.9%; pooled mIoU 18.37 vs 18.37 | [12] |

Notes on the numbers:
- Copy-last 11.5 / 24.4 was printed by an evaluation at about 17% of forecaster training, next to a model score of 31.2 / 46.4 at that point. The model score in the table (36.1 / 51.6) comes from the later summary. The raw evaluation file for the final model is not in this repository, so the pairing of 36.1 / 51.6 with 11.5 / 24.4 is (unverified). The same mid-training note recorded plan-warp at 41.5 / 56.7 (unverified), above the model.
- The 17.53 comparison in the Stage B row used a different set of frames from the 20.38 of Stage A (the same document quotes about 18.6 for single-frame on its own frames), so the two should not be subtracted. A second GaussianWorld-style run at 10,000 steps scored 17.03 and a third (higher learning rate) was unstable; those two come from run notes without a file in this repository (unverified).
- The demo-video scores use only 3 scenes and a different protocol from the main table.

## What worked, what failed

Worked:
- Reproducing the published GaussianFormer-B evaluation through our own pipeline (19.85 mIoU, matches the README number exactly; IoU is 31.19 against 30.68 published).
- A single front camera with a ResNet-50 reaches 20.38 mIoU on the front wedge, close to the 6-camera GaussianWorld single-frame weights on the same view.
- A small zero-initialised learned fusion layer over the previous (ego-warped) fused logits improves mIoU slightly and cuts static flicker by 27.5%.
- The camera-to-forecast chain runs end to end, and Stage A runs on an iPhone at 7 to 9 frames per second with the same output as CUDA.

Failed or weak:
- Naive GaussianWorld-style streaming memory never beat Stage A under our compute budget (per our run notes, memory stayed stable for only about 4 frames, because of additive state drift and Gaussians leaking out of the front wedge; unverified). We replaced it by the learned fusion layer.
- A camera-blackout test (the model has to carry the scene for 3 s with no images) did not beat sliding the previous map by the ego motion: dynamic classes 0.083 mIoU (model) vs 0.147 (slide only) over 3 scenes, `docs/RESULTS_V0.md`. That model was not trained for blackout.
- The learned forecaster is below plan-warp, and from camera maps its +3 s score is 9.6 mIoU.
- joint3d did not help collision warning (above). Reasons we found: a single camera gives weak 3D for small objects, Nexar has no camera calibration or ego poses, and the extra branch is heavy for a phone.
- The Stage C brake head (real CAN-bus pedal, onset label, about 2% positives) is noisy; no score is claimed here.
- The official streaming GaussianWorld number (22.13 / 33.40) was not re-run (about 5 hours on an A100).

## How it works

```mermaid
flowchart LR
    CAM[CAM_FRONT 448x800] --> BB[ResNet-50 + FPN]
    BB --> ENC[3,800 Gaussians x 4 refine blocks<br/>deformable image sampling, sparse 3D conv]
    ENC --> HEAD[splat to 200x200x16 voxels<br/>front wedge only]
    HEAD -->|Stage A| OCC[occupancy t]
    OCC --> FUSE[ego-warp previous fused logits<br/>+ learned 3D fusion, Stage B-fuse]
    FUSE --> MAP[fused map t]
    MAP --> VAE[occupancy VAE 9.4M, latent 64x50x50]
    VAE --> FC[latent space-time forecaster 37.5M<br/>4 past frames + future ego poses]
    FC --> OUT[6 future maps, +0.5 to +3 s]
```

- **Stage A** (`front/`). Our own front-camera variants of GaussianWorld pieces (`front/front_lib.py`: dataset wrapper with a frustum mask, lifter that places anchors only in the camera frustum, head that queries only wedge voxels). Loss: 10 x class-balanced cross-entropy + Lovasz. The released GaussianWorld code is imported unmodified from a clone (see Data and licences). The ResNet-50 is initialised from FlashOcc R50 weights (`front/convert_flashocc_r50.py`); the training scripts are `front/run_front.py` and `front/run_front_dyn.py`.
- **Stage B-fuse** (`front/fuse_lib.py`, `front/run_fuse.py`, `front/eval_fuse_multi.py`). Frozen Stage A plus a small learned module (about 0.5 M parameters per run notes, unverified) that fuse the ego-warped previous fused logits with the current ones; zero-initialised, so it starts exactly at Stage A.
- **Stage C, first design** (`front/stagec_lib.py`, `front/STAGEC.md`). A 0.87 M module on the frozen Stage B Gaussians: plan-conditioned roll-forward (+1, +2, +3 s), a path head and a brake head.
- **Stage C, second design** (`wm_occ/`). An occupancy VAE (`wm_vae.py`, 9.4 M parameters; reconstruction 86.3 mIoU / 88.3 IoU on the full grid per run notes, (unverified)) and a 37.5 M latent space-time transformer forecaster (`forecast_model.py`) in the style of OccWorld / DOME: 4 past frames (2 s) plus future ego poses in, 6 future maps out (+0.5 to +3 s). Input is either true past maps (paper protocol) or our camera maps (`cam_cache.py`, `forecast_cam.py`).
- **Reproduction and demo** (repo root). `colab_setup.sh`, `prep_data.py`, `eval_v00.sh`, `demo_v00.py`; details in `docs/V00_REPRODUCTION.md`.
- **Phone** (`phone/`). `gwphone/` is a self-contained pure-PyTorch Stage A (no CUDA ops: grid_sample deformable aggregation, a sparse conv that reproduces spconv's behaviour, a splatting renderer), checked against CUDA dumps (`check_equivalence.py`, 4 unit tests in `tests/`). `coreml/` converts the dense parts to Core ML; `ios/` is the OccBench app (Swift + Metal kernels) that benchmarks the pipeline on the device.

## How to run

Everything that trains or evaluates needs a CUDA GPU, the nuScenes data and the GaussianWorld clone. The workspace is assumed to be `/content` with data and runs under `work/` (Colab-style); change the defaults in the scripts if you use a different layout.

```bash
# 1. environment + GaussianWorld clone at the pinned commit + two CUDA ops (Python 3.8, CUDA 11.8)
bash colab_setup.sh download      # checkpoints, info pkl, SurroundOcc label shards (about 4 GB)
bash colab_setup.sh all           # env, clone, ops, extract val data

# 2. V0.0 reproduction of GaussianFormer-B on full val (19.85 / 31.19, about 32 min on an A100)
bash eval_v00.sh base

# 3. Stage A (front camera only), cwd = the GaussianWorld clone, venv python (see docs/FRONT_SETUP_NOTES.md for the data steps)
python front/prep_front.py extract_front ...      # CAM_FRONT images; also `labels` and `fixpkl` sub-commands
python front/make_mask.py                         # front-wedge mask (3,800 anchors)
python front/run_front.py train front/config_front_r50.py WORK --max-steps N

# 4. Stage B-fuse (frozen Stage A + learned fusion) and the paired bootstrap
python front/run_fuse.py STREAM_CONFIG STAGEA_CKPT WORK --frames 60000 --T 8
python front/eval_fuse_multi.py STREAM_CONFIG STAGEA_CKPT --ckpts FUSE_CKPT[,..] --out OUT.json --scenes 20 --boot 5000

# 5. Stage C (VAE, latent cache, forecaster, evaluation)
python wm_occ/train_vae.py --iters N --bs B
python wm_occ/forecast_cache.py --vae work/runs/wm_occ/vae/best.pt --out /dev/shm/wm_latents
python wm_occ/forecast_train.py --vae work/runs/wm_occ/forecast/vae_used.pt --hours 4
python wm_occ/forecast_eval.py work/runs/wm_occ/forecast/best.pt --vae work/runs/wm_occ/forecast/vae_used.pt
```

The scripts take their arguments from `--help`; capitalised names are your own paths (see `release/CHECKPOINTS.md` for the checkpoint names). The commands in steps 3 to 5 were run on rented GPU machines with wrapper shell scripts that are not included; they have not been re-run from this repository layout (unverified).

Runs on a laptop without data (self-contained Stage A model). Checked on 7 December 2026 on a Mac (Python 3.11, torch 2.15.0, CPU) in a clean shell:

```bash
pip install -r requirements-phone.txt
python scripts/smoke_stageA.py                                                    # random weights, synthetic input
python scripts/smoke_stageA.py --weights release/stageA_front_r50_ema_step56000_fp32.safetensors
cd phone && python -m pytest tests -q                                             # 4 tests of the CUDA-op replacements
```

Expected output of the first command: `parameters (M): 50.97` and `logits (64000, 18) occupied voxels (class 1..16): 1331` (the voxel count depends on the random initial weights). With the release weights (download `stageA_front_r50_ema_step56000_fp32.safetensors` from the GitHub Release, see Checkpoints, and put it in `release/`): `<All keys matched successfully>`, then `parameters (M): 50.97` and a different occupied-voxel count (529 for the synthetic input). The tests print `4 passed`.

## Checkpoints

Weights are not in git. They are assets of the GitHub Release [v1.0](https://github.com/workcaominh-gif/mono-occupancy-world-model/releases/tag/v1.0); the full list with sizes and checksums is in [release/CHECKPOINTS.md](release/CHECKPOINTS.md). Planned assets (all trained on nuScenes, CC BY-NC-SA 4.0, non-commercial):

| Asset | What | Status |
|---|---|---|
| `stageA_front_r50_ema_step56000_fp32.safetensors` (212 MB) | Stage A, EMA, step 56,000; loads with `scripts/smoke_stageA.py --weights` | prepared on the Mac, checked |
| `stageA_front_r50_ema_step77000_fp32.safetensors` | Stage A at step 77,000, the checkpoint behind 20.38 mIoU / 35.85 IoU | to be fetched from the cloud drive and slimmed |
| `stageB_fuse1_best_step38000.pth` (2 MB) | Stage B-fuse learned fusion layer (behind 20.70 / 35.91) | to be fetched |
| `stageC_first_design_C1fuse_final.pth` (12 MB) | first Stage C design (0.87 M parameters) | to be fetched |

The Stage C VAE and the 37.5 M latent forecaster were not found in the cloud-drive checkpoint listing of 7 December; they may be in another folder (unverified), so they are not promised. The source paths are in `release/DRIVE_CHECKPOINTS_WANTED.txt`.

## Data and licences

- Code in this repository: MIT (`LICENSE`).
- nuScenes (images, CAN bus): CC BY-NC-SA 4.0, non-commercial, https://www.nuscenes.org. Rendered demo videos of val scenes and nuScenes-trained weights carry the same non-commercial, share-alike terms.
- SurroundOcc occupancy labels (200 x 200 x 16, 0.5 m; not Occ3D). Setup script uses an unofficial Hugging Face mirror of the labels; the official copy is on Baidu Pan. Licence of the labels: follows nuScenes (unverified).
- GaussianWorld (CVPR 2025, https://github.com/zuosc19/GaussianWorld) and GaussianFormer (ECCV 2024, https://github.com/huang-yh/GaussianFormer): third-party code. GaussianWorld had no LICENSE file when we cloned it (commit `b43629e`), so nothing of it is copied here; `colab_setup.sh` clones it at runtime and our `front/` and `wm_occ/` files import it. The licence of GaussianFormer was not read (unverified). See `NOTICE.md`.
- Nexar Collision Prediction dataset (only for the joint3d result): Open Data License; Moura, Daniel C., and Zvitia, Orly. "Nexar Collison Dataset." Hugging Face, 2025, https://huggingface.co/datasets/nexar-ai/nexar_collision_prediction. No Nexar video is in this repository.
- The two Vietnam clips are the author's own phone recordings.

## Limitations

- One camera, one dataset (nuScenes Boston and Singapore); no result on Vietnamese roads beyond the qualitative clips, which have no ground truth and an assumed camera calibration.
- Stage A and B numbers are on the front wedge of 20 val scenes, not on the full official split; they have no published counterpart. The 20.38 checkpoint (step 77,000) is not in this repository; the released step-56,000 checkpoint was not scored on the 20 scenes (a 40-frame sample gave 18.37 mIoU pooled, [12]).
- The forecaster is not better than the no-learning plan-warp baseline, and from camera input it is weak.
- No temporal model beyond Stage B-fuse was shown to beat the single-frame model by more than 0.4 mIoU.
- The final Stage C evaluation file is missing; see the notes under the results.
- The iPhone benchmark measures speed and equivalence to CUDA, not accuracy on new data.

## Citation of the work this builds on

- Zuo, Sicheng et al. "GaussianWorld: Gaussian World Model for Streaming 3D Occupancy Prediction." CVPR 2025, arXiv:2412.10373.
- Huang, Yuanhui et al. "GaussianFormer: Scene as Gaussians for Vision-Based 3D Semantic Occupancy Prediction." ECCV 2024, arXiv:2405.17429. And "GaussianFormer-2", arXiv:2412.04384.
- Wei, Yi et al. "SurroundOcc: Multi-Camera 3D Occupancy Prediction for Autonomous Driving." ICCV 2023.
- Caesar, Holger et al. "nuScenes: A multimodal dataset for autonomous driving." CVPR 2020.
- Zheng, Wenzhao et al. "OccWorld: Learning a 3D Occupancy World Model for Autonomous Driving." ECCV 2024, arXiv:2311.16038; DOME (occupancy VAE + diffusion world model) for the VAE design.
- Yu, Zichen et al. "FlashOcc: Fast and Memory-Efficient Occupancy Prediction via Channel-to-Height Plugin." arXiv:2311.12058.

## Source files for the numbers

Paths are relative to the root of the private research repository the code was extracted from. Copies of the first two are in `docs/`, the others in `results/`, `phone/results/` and `front/results/`.

1. `worldmodel_v0/RESULTS.md` (copy: `docs/RESULTS_V0.md`), `worldmodel_v0/results/base_metrics.json` (copy: `results/base_metrics.json`), `worldmodel_v0/README.md` (copy: `docs/V00_REPRODUCTION.md`).
2. `docs/nuscenes_occupancy_results_2026-11-26.md`, section 3 and 5(a) (GaussianWorld single-frame on the wedge 20.98 / 38.45).
3. `docs/stageB_fuse_final_2026-11-27.md` (copy: `docs/STAGE_B_FUSE_BOOTSTRAP.md`), `worldmodel_v0/front/results/stageB_fuse_final_bootstrap.json` (copy: `front/results/`); Stage A 20.38 / 35.85 also in `docs/SUMMARY_2026-11-28.md` section 6 and `webui/world3d.html`.
4. `docs/stageB_eval_prompt_2026-11-27.md` line 7 (17.53 vs about 18.6).
5. `docs/SUMMARY_2026-11-28.md` section 6 (36.1 / 51.6 from true maps, full grid; 9.6 / 24.1 from camera, wedge); `docs/wm_collision_decision_2026-11-27.md` (36.1 vs 9.6).
6. Owner's run notes of 27/11 (mid-training evaluation: copy-last 11.5 / 24.4, plan-warp 41.5 / 56.7); no repository file (unverified).
7. `worldmodel_v0/results/obj_measure_report.txt` (copy: `results/obj_measure_report.txt`).
8. `webui/world3d.html` (copy: `docs/index.html`), video captions.
9. `docs/wm_collision_decision_2026-11-27.md`, `webui/world3d.html`.
10. `docs/SUMMARY_2026-11-28.md` section 1.
11. `worldmodel_v0/phone/results/iphone_all.json`, `iphone_cpu.json`, `iphone_ane_fast.json` (copies in `phone/results/`).
12. `worldmodel_v0/phone/results/runtime_accuracy_mac_all.json` (copy in `phone/results/`; agreement numbers are from the Mac Core ML runs).
