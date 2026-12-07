# Checkpoints

Weights are not stored in git. `release/` is gitignored; upload the files below as release assets.

## Prepared on the Mac

| Item | Value |
|---|---|
| What | Stage A, front camera only, ResNet-50 + FPN, 3,800 Gaussians, EMA weights at training step 56,000 (not the step-77,000 "best" used for the 20.38 / 35.85 result) |
| Local source | the author's working tree, `worldmodel_v0/phone/data/model_ema_step56000.pth` (dict with keys `model`, `step`; fp32, 211,945,811 bytes, sha256 `817ab391a96f714fb10f2b3e1b16adaf6d858a4816e9c27360bf857783de4d3e`) |
| Release file | `release/stageA_front_r50_ema_step56000_fp32.safetensors` (weights only, fp32, 601 tensors, 50.97 M parameters, 211,815,456 bytes) |
| sha256 | `0d396f111817d1708fd819c0d4a865f20ba3a051d1d5d180ff18febefebf90a3` |
| Format | safetensors; keys equal the keys of `phone/gwphone/model.py::FrontOccModel` (`load_state_dict(strict=True)`) |
| Verified | loads into `FrontOccModel`; logits on a real val frame (frame 0 of the phone dumps) identical to the original `.pth` (max abs difference 0.0); `python scripts/smoke_stageA.py --weights ...` runs |
| fp16 | tried and rejected: logits differ by up to 6.2 from fp32 on the same frame (argmax agreement 99.74%), which fails the 1e-3 reproduction check, so the file is fp32 |
| Score | mIoU / IoU of this checkpoint on the 20-scene wedge: not measured. 40-frame sample (Mac Core ML pipeline vs CUDA): 18.37 / 34.69 pooled |
| Trained on | nuScenes (CC BY-NC-SA 4.0) with SurroundOcc labels, initialised from a FlashOcc ResNet-50 and, for the head, the released GaussianFormer-B weights (see `front/run_front.py --warm`) |
| Publishable | yes, under CC BY-NC-SA 4.0 (non-commercial, share-alike). Caveat: the initial weights come from third-party releases whose licences were not checked (FlashOcc, GaussianFormer-B / GaussianWorld, which has no LICENSE file); check before publishing |

Use: `net = gwphone.model.FrontOccModel(); net.load_state_dict(safetensors.torch.load_file(path), strict=True)`.

## Not on the Mac (on the author's cloud storage)

Found nowhere under the local trees (`find` for `*.pt` / `*.pth` larger than 1 MB in any `worldmodel*` path returned only the file above). The names below come from the defaults in the code and from run notes; see `DRIVE_CHECKPOINTS_WANTED.txt`. Exact files are (unverified).

| Stage | Path (relative to the cloud folder `nuscenes/`) | Note |
|---|---|---|
| Stage A best (20.38 / 35.85, step 77,000) | `runs/front_r50_flash3ep_vast/stageA/ckpts/step_77000.pth` (212 MB; present in the cloud-drive listing of 7 December; also `best.pth`, 424 MB, which holds more than the weights) | the code default was renamed to `work/runs/front_r50_stageA/stageA/best.pth` in this repo; the Vietnam demo caption names this file and step 77,000 |
| Stage B-fuse final (20.70 / 35.91) | `runs/front_r50_stageB_fuse/fuse1/best.pth` (2 MB; `FINAL_stageB.pth` is not in the listing) | copy of `fuse1/best.pth`, step 38,000, C = 48 |
| Stage C VAE | `runs/wm_occ/vae/best.pt` (with `best.json`) | 9.4 M parameters; not in the cloud-drive listing of 7 December (unverified) |
| Stage C forecaster (true-map input) | `runs/wm_occ/forecast/best.pt` and `runs/wm_occ/forecast/vae_used.pt` | 37.5 M parameters; not in the cloud-drive listing of 7 December (unverified) |
| Stage C forecaster (camera-map input) | `runs/wm_occ/forecast_cam/` | optional |
| Stage C first design (0.87 M) | `runs/front_r50_stageC_fuse/C1fuse/final.pth` (12 MB; C2fuse and C3fuse also exist) | optional |

A 6-camera run on the cloud (`runs/front_r50_6cam/stageA/latest.pth`, 830 MB) is not the one-camera model and should not be released as such.
Waymo-trained weights: none in this project.
