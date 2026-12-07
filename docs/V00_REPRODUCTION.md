# repo root / V0.0 - reproduce GaussianWorld on nuScenes (eval only)

Goal: prove our pipeline (Colab + Drive data + official eval code + released ckpt) reproduces the paper's published numbers.
No training, no new model. GaussianWorld (CVPR 2025, arXiv 2412.10373, https://github.com/zuosc19/GaussianWorld) is cloned at runtime
(pinned commit `b43629ea`); it has **no LICENSE file**, so research/eval use only and nothing of it is vendored here.

## Numbers to match (nuScenes val, SurroundOcc labels, 16 classes, mIoU over classes 1..16, label 0 ignored)
| model | checkpoint | mIoU target | IoU | source |
|---|---|---|---|---|
| GaussianFormer-B single frame | `ckpt_base.pth` | **19.85** (README) / 19.73 (paper Table 1) | 30.68 | README, arXiv Table 1 |
| GaussianWorld streaming | `ckpt_stream.pth` | **22.13** | **33.40** | README, arXiv Table 1 |
Abstract-level "19.9 / 22.1" = the same. Per-class paper values: `paper_numbers.json`. Pass = |our mIoU - README number| <= 0.15 on the full official protocol.
The paper does not state the streaming window; the released config does: sliding windows of `num_frames=30` per val scene, history reset at each window start, confusion matrix accumulated over all frames of all windows.

## Findings (from README, configs, code)
- **Labels**: SurroundOcc occupancy (NOT Occ3D). 200x200x16 @0.5 m, one `<lidar_basename>.pcd.bin.npy` per keyframe, shape (n,4) = x,y,z,class; 0=noise(ignored), 1..16 objects, 17 empty. Official host is **Baidu Pan** (login needed): val 627 MB https://pan.baidu.com/s/1UgiGm-ftrA91QBuEgmauTQ?pwd=31y8 , train 3.2 GB https://pan.baidu.com/s/1vI6bwxnNSrfM5C2sZaa2kA?pwd=hxdy . The setup script instead uses an **unofficial HF mirror** `sangramrout/surroundOCC` (4 shards, 2.59 GB zstd, 34149 files = train 28130 + val 6019; no login). Verified only by metadata (counts, sizes); `prep_data.py check` validates val file coverage and shape/class range, and the reproduction itself is the real check. If numbers are off, replace with the official zip (put in Drive `labels/manual/`).
- **Info pkl**: `nuscenes_temporal_infos_{train,val}.pkl` (dict `infos` scene -> list of keyframe infos), download only, no generator in repo. Tsinghua cloud public share (no login): https://cloud.tsinghua.edu.cn/d/095a624d621b4aa98cf9/ ; val 108 MB, train 531 MB. eval.py also builds the (unused) train loader, so `eval_v00.sh` points the train imageset at the val pkl in a derived config; the train pkl is not needed.
- **Checkpoints** (public, no login, sizes checked via HEAD): base https://cloud.tsinghua.edu.cn/f/a749f8c59e554a46a596/?dl=1 (298,028,282 B); stream https://cloud.tsinghua.edu.cn/f/4939dcc50b2a44c1b98d/?dl=1 (298,029,831 B). **Backbone** R101-DCN FCOS3D: https://cloud.tsinghua.edu.cn/f/00fea9c23eac448ea9f5/?dl=1 (177,818,375 B). The eval config still lists the backbone as `init_cfg` Pretrained, so the file must exist at `pretrain/r101_dcn_fcos3d_pretrain.pth` even though the ckpt overrides the weights.
- **Env (official docs/installation.md)**: Python 3.8.16, torch 2.0.0 + torchvision 0.15.1 (cu118), mmcv 2.0.1, mmdet 3.0.0, mmsegmentation 1.0.0, mmdet3d 1.1.1, spconv-cu117, timm, NVIDIA gpu_affinity. Custom CUDA ops: `model/encoder/gaussian_encoder/ops` (deformable aggregation) and `model/head/localagg` (local_aggregate, 3DGS-style rasterizer). mmdet3d 1.1.1 is pure python (`ext_modules=[]`), only its registry is imported.
- **Keyframes only: sufficient.** Dataset classes read only the 6 `samples/CAM_*` JPEGs per keyframe plus the label npy; the lidar path is used only for its filename, `sweeps` is stored but never read, and consecutive keyframes (2 Hz) are exactly what the streaming windows use. Needs all 10 blobs because val scenes are spread over them. maps / can_bus / map-expansion are NOT needed. Extra: the info pkl's cam paths are rewritten to `data/nuscenes/...` by `prep_data.py fixpkl`.

## Plan on Colab (pins in `colab_setup.sh`)
Colab's own python/torch is too new for this stack, so everything runs in a **uv venv, Python 3.8** at `/content/venv_gw` with torch 2.0.0+cu118 (works on any current driver; L4 sm_89 and A100 sm_80 are supported by 11.8), mmengine 0.10.4, mmcv 2.0.1 prebuilt wheel (cu118/torch2.0.0), mmdet 3.0.0, mmseg 1.0.0, mmdet3d 1.1.1 (--no-deps), numpy 1.23.5, spconv-cu118 (fallback cu117), timm 0.9.12, setuptools 69.5.1. The two ops need an **nvcc 11.8** matching torch's CUDA: apt `cuda-nvcc-11-8` etc. on Ubuntu 22.04, fallback micromamba `cuda-toolkit=11.8` + gcc 11 (also used if gcc>11). mmcv fallback: source build with `MMCV_WITH_OPS=1 FORCE_CUDA=1` (~25 min).
```
bash colab_setup.sh download   # CPU ok, once: ckpts, pkl, label shards -> Drive nuscenes/{ckpt,labels} (~4.1 GB)
bash colab_setup.sh all        # GPU runtime: env, clone, ops, (download), extract val images+labels to /content/data, link
bash eval_v00.sh smoke         # 1 scene, ~2-3 min
bash eval_v00.sh base          # full val single frame  -> 19.85
bash eval_v00.sh stream        # full official stream   -> 22.13 / 33.40 (long)
```
Other modes: `stream_scene` (whole-scene window, shortest val scene length; ~1/8 cost; NOT official), `stream_sub` (official config, first `N_SCENES`=25 scenes; NOT comparable). JSON is flagged `comparable_to_paper` and `pass` only for official_full. Results: `/content/gw_out/<mode>/metrics.json`, copied to Drive `results/v00/<mode>/` with the paper numbers. Extraction streams the 10 keyframe tgz (several GB each, from Drive) and keeps only the 36k val camera JPEGs (~6-8 GB local), 4 tarballs in parallel; wait for all 10 blobs (`ALLOW_PARTIAL=1` overrides, but results then invalid).

## Compute estimate (unmeasured; GaussianFormer paper reports ~0.37 s/frame fp32 on a 4090-class GPU, amp=False in config)
- single-frame val: 6019 frames -> ~35-40 min A100, ~70-90 min L4.
- official stream: scenes are ~40 keyframes, so 150 x (40-30+1) windows x 30 frames ~ 49k frame-forwards = **~8x base: ~5 h A100, ~10 h L4**. Infeasible in one sitting on L4 -> use `stream_scene` (~6k frames, ~40 min A100) or `stream_sub` first, and run the full one in background chunks only if the owner wants the exact number (needs resume logic; none yet).
- setup: env ~6-10 min (apt toolkit ~3 min, ops build ~5-8 min), download ~4 GB, extraction ~10-20 min (Drive read bound). Data loading uses 2 workers; JPEG decode of 6 cams may be CPU-bound on 2-4 vCPU runtimes.

## Risks
1. Label mirror is unofficial and unverified against the official zip; label bytes decide the metric. Fallback: Baidu Pan (login, manual download into Drive `labels/manual/`).
2. nvcc 11.8 install on Colab (apt repo/OS version, gcc>11) and mmcv/spconv wheels are untested here (nothing was run; only `bash -n` and the helper scripts on synthetic data). First GPU run should be `colab_setup.sh env` then `ops` and fix forward.
3. Full official stream eval is ~5-10 h; a faithful number may need a resumable chunked runner or a real GPU for hours (Colab idle/disconnect limits, Mac sleep).
4. Single-frame README number 19.85 vs paper Table 1 19.73 (GaussianFormer-B); use the README ckpt number as the match target, report both.
5. Window-boundary protocol is inferred from the config (`num_frames=30`), not documented in the paper; small mismatches vs 22.13 would first be suspected there.
6. Tsinghua cloud / HF links can rate-limit or change; downloads are size-checked and resumable, results cached on Drive.
7. Val scenes shorter than the window drop out of the official stream eval (windows = len-30+1); fine for val (>=39 frames expected, checked at runtime by `stream_scene`).

## Demo: what the world model shows
`bash demo_v00.sh smoke` (1 tiny scene, ~2-3 min) then `bash demo_v00.sh full` (3 scenes, ~10-15 min on L4). Same venv, repo, config (`nusc_surroundocc_stream_eval.py`), data and `ckpt_stream.pth` as `eval_v00.sh`; run after `colab_setup.sh all`. `SCENES=a,b,c` overrides the automatic pick, `INTERP=blend` cross-fades instead of holding frames.
Output (Drive `results/v00/demo/`): `demo_v00.mp4` (1920x1080, h264 crf 23, 10 fps), `demo_v00_phone.mp4` (1280x720, <= 25 MB), `demo_v00_metrics.json` (per-frame mIoU / dynamic-class mIoU / geometric IoU for every frame and method, scene-selection table, per-phase means), QA PNGs.
- **Layout**: 6 cameras (3x2) / ground-truth occupancy / model occupancy (3D chase view, standard nuScenes-occupancy palette, ego car = white box) / top-down map of prediction vs GT, plus a live mIoU chart and plain-words captions.
- **Scenes**: picked automatically from val labels + poses over the blackout window: most car voxels (busy street), largest yaw change (turn), most pedestrian voxels; each needs the ego car to move (>= 4-6 m) so the baselines are not trivial. 20 keyframes (10 s) normal, 6 keyframes (3 s) blackout, 6 keyframes cameras back on.
- **Blackout** (`step_blackout` in `demo_v00.py`): no images are used and the backbone/neck never run (a forward hook asserts it). The previous Gaussians are aligned to the new ego frame with the real nuScenes ego pose (`future_decoder.warp_anchor`, the world model's action input), then the unchanged encoder (spconv context, FFN, 4 refinement layers that move the dynamic Gaussians) runs with the image-aggregation layer replaced by "image evidence = all-zero feature map". Gaussians freshly filled into newly entered area are muted (nothing is known there). Honest caveat: the model was not trained camera-free, so this probes its learned propagation (carried instance features + motion head); expect it to degrade over the 3 s.
- **Scores shown**: model (blackout), same model with cameras kept on (reference), "slide map only" (last prediction moved by ego pose, static world) and "frozen" (last prediction copied unchanged). The question the demo answers: does the learned propagation beat doing nothing / only compensating ego motion? Numbers are per-frame mIoU over the classes present (label 0 ignored), not comparable to the dataset-level 22.13.
- **Causal**: each frame uses only past and current inputs; the model gets a dummy label, GT is only used for scoring/display. 2 Hz keyframes are held for 5 video frames (default); `blend` is cosmetic post-hoc smoothing and uses the next keyframe, so it is not strictly causal.
