# Third-party code, models and data

This repository (MIT, see `LICENSE`) builds on the following. Nothing below is copied into the repository unless stated.

| Component | Use here | Licence | Status |
|---|---|---|---|
| GaussianWorld, https://github.com/zuosc19/GaussianWorld, commit `b43629eaecffd5a7cbaac1a55517766e6263e4fc` | cloned at run time by `colab_setup.sh`; `front/` and `wm_occ/` import its `model`, `dataset`, `loss`, `utils` packages unmodified; released GaussianFormer-B / GaussianWorld weights are used for the V0.0 reproduction and as warm start | no LICENSE file in the repository when we cloned it (recorded in `docs/V00_REPRODUCTION.md`) | not vendored; research use only; re-check before any redistribution |
| GaussianFormer / GaussianFormer-2, https://github.com/huang-yh/GaussianFormer | the architecture GaussianWorld extends; not vendored | not checked (unverified) | link only |
| `phone/gwphone/` | our own pure-PyTorch re-implementation of the Stage A forward pass; its docstrings say it mirrors the maths of the GaussianWorld CUDA ops and spconv; no upstream source file is included | MIT (ours) | maintainer should confirm that this is acceptable given the upstream has no licence |
| FlashOcc R50 weights, https://github.com/Yzichen/FlashOCC | initialisation of the ResNet-50 (`front/convert_flashocc_r50.py`); weights not included | not checked (unverified) | |
| SurroundOcc occupancy labels, https://github.com/weiyithu/SurroundOcc | training and evaluation labels; unofficial Hugging Face mirror used by `prep_data.py` | follows nuScenes (unverified) | not included |
| nuScenes, https://www.nuscenes.org | images, poses, CAN bus; rendered occupancy videos in `media/` and the released Stage A weights are derived from it | CC BY-NC-SA 4.0 (non-commercial, share-alike, attribution) | derived material must keep the same terms |
| Nexar Collision Prediction dataset | only for the joint3d negative result (numbers quoted, no data) | Nexar Open Data License. Moura, Daniel C., and Zvitia, Orly. "Nexar Collison Dataset." Hugging Face, 2025, https://huggingface.co/datasets/nexar-ai/nexar_collision_prediction | |
| OccWorld / DOME | design of the VAE + latent forecaster (re-implemented, no code copied) | n/a | citation only |
| torchvision ResNet-50 definition, PyTorch | used in `phone/gwphone/model.py` | BSD-3-Clause | dependency |

The two Vietnam demo clips (`media/vn_*.mp4`) are the author's own phone recordings.
