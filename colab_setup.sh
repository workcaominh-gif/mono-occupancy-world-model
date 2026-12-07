#!/usr/bin/env bash
# V0.0 setup for GaussianWorld eval-only on a Colab GPU runtime.
# usage: bash colab_setup.sh [all|env|clone|ops|download|extract|link]   (stages are idempotent)
#   download : CPU only; fills Drive labels/ ckpt/ (run once, reused). Safe on any runtime with Drive mounted.
#   extract  : raw tarballs on Drive -> /content/data/nuscenes (local disk; only the val camera images)
# GaussianWorld has no LICENSE file: research/eval only, cloned at runtime, never vendored here.
set -euo pipefail
STAGE="${1:-all}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DRIVE=${DRIVE:-work}
RAW=$DRIVE/raw; LABELS=$DRIVE/labels; CKPT=$DRIVE/ckpt
WORK=${WORK:-/content/gw_work}; REPO=$WORK/GaussianWorld; VENV=${VENV:-/content/venv_gw}
DATA=${DATA:-/content/data/nuscenes}; LBL_LOCAL=${LBL_LOCAL:-/content/data/surroundocc}
GW_URL=https://github.com/zuosc19/GaussianWorld; GW_SHA=b43629eaecffd5a7cbaac1a55517766e6263e4fc
TSU=https://cloud.tsinghua.edu.cn
URL_BASE=$TSU/f/a749f8c59e554a46a596/?dl=1            # ckpt_base.pth   298028282 B
URL_STREAM=$TSU/f/4939dcc50b2a44c1b98d/?dl=1          # ckpt_stream.pth 298029831 B
URL_R101=$TSU/f/00fea9c23eac448ea9f5/?dl=1            # r101_dcn_fcos3d_pretrain.pth 177818375 B
URL_VALPKL="$TSU/d/095a624d621b4aa98cf9/files/?p=/nuscenes_temporal_infos_val.pkl&dl=1"   # 108360200 B
HF=https://huggingface.co/datasets/sangramrout/surroundOCC/resolve/main   # UNOFFICIAL mirror of SurroundOcc 200x200x16 labels (4 shards, ~2.59 GB)
PY=$VENV/bin/python
log(){ echo -e "\n=== [$(date +%H:%M:%S)] $* ==="; }

dl(){ # dl URL DEST EXPECTED_BYTES  (resumable; skip if size already right)
  local url=$1 dest=$2 size=$3
  if [ -f "$dest" ] && [ "$(stat -c %s "$dest")" = "$size" ]; then echo "have $dest"; return; fi
  mkdir -p "$(dirname "$dest")"
  curl -fL --retry 5 --retry-delay 5 -C - -o "$dest" "$url"
  [ "$(stat -c %s "$dest")" = "$size" ] || { echo "SIZE MISMATCH $dest (want $size)"; exit 1; }
}

stage_env(){
  log "env: CUDA 11.8 toolkit (nvcc) for compiling ops against torch 2.0.0+cu118"
  nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv
  export TORCH_CUDA_ARCH_LIST="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1)"
  if [ ! -x /usr/local/cuda-11.8/bin/nvcc ]; then
    . /etc/os-release
    if [ "$VERSION_ID" = "22.04" ]; then
      ( apt-get update -qq
        [ -f /usr/share/keyrings/cuda-archive-keyring.gpg ] || { curl -fsSLO https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb && dpkg -i cuda-keyring_1.1-1_all.deb && apt-get update -qq; }
        apt-get install -y -qq cuda-nvcc-11-8 cuda-cudart-dev-11-8 cuda-nvrtc-dev-11-8 libcublas-dev-11-8 \
          libcusparse-dev-11-8 libcusolver-dev-11-8 libcurand-dev-11-8 libcufft-dev-11-8 cuda-nvtx-11-8 ) \
        || echo "apt route failed -> conda fallback"
    fi
  fi
  if [ ! -x /usr/local/cuda-11.8/bin/nvcc ]; then   # FALLBACK: micromamba toolkit + gcc11 (any Ubuntu)
    log "fallback: micromamba cuda-toolkit 11.8"
    curl -fsSL https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xj -C /content bin/micromamba
    /content/bin/micromamba create -y -p /content/cuda118 -c nvidia/label/cuda-11.8.0 -c conda-forge cuda-toolkit=11.8 gxx_linux-64=11
    ln -sfn /content/cuda118 /usr/local/cuda-11.8
    export NVCC_PREPEND_FLAGS="-ccbin /content/cuda118/bin/x86_64-conda-linux-gnu-g++"
  fi
  GCCV=$(gcc -dumpversion | cut -d. -f1)
  if [ "$GCCV" -gt 11 ] && [ -z "${NVCC_PREPEND_FLAGS:-}" ]; then
    apt-get install -y -qq gcc-11 g++-11 && export NVCC_PREPEND_FLAGS="-ccbin /usr/bin/g++-11" CC=gcc-11 CXX=g++-11
  fi
  /usr/local/cuda-11.8/bin/nvcc --version | tail -2

  log "env: python 3.8 venv (uv) + pinned stack"
  command -v uv >/dev/null || pip install -q uv
  [ -x "$PY" ] || uv venv --python 3.8 "$VENV"
  PIP="uv pip install --python $PY"
  $PIP "setuptools==69.5.1" wheel ninja "numpy==1.23.5"
  $PIP torch==2.0.0 torchvision==0.15.1 --index-url https://download.pytorch.org/whl/cu118 --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match
  # mmcv 2.0.1 prebuilt wheel (cu118/torch2.0.0, cp38). Fallback: compile from source (~25 min).
  $PIP mmengine==0.10.4 
  $PIP "mmcv==2.0.1" -f https://download.openmmlab.com/mmcv/dist/cu118/torch2.0.0/index.html --no-deps \
    || { echo "mmcv wheel failed -> source build (~25 min)"
         CUDA_HOME=/usr/local/cuda-11.8 PATH=/usr/local/cuda-11.8/bin:$PATH MMCV_WITH_OPS=1 FORCE_CUDA=1 MAX_JOBS=4 \
           uv pip install --python $PY --no-build-isolation --no-cache-dir --no-deps "mmcv==2.0.1"; }
  $PIP opencv-python-headless==4.8.1.78 addict yapf==0.40.1 packaging pyyaml Pillow scipy matplotlib==3.7.2 \
       prettytable terminaltables pycocotools shapely six tqdm rich termcolor pyquaternion "timm==0.9.12"
  $PIP mmdet==3.0.0 mmsegmentation==1.0.0 --no-deps
  $PIP mmdet3d==1.1.1 --no-deps          # 1.1.1 is pure python (ext_modules=[]); transform_3d.py only imports its registry
  $PIP spconv-cu118 || $PIP spconv-cu117   # official doc says cu117; cu118 matches torch cu118
  $PIP "git+https://github.com/NVIDIA/gpu_affinity" pynvml
  $PIP zstandard "numpy==1.23.5"
  $PY - <<'PY'
import torch, mmcv, mmdet, mmseg, mmdet3d, spconv.pytorch, gpu_affinity
from mmcv.ops import DeformConv2d  # proves compiled mmcv ops
print("torch", torch.__version__, "cuda", torch.version.cuda, "avail", torch.cuda.is_available(), "mmcv", mmcv.__version__, "mmdet", mmdet.__version__, "mmdet3d", mmdet3d.__version__)
PY
}

stage_clone(){
  log "clone GaussianWorld @ $GW_SHA"
  mkdir -p "$WORK"
  [ -d "$REPO/.git" ] || git clone --depth 1 $GW_URL "$REPO"
  ( cd "$REPO" && { [ "$(git rev-parse HEAD)" = "$GW_SHA" ] || { git fetch --depth 1 origin $GW_SHA && git checkout -q $GW_SHA; }; } && git rev-parse HEAD )
}

stage_ops(){
  log "compile custom CUDA ops (2)"
  # uv's standalone python3.8 Python.h includes <crypt.h>; absent on Ubuntu 24.04 unless libcrypt-dev is installed
  [ -f /usr/include/crypt.h ] || apt-get install -y -qq libcrypt-dev
  # the conda gcc-11 sysroot used as nvcc host compiler lacks it too -> expose just that one header
  mkdir -p /content/extra_inc && cp /usr/include/crypt.h /content/extra_inc/ && export CPLUS_INCLUDE_PATH=/content/extra_inc${CPLUS_INCLUDE_PATH:+:$CPLUS_INCLUDE_PATH}
  export CUDA_HOME=/usr/local/cuda-11.8 PATH=/usr/local/cuda-11.8/bin:$PATH FORCE_CUDA=1 MAX_JOBS=${MAX_JOBS:-4}
  export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1)}"
  export NVCC_PREPEND_FLAGS="${NVCC_PREPEND_FLAGS:-}"
  if [ "$(gcc -dumpversion | cut -d. -f1)" -gt 11 ] && [ -z "$NVCC_PREPEND_FLAGS" ]; then
    if [ -x /content/cuda118/bin/x86_64-conda-linux-gnu-g++ ]; then export NVCC_PREPEND_FLAGS="-ccbin /content/cuda118/bin/x86_64-conda-linux-gnu-g++"
    else export NVCC_PREPEND_FLAGS="-ccbin /usr/bin/g++-11" CC=gcc-11 CXX=g++-11; fi
  fi
  for d in model/encoder/gaussian_encoder/ops model/head/localagg; do
    ( cd "$REPO/$d" && uv pip install --python $PY --no-build-isolation -e . )
  done
  ( cd "$REPO" && $PY -c "import torch; from model.encoder.gaussian_encoder.ops import DeformableAggregationFunction; from model.head.localagg.local_aggregate import LocalAggregator; print('ops import OK')" )
}

stage_download(){
  log "download -> Drive (labels, ckpt); once, resumable"
  mkdir -p "$CKPT" "$LABELS"
  dl "$URL_BASE"   "$CKPT/ckpt_base.pth"   298028282
  dl "$URL_STREAM" "$CKPT/ckpt_stream.pth" 298029831
  dl "$URL_R101"   "$CKPT/r101_dcn_fcos3d_pretrain.pth" 177818375
  dl "$URL_VALPKL" "$CKPT/nuscenes_temporal_infos_val.pkl" 108360200
  # SurroundOcc 200x200x16 labels (train 28130 + val 6019 npy). Official host is Baidu Pan (login) -> see README.
  # Unofficial HF mirror used here; drop official zips into $LABELS/manual/ to override.
  dl $HF/surroundocc-000.tar.zst "$LABELS/surroundocc-000.tar.zst" 566717313
  dl $HF/surroundocc-001.tar.zst "$LABELS/surroundocc-001.tar.zst" 512232461
  dl $HF/surroundocc-002.tar.zst "$LABELS/surroundocc-002.tar.zst" 725836222
  dl $HF/surroundocc-003.tar.zst "$LABELS/surroundocc-003.tar.zst" 782777186
  ls -la "$CKPT" "$LABELS"
}

stage_extract(){
  log "extract val camera images + val labels to local disk"
  [ -x "$PY" ] || { echo "run env stage first (need venv python)"; exit 1; }
  mkdir -p "$DATA" /content/data
  [ -d "$DATA/v1.0-trainval" ] || tar -xzf "$RAW/v1.0-trainval_meta.tgz" -C "$DATA"
  ls "$DATA"
  mapfile -t TG < <(ls "$RAW"/v1.0-trainval[0-9][0-9]_keyframes.tgz)
  echo "found ${#TG[@]} keyframe tarballs (need 10)"; [ "${#TG[@]}" -eq 10 ] || { echo "WARNING: not all 10 blobs on Drive yet"; [ "${ALLOW_PARTIAL:-0}" = 1 ] || exit 1; }
  $PY -I "$HERE/prep_data.py" extract_cams "$DATA" "$CKPT/nuscenes_temporal_infos_val.pkl" "${TG[@]}"
  $PY -I "$HERE/prep_data.py" extract_labels "$LABELS" "$CKPT/nuscenes_temporal_infos_val.pkl" "$LBL_LOCAL"
}

stage_link(){
  log "link data into repo + fix pkl paths"
  mkdir -p "$REPO/data" "$REPO/pretrain" "$REPO/out"
  ln -sfn "$DATA" "$REPO/data/nuscenes"; ln -sfn "$LBL_LOCAL" "$REPO/data/surroundocc"
  ln -sfn "$CKPT/r101_dcn_fcos3d_pretrain.pth" "$REPO/pretrain/r101_dcn_fcos3d_pretrain.pth"
  ln -sfn "$CKPT/ckpt_base.pth" "$REPO/out/ckpt_base.pth"; ln -sfn "$CKPT/ckpt_stream.pth" "$REPO/out/ckpt_stream.pth"
  # eval.py also builds the (unused) train loader -> we point the train imageset at the val pkl in derived configs (eval_v00.sh).
  $PY -I "$HERE/prep_data.py" fixpkl "$CKPT/nuscenes_temporal_infos_val.pkl" "$REPO/data/nuscenes_temporal_infos_val.pkl" "data/nuscenes"
  ( cd "$REPO" && $PY -I "$HERE/prep_data.py" check data/nuscenes data/surroundocc data/nuscenes_temporal_infos_val.pkl )
}

case "$STAGE" in
  env) stage_env;; clone) stage_clone;; ops) stage_ops;; download) stage_download;; extract) stage_extract;; link) stage_link;;
  all) stage_env; stage_clone; stage_ops; stage_download; stage_extract; stage_link;;
  *) echo "unknown stage $STAGE"; exit 2;;
esac
log "stage $STAGE done"
