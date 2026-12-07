#!/usr/bin/env bash
# 12 fps demo of Stage B-fuse (frozen Stage A + learned temporal fusion). Light on the GPU (memory capped at GPU_FRAC, default 0.2), CPU renders (nice'd).
# usage: CUDA_VISIBLE_DEVICES=<gpu of the run> bash demo_fuse.sh FUSE_CKPT TAG [smoke|full]
#   e.g. CUDA_VISIBLE_DEVICES=1 bash demo_fuse.sh /content/work/demo_fuse1.pth stageB-fuse1-img38000 full
# env: SCENES=scene-0916,scene-0796,scene-0103  FRAMES=32 (keyframes per scene)  GPU_FRAC=0.2  WORKERS=6 (render)  OUT=/content/front_demo_out  DRIVE_OUT=<flat 00_ALL_VIDEOS folder>
set -euo pipefail
CKPT="${1:?fuse ckpt}"; TAG="${2:?tag}"; MODE="${3:-full}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
R=/content/gw_work/GaussianWorld; OUT=${OUT:-/content/front_demo_out}
source /content/jobs/wmB/env.sh                       # FRONT_BGR=1 FRONT_GPU_INV=1 FRONT_WEDGE_FILL=1 FRONT_AMP=bf16 + PYTHONPATH (same as the fuse training)
export FRONT_LEN_CURRICULUM=0 FRONT_RESEED_FRAC=0 FRONT_HIST_GATE=0 PYTHONPATH=$R:$HERE:$(dirname "$HERE") CUDA_HOME=/usr/local/cuda-11.8 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
command -v ffmpeg >/dev/null || { apt-get update -qq && apt-get install -y -qq ffmpeg; }
[ -f "$CKPT" ] || { echo "missing checkpoint $CKPT"; exit 1; }
ARGS=(--repo "$R" --fuse-ckpt "$CKPT" --tag "$TAG" --out "$OUT" --gpu-frac "${GPU_FRAC:-0.2}" --workers "${WORKERS:-6}" --frames "${FRAMES:-32}")
[ -n "${SCENES:-}" ] && ARGS+=(--scenes "$SCENES")
[ -n "${DRIVE_OUT:-}" ] && ARGS+=(--drive-out "$DRIVE_OUT")
[ "$MODE" = smoke ] && ARGS=("${ARGS[@]}" --scenes scene-0916 --frames 6 --no-drive)
mkdir -p "$OUT"; cd "$R"
nice -n 10 /content/venv_gw/bin/python "$HERE/demo_fuse.py" "${ARGS[@]}" 2>&1 | tee "$OUT/demo_${TAG}.log"
