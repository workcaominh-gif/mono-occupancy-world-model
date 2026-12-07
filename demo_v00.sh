#!/usr/bin/env bash
# V0.0 demo video (GaussianWorld streaming ckpt, 3 nuScenes val scenes, 3 s camera BLACKOUT in each). Run AFTER colab_setup.sh all
# (same venv/repo/data/ckpt/config as eval_v00.sh). See demo_v00.py docstring for the blackout code path.
# usage: bash demo_v00.sh [smoke|full]
#   smoke  1 scene, 4 normal + 2 blackout + 2 tail keyframes, nothing copied to Drive   (~2-3 min incl. model load)
#   full   3 auto-picked scenes (20 normal + 6 blackout + 6 tail keyframes each) -> Drive results/v00/demo/   (~10-15 min on L4)
# env: SCENES=scene-0103,scene-0553  override the automatic pick; INTERP=hold|blend (default hold = strictly causal display)
set -euo pipefail
MODE="${1:-full}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DRIVE=${DRIVE:-work}
WORK=${WORK:-/content/gw_work}; REPO=$WORK/GaussianWorld; VENV=${VENV:-/content/venv_gw}; PY=$VENV/bin/python
export PATH=$VENV/bin:$PATH CUDA_HOME=/usr/local/cuda-11.8 PYTHONPATH="$REPO:${PYTHONPATH:-}"
command -v ffmpeg >/dev/null || { apt-get update -qq && apt-get install -y -qq ffmpeg; }
[ -f "$REPO/out/ckpt_stream.pth" ] || { echo "missing $REPO/out/ckpt_stream.pth: run colab_setup.sh all"; exit 1; }
ARGS=(--repo "$REPO" --config config/nusc_surroundocc_stream_eval.py --ckpt out/ckpt_stream.pth --interp "${INTERP:-hold}")
[ -n "${SCENES:-}" ] && ARGS+=(--scenes "$SCENES" --n-scenes "$(echo "$SCENES" | tr ',' '\n' | wc -l)")
case "$MODE" in
  smoke) ARGS+=(--out "${OUT:-/content/gw_out}/demo_smoke" --n-scenes 1 --lead 4 --black 2 --tail 2) ;;
  full)  ARGS+=(--out "${OUT:-/content/gw_out}/demo" --drive-out "$DRIVE/results/v00/demo") ;;
  *) echo "mode: smoke|full"; exit 2 ;;
esac
mkdir -p "${OUT:-/content/gw_out}"
cd "$REPO"
$PY "$HERE/demo_v00.py" "${ARGS[@]}" 2>&1 | tee "${OUT:-/content/gw_out}/demo_$MODE.log"
