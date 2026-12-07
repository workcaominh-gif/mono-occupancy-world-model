#!/usr/bin/env bash
# V0.0 eval-only: official GaussianWorld eval.py on nuScenes val, metrics JSON next to the paper's numbers.
# usage: bash eval_v00.sh MODE      (run colab_setup.sh all first)
#   smoke        1 scene, base ckpt, single-frame      (~2 min; pipeline sanity, not comparable)
#   base         FULL val, single-frame (official protocol, num_frames=1)          -> target mIoU 19.85
#   stream       FULL val, official stream-test config (num_frames=30 windows)     -> target mIoU 22.13, IoU 33.40  (LONG)
#   stream_scene whole-scene windows (num_frames = shortest val scene), NOT the official window; ~1/8 of stream cost
#   stream_sub   official config on first N_SCENES scenes (default 25); NOT comparable to the paper
# Outputs: $OUT/<mode>/{eval.log,metrics.json}, copied to Drive results/v00/.
set -euo pipefail
MODE="${1:?mode: smoke|base|stream|stream_scene|stream_sub}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DRIVE=${DRIVE:-work}
WORK=${WORK:-/content/gw_work}; REPO=$WORK/GaussianWorld; VENV=${VENV:-/content/venv_gw}; PY=$VENV/bin/python
OUT=${OUT:-/content/gw_out}/$MODE; mkdir -p "$OUT" "$DRIVE/results/v00"
cd "$REPO"
export PATH=$VENV/bin:$PATH CUDA_HOME=/usr/local/cuda-11.8 PYTHONPATH="$REPO:${PYTHONPATH:-}"
VALPKL=data/nuscenes_temporal_infos_val.pkl
NF_ARGS=(); PROTO=official_full; EXTRA=()
case "$MODE" in
  smoke|base)  CFG=config/nusc_surroundocc_base_eval.py;   CK=out/ckpt_base.pth;   RUN=scripts/eval_base.sh ;;
  stream*)     CFG=config/nusc_surroundocc_stream_eval.py; CK=out/ckpt_stream.pth; RUN=scripts/eval_stream.sh ;;
  *) echo "bad mode"; exit 2;;
esac
case "$MODE" in
  smoke)        N=1;  PROTO=smoke ;;
  stream_sub)   N=${N_SCENES:-25}; PROTO=subset ;;
  stream_scene) N=0;  PROTO=whole_scene_window ;;
  *)            N=0 ;;
esac
if [ "$N" -gt 0 ]; then
  VALPKL=$OUT/val_subset.pkl; $PY -I "$HERE/prep_data.py" subset data/nuscenes_temporal_infos_val.pkl "$VALPKL" "$N"
fi
if [ "$MODE" = stream_scene ]; then
  MINLEN=$($PY -I -c "import pickle;d=pickle.load(open('data/nuscenes_temporal_infos_val.pkl','rb'))['infos'];print(min(len(v) for v in d.values()))")
  EXTRA+=("num_frames_override=$MINLEN"); echo "whole-scene window = $MINLEN frames"
fi
# derived config: val pkl swapped for subset if any; unused train loader pointed at val pkl (avoids the 530 MB train pkl)
DCFG=$OUT/$(basename "$CFG")
sed -e "s#imageset = 'data/nuscenes_temporal_infos_train.pkl'#imageset = '$VALPKL'#" \
    -e "s#imageset = 'data/nuscenes_temporal_infos_val.pkl'#imageset = '$VALPKL'#" "$CFG" > "$DCFG"
[ "$MODE" = stream_scene ] && sed -i "s#^num_frames = .*#num_frames = $MINLEN#" "$DCFG"
grep -n "imageset\|^num_frames" "$DCFG"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | tee "$OUT/gpu.txt"
T0=$(date +%s)
bash "$RUN" "$DCFG" "$CK" "$OUT/work" 2>&1 | tee "$OUT/eval.log"
T1=$(date +%s)
GWSHA=$(git rev-parse HEAD)
$PY -I "$HERE/make_metrics_json.py" "$(ls -t "$OUT"/work/*.log | head -1)" "$OUT/metrics.json" "$MODE" \
    protocol=$PROTO gw_commit=$GWSHA seconds=$((T1-T0)) gpu="$(cat "$OUT/gpu.txt")" "${EXTRA[@]}" ckpt=$CK scenes=$([ "$N" -gt 0 ] && echo $N || echo all)
mkdir -p "$DRIVE/results/v00/$MODE"; cp "$OUT/metrics.json" "$OUT/eval.log" "$DRIVE/results/v00/$MODE/"; cp "$HERE/paper_numbers.json" "$DRIVE/results/v00/"
echo "metrics: $OUT/metrics.json (copied to $DRIVE/results/v00/$MODE/)"
