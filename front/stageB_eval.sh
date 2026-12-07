#!/bin/bash
# usage: run_eval.sh TAG CKPT TESTS [extra args]   (GPU1 only, one job at a time)
source /content/jobs/wmB/env.sh; export FRONT_LEN_CURRICULUM=0 FRONT_RESEED_FRAC=0 FRONT_HIST_GATE=0
export PYTHONPATH=/content/gw_work/GaussianWorld:/content/wmEval/front:/content/wmEval CUDA_VISIBLE_DEVICES=1
cd /content/gw_work/GaussianWorld
TAG=$1; CK=$2; T=$3; shift 3
python /content/wmEval/front/stageB_eval.py /content/wmFix/front/config_front_r50_stream.py $CK --tests $T --out /content/jobs/stageB_eval/$TAG.json "$@"
