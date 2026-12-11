#!/bin/bash
# nllp.sh EVERY TAG -- bm-918 step 0 NLL baseline of the zero-shot looped-v3.1 adapter (ckpt_200) on v6 BF16, v6's own held-out
# windows (corpus_v1 eval.roles.jsonl, 16k). GPU1 under claim 27749bb0d9b1. Resumable (skips windows already in the jsonl).
set -uo pipefail
export CUDA_VISIBLE_DEVICES=1 CUDA_HOME=/usr/local/cuda-12.8 MLX_USE_CUDA_GRAPHS=0 MLX_PTX_CACHE_DIR=/mnt/sdc/ml/bm918_loop/ptx_cache032
D=/mnt/sdc/ml/bm918_loop; cd $D/src
exec taskset -c 0-15 /srv/ml/envs/mlx032/bin/python -u $D/bm918_nll_probe.py --src $D/src \
  --model ${3:-/mnt/sdc/ml/models/Qwen3.8-27B-Omnimerge-v6} --max-len ${4:-16384} --adapter /mnt/sdc/ml/looped_v6/publish/ckpt_200.safetensors \
  --data /mnt/sdc/omk-model-optimizer/runs/v6_onpolicy/corpus_v1/eval.roles.jsonl \
  --every $1 --passes 1,2,3 --out $D/nllp_$2.jsonl --summary $D/nllp_$2.summary.json
