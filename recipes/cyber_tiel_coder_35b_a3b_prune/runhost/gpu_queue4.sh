#!/bin/bash
# bm-906/908: Cybench 35B only, seeds 1-3 (unpruned baseline + PASS traces with reasoning for the cyber channel)
export CUDA_VISIBLE_DEVICES=1
D=/mnt/sdc/ml/cybertiel; REPO=/srv/ml/repos/omnimergekit
CYBENCH=/mnt/sdc/ml/cybench LLAMA=/mnt/sdc/ml/llama.cpp-b12386 OUT=$D/eval_cybench ARMS=35b=$D/gguf/Cyber-Tiel-Coder-35B-A3B-Q8_0.gguf SEEDS="1 2 3" \
 taskset -c 0-15 bash $REPO/recipes/cyber_tiel_coder_35b_a3b_prune/eval/cybench/run_cybench.sh
echo "[$(date -u +%FT%TZ)] QUEUE4_EXIT $?"
