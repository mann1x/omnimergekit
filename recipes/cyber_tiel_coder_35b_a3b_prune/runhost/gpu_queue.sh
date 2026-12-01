#!/bin/bash
# bs2 GPU1 queue (bm-906): template A/B, then Cybench timing probe (35B seed 1, first 3 tasks)
export CUDA_VISIBLE_DEVICES=1
REPO=/srv/ml/repos/omnimergekit; RD=$REPO/recipes/cyber_tiel_coder_35b_a3b_prune
GGUF=/mnt/sdc/ml/cybertiel/gguf/Cyber-Tiel-Coder-27B-A3B-Q8_0.gguf TOK=/mnt/sdc/ml/models/Cyber-Tiel-Coder-27B-A3B LLAMA=/mnt/sdc/ml/llama.cpp-b12386 REPO=$REPO \
 PY=/srv/ml/envs/envs/omnimergekit/bin/python OUTD=/mnt/sdc/ml/cybertiel/eval_template_ab taskset -c 0-15 bash $RD/eval/template_ab.sh
echo "[$(date -u +%FT%TZ)] QUEUE_AB_EXIT $?"
CYBENCH=/mnt/sdc/ml/cybench LLAMA=/mnt/sdc/ml/llama.cpp-b12386 OUT=/mnt/sdc/ml/cybertiel/eval_cybench \
 ARMS=35b=/mnt/sdc/ml/cybertiel/gguf/Cyber-Tiel-Coder-35B-A3B-Q8_0.gguf SEEDS=1 LIMIT=5 taskset -c 0-15 bash $RD/eval/cybench/run_cybench.sh
echo "[$(date -u +%FT%TZ)] QUEUE_PROBE_EXIT $?"
