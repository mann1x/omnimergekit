#!/bin/bash
# after gpu_queue.sh (probe) exits: template A/B rerun
D=/mnt/sdc/ml/cybertiel; P=$(cat $D/gpu_queue.pid)
for i in $(seq 1 1440); do kill -0 $P 2>/dev/null || break; sleep 30; done
kill -0 $P 2>/dev/null && { echo "QUEUE2_ABORT probe still running after 12h"; exit 1; }
export CUDA_VISIBLE_DEVICES=1
REPO=/srv/ml/repos/omnimergekit
GGUF=$D/gguf/Cyber-Tiel-Coder-27B-A3B-Q8_0.gguf TOK=/mnt/sdc/ml/models/Cyber-Tiel-Coder-27B-A3B LLAMA=/mnt/sdc/ml/llama.cpp-b12386 REPO=$REPO \
 PY=/srv/ml/envs/envs/omnimergekit/bin/python OUTD=$D/eval_template_ab taskset -c 0-15 bash $REPO/recipes/cyber_tiel_coder_35b_a3b_prune/eval/template_ab.sh
echo "[$(date -u +%FT%TZ)] QUEUE2_AB_EXIT $?"
