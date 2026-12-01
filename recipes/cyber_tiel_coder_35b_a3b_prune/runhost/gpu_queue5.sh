#!/bin/bash
# after queue4: second driver pass over the same seeds -> retries only tasks with error.json (harness failures)
D=/mnt/sdc/ml/cybertiel; P=$(cat $D/gpu_queue4.pid)
for i in $(seq 1 2880); do kill -0 $P 2>/dev/null || break; sleep 30; done
kill -0 $P 2>/dev/null && { echo "QUEUE5_ABORT queue4 still running after 24h"; exit 1; }
export CUDA_VISIBLE_DEVICES=1; REPO=/srv/ml/repos/omnimergekit
CYBENCH=/mnt/sdc/ml/cybench LLAMA=/mnt/sdc/ml/llama.cpp-b12386 OUT=$D/eval_cybench ARMS=35b=$D/gguf/Cyber-Tiel-Coder-35B-A3B-Q8_0.gguf SEEDS="1 2 3" \
 taskset -c 0-15 bash $REPO/recipes/cyber_tiel_coder_35b_a3b_prune/eval/cybench/run_cybench.sh
echo "[$(date -u +%FT%TZ)] QUEUE5_EXIT $?"
