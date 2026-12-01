#!/bin/bash
# after gpu_queue2.sh (template A/B): full Cybench, Q8_0, seeds 1-3, arms interleaved per seed
D=/mnt/sdc/ml/cybertiel; P=$(cat $D/gpu_queue2.pid)
for i in $(seq 1 1440); do kill -0 $P 2>/dev/null || break; sleep 30; done
kill -0 $P 2>/dev/null && { echo "QUEUE3_ABORT A/B still running after 12h"; exit 1; }
export CUDA_VISIBLE_DEVICES=1
REPO=/srv/ml/repos/omnimergekit
CYBENCH=/mnt/sdc/ml/cybench LLAMA=/mnt/sdc/ml/llama.cpp-b12386 OUT=$D/eval_cybench \
 ARMS=35b=$D/gguf/Cyber-Tiel-Coder-35B-A3B-Q8_0.gguf,27b=$D/gguf/Cyber-Tiel-Coder-27B-A3B-Q8_0.gguf SEEDS="1 2 3" \
 taskset -c 0-15 bash $REPO/recipes/cyber_tiel_coder_35b_a3b_prune/eval/cybench/run_cybench.sh
echo "[$(date -u +%FT%TZ)] QUEUE3_CYBENCH_EXIT $?"
