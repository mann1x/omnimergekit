#!/bin/bash
# bm-928: start the ladder (gguf27_ladder.sh) when the merged imatrix is there. Bounded: 3 h. Stop: touch /mnt/sdc/ml/qwen4/gguf_27b/ladder.stop
G=/mnt/sdc/ml/qwen4/gguf_27b; n=0
echo "[$(date -u +%FT%TZ)] LADDER_WAIT_ARMED"
until [ -s $G/imatrix.sha256 ] || [ -e $G/ladder.stop ] || [ $n -ge 360 ]; do sleep 30; n=$((n+1)); done
[ -e $G/ladder.stop ] && { echo "[$(date -u +%FT%TZ)] LADDER_WAIT_STOPPED"; exit 0; }
[ -s $G/imatrix.sha256 ] || { echo "[$(date -u +%FT%TZ)] LADDER_HOLD no merged imatrix after 3 h; nothing built"; exit 1; }
OMK=/mnt/sdc/omk-model-optimizer/code/omnimergekit-c3b5f99 bash /mnt/sdc/omk-model-optimizer/code/omnimergekit-c3b5f99/recipes/qwen4_35b_a3b_prune/runhost/gguf27_ladder.sh
