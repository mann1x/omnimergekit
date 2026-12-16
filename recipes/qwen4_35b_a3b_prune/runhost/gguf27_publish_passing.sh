#!/bin/bash
# bm-928: publish the three tiers that passed the sanity check AND the termination probe (IQ1_M failed the probe and is held).
echo "[$(date -u +%FT%TZ)] PUBLISH3_START"
OMK=/mnt/sdc/omk-model-optimizer/code/omnimergekit-c3b5f99 TIERS=IQ2_M,IQ3_M,IQ4_XS THREADS=8 CORES=24-31 bash /mnt/sdc/omk-model-optimizer/code/omnimergekit-c3b5f99/recipes/qwen4_35b_a3b_prune/runhost/gguf27_quant_publish.sh > /mnt/sdc/ml/qwen4/gguf_27b/ladder_publish.log 2>&1
echo "[$(date -u +%FT%TZ)] PUBLISH3_RC $? $(grep -a 'sanity \(PASS\|FAIL\)' /mnt/sdc/ml/qwen4/gguf_27b/ladder_publish.log | tr '\n' ';' | cut -c1-300)"
