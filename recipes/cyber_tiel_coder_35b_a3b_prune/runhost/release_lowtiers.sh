#!/bin/bash
# release_lowtiers.sh -- bm-910 (owner 2026-12-08 16:57 CET: "create of cybertiel a3b coder a version lower than q4_k_m? what is at
# 12-14gb range? testing it on pandorum at 4_k_m is terrible, I need something that cache none or a small amount"): IQ4_XS, Q3_K_M,
# IQ3_M of the REPAIRED Coder (r5s50) with the release AC imatrix already in release/<N> (imatrix.dat), via scripts/quantize_gguf.py
# (reuses the release BF16 base, KLD vs BF16, template sha check). Never touches the existing Q8_0 / Q4_K_M. Waits for the GPU given
# in GPU (default 0) to have >= 60 GB free (KLD pass). Lines RL_* in $D/release_lowtiers.log.
set -u
GPU=${GPU:-0}; TIERS=${TIERS:-IQ4_XS,Q3_K_M,IQ3_M}
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU
D=/mnt/sdc/ml/cybertiel; L=$D/release_lowtiers.log; M=/mnt/sdc/ml/models; N=Cyber-Tiel-Coder-27B-A3B; RC=$D/release/$N
OMK=/srv/ml/repos/omnimergekit; export LLAMA_CPP_HOME=/mnt/sdc/ml/llama.cpp-b12386; PYO=/srv/ml/envs/envs/omnimergekit/bin/python
TPL_SHA=b725155f2fce78b339a6f0ce7ef6e9a8c34240b39f8548e51e7b53eb583dda33; ts(){ date -u +%FT%TZ; }
[ -f $RC/.repair_r5s50 ] && [ -s $RC/imatrix.dat ] && [ -s $RC/$N-BF16.gguf ] || { echo "[$(ts)] RL_ABORT release dir not the repaired build / imatrix / BF16 missing" >> $L; exit 1; }
for t in ${TIERS//,/ }; do [ -e $RC/$N-$t.gguf ] && { echo "[$(ts)] RL_ABORT $RC/$N-$t.gguf exists" >> $L; exit 1; }; done
for i in $(seq 1 240); do f=$(nvidia-smi --id=$GPU --query-gpu=memory.free --format=csv,noheader,nounits); [ "$f" -ge 60000 ] && break; sleep 60; done
[ "$f" -ge 60000 ] || { echo "[$(ts)] RL_ABORT GPU$GPU free ${f}MiB after 4h" >> $L; exit 1; }
echo "[$(ts)] RL_START tiers $TIERS gpu $GPU imatrix $(sha256sum $RC/imatrix.dat | cut -c1-16) repo $(git -C $OMK rev-parse --short HEAD)" >> $L
( cd $OMK/scripts && taskset -c 0-15 $PYO quantize_gguf.py --model $M/$N --output-dir $RC --only $TIERS \
    --no-upload --no-sanity-check --base-model-id ManniX-ITA/$N --chat-template-sha256 $TPL_SHA --ngl 99 --threads 16 ) >> $RC/quantize_gguf.lowtiers.log 2>&1 \
  || { echo "[$(ts)] RL_FAIL engine: $(grep -a -iE 'error|fail' $RC/quantize_gguf.lowtiers.log | tail -1 | cut -c1-200)" >> $L; exit 1; }
for t in ${TIERS//,/ }; do [ -s $RC/$N-$t.gguf ] || { echo "[$(ts)] RL_FAIL $t missing" >> $L; exit 1; }; done
echo "[$(ts)] RL_DONE $(cd $RC && ls -l $(for t in ${TIERS//,/ }; do echo $N-$t.gguf; done) | awk '{printf "%s=%.2fGB ", $9, $5/1e9}') | $(grep -aE 'KLD [0-9]' $RC/quantize_gguf.lowtiers.log | tr -s ' ' | tr '\n' '|')" >> $L
