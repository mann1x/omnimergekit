#!/bin/bash
# release_repair_nm.sh -- bm-911: rebuild the Cyber-Tiel-Neuromancer-27B-A3B release from the REPAIRED weights (escape repair round 5,
# dpo_r5/step00025; gates 1-3 passed, gate 4 = owner test of pandorum tag q4_k_m-r525, owner 2026-12-08 07:02 CET "neuromancer is fine
# proceed with the quantizations"). Same recipe as release_quant.sh steps 2-3 / release_repair.sh:
# (0) merge_lora_safetensors.py: published weights models/<N> + adapter -> models/<N>-r5s25; then models/<N> -> <N>.v1_prerepair (weights
#     KEPT, deleting them needs the owner's OK; they are on HF), models/<N>-r5s25 -> models/<N> + .repair_r5s25 provenance;
#     release/<N> -> release/<N>.v1_prerepair.
# (1) quantize_gguf.py --only Q8_0 --no-imatrix: BF16 base convert (MTP verify, EOG) + Q8_0 + KLD.
# (2) imatrix = the RELEASE Neuromancer imatrix (Cyber-Tiel 35B imatrix sliced to nm-rwA's kept experts; weight-independent, the exact
#     file the gates used, sha 0ba0533d6bc1) copied from release/<N>.v1_prerepair.
# (3) quantize_gguf.py --only Q4_K_M with that imatrix. bs2 GPU1. Drainable (ops_chains.txt). Lines RN_*.
set -u
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
D=/mnt/sdc/ml/cybertiel; L=$D/release_repair_nm.log; M=/mnt/sdc/ml/models; N=Cyber-Tiel-Neuromancer-27B-A3B
RD=/srv/ml/repos/omnimergekit/recipes/cyber_tiel_coder_35b_a3b_prune; OMK=/srv/ml/repos/omnimergekit
export LLAMA_CPP_HOME=/mnt/sdc/ml/llama.cpp-b12386; PYO=/srv/ml/envs/envs/omnimergekit/bin/python
TPL_SHA=b725155f2fce78b339a6f0ce7ef6e9a8c34240b39f8548e51e7b53eb583dda33
ADP=/mnt/sdc/omk-model-optimizer/runs/ct_escape/neuromancer/dpo_r5/step00025; MERGE=/mnt/sdc/omk-model-optimizer/runs/ct_escape/code/merge_lora_safetensors.py
IM_SHA=0ba0533d6bc1; ts(){ date -u +%FT%TZ; }
echo $$ > $D/release_repair_nm.pid
grep -q "^$D/release_repair_nm.pid|" $D/ops_chains.txt || echo "$D/release_repair_nm.pid|bash $RD/runhost/release_repair_nm.sh|$L" >> $D/ops_chains.txt
echo "[$(ts)] RN_START repo $(git -C $OMK rev-parse --short HEAD)" >> $L
ASHA=$(sha256sum $ADP/adapter_model.safetensors | cut -c1-16)
# 0 merge + folders
if [ ! -f $M/$N/.repair_r5s25 ]; then
  if [ ! -d $M/$N-r5s25 ]; then
    [ -f $M/$N/.repair_r5s50 ] && { echo "[$(ts)] RN_ABORT unexpected marker" >> $L; exit 1; }
    taskset -c 0-15 $PYO $MERGE --base $M/$N --adapter $ADP --out $M/$N-r5s25.partial > $D/release_repair_nm.merge.log 2>&1 \
      && grep -aq MERGE_OK $D/release_repair_nm.merge.log && mv $M/$N-r5s25.partial $M/$N-r5s25 \
      || { echo "[$(ts)] RN_FAIL merge: $(tail -1 $D/release_repair_nm.merge.log)" >> $L; exit 1; }
    echo "[$(ts)] RN_MERGED $(grep -a MERGE_OK $D/release_repair_nm.merge.log | cut -c1-200)" >> $L; fi
  [ -e $M/$N.v1_prerepair ] && { echo "[$(ts)] RN_ABORT $M/$N.v1_prerepair exists" >> $L; exit 1; }
  mv $M/$N $M/$N.v1_prerepair && mv $M/$N-r5s25 $M/$N || { echo "[$(ts)] RN_FAIL rename models" >> $L; exit 1; }
  echo "{\"repair\": \"bm-911 escape repair round 5, dpo_r5/step00025\", \"adapter_sha\": \"$ASHA\", \"merged\": \"merge_lora_safetensors.py\", \"gates\": \"1-3 passed 2026-12-07, gate 4 owner OK 2026-12-08\"}" > $M/$N/.repair_r5s25
  echo "[$(ts)] RN_RENAMED models $N -> $N.v1_prerepair, $N-r5s25 -> $N" >> $L; fi
RN=$D/release/$N
if [ -d $RN ] && [ ! -f $RN/.repair_r5s25 ]; then
  [ -e $RN.v1_prerepair ] && { echo "[$(ts)] RN_ABORT $RN.v1_prerepair exists" >> $L; exit 1; }
  mv $RN $RN.v1_prerepair && echo "[$(ts)] RN_RENAMED release/$N -> $N.v1_prerepair" >> $L; fi
mkdir -p $RN; touch $RN/.repair_r5s25
[ -s $RN/imatrix.dat ] || { cp $RN.v1_prerepair/imatrix.dat $RN.v1_prerepair/imatrix.cybertiel_sliced_nm_rwA.gguf $RN.v1_prerepair/imatrix_slice.log $RN/ \
  || { echo "[$(ts)] RN_FAIL imatrix copy" >> $L; exit 1; }; }
[ "$(sha256sum $RN/imatrix.dat | cut -c1-12)" = "$IM_SHA" ] || { echo "[$(ts)] RN_ABORT imatrix sha" >> $L; exit 1; }
gpu_ok(){ local f; f=$(nvidia-smi --id=1 --query-gpu=memory.free --format=csv,noheader,nounits); [ "$f" -ge 80000 ] || { echo "[$(ts)] RN_ABORT GPU1 free ${f}MiB < 80000" >> $L; exit 3; }; }
engine(){  # $1 tiers $2 extra
  gpu_ok
  ( cd $OMK/scripts && taskset -c 0-15 $PYO quantize_gguf.py --model $M/$N --output-dir $RN --only $1 $2 \
      --no-upload --no-sanity-check --base-model-id ManniX-ITA/$N --chat-template-sha256 $TPL_SHA --ngl 99 --threads 16 ) >> $RN/quantize_gguf.log 2>&1 \
    || { echo "[$(ts)] RN_FAIL engine $1: $(grep -a -iE 'error|fail' $RN/quantize_gguf.log | tail -1 | cut -c1-200)" >> $L; exit 1; }
}
# 1 base + Q8_0 (the imatrix.dat is staged, Q8_0 ignores it; --no-imatrix keeps the run identical to the Coder's)
[ -s $RN/$N-Q8_0.gguf ] || { engine Q8_0 --no-imatrix; [ -s $RN/$N-Q8_0.gguf ] && [ -s $RN/$N-BF16.gguf ] || { echo "[$(ts)] RN_FAIL Q8_0/base missing" >> $L; exit 1; }; }
echo "[$(ts)] RN_BASE_Q8 $(cd $RN && ls -l $N-BF16.gguf $N-Q8_0.gguf | awk '{printf "%s=%.1fG ", $9, $5/2^30}')" >> $L
# 3 Q4_K_M with the release imatrix
[ -s $RN/$N-Q4_K_M.gguf ] || engine Q4_K_M ""
[ -s $RN/$N-Q4_K_M.gguf ] || { echo "[$(ts)] RN_FAIL Q4_K_M missing" >> $L; exit 1; }
echo "[$(ts)] RN_QUANTS $(cd $RN && ls -l $N-*.gguf | awk '{printf "%s=%.1fG ", $9, $5/2^30}') | $(grep -aE 'KLD [0-9]' $RN/quantize_gguf.log | tr -s ' ' | tr '\n' '|')" >> $L
for f in $N-BF16.gguf $N-Q8_0.gguf $N-Q4_K_M.gguf; do sha256sum $RN/$f | sed "s#  .*/#  #" > $RN/$f.sha256; done
echo "[$(ts)] RN_SHA $(cat $RN/*.sha256 | cut -c1-12 | tr '\n' ' ')" >> $L
echo "[$(ts)] RN_DONE" >> $L
