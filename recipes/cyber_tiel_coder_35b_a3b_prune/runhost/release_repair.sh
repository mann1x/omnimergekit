#!/bin/bash
# release_repair.sh -- bm-910: rebuild the Cyber-Tiel-Coder-27B-A3B release from the REPAIRED weights (escape repair round 5,
# dpo_r5/step00050 merged with merge_lora_safetensors.py; all 4 plan gates passed, owner 2026-12-06 20:38 CET "Ok for cybertiel
# gate 4"). Same recipe as release_quant.sh steps 4-5: AtomicChat ornith-1.5-moe corpus imatrix (llama-imatrix --parse-special,
# all chunks) computed on the NEW BF16, quants via scripts/quantize_gguf.py (Q8_0, Q4_K_M, KLD vs BF16, template sha check).
# Order: (0) folders: models/<N> (old metadata only, weights deleted with owner OK 20:50 CET) -> <N>.v1_prerepair_meta,
#   models/<N>-r5s50 -> models/<N> + .repair_r5s50 provenance; release/<N> -> release/<N>.v1_prerepair (old imatrix/KLD kept)
# (1) engine --only Q8_0 --no-imatrix: BF16 base convert (MTP verify, EOG) + Q8_0 (Q8_0 ignores the imatrix) + KLD
# (2) imatrix on the new BF16 base (resumable via --save-frequency copies)  (3) engine --only Q4_K_M with the pre-staged imatrix.
# bs2 GPU1. Drainable (ops_chains.txt). Lines RR_*.
set -u
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
D=/mnt/sdc/ml/cybertiel; L=$D/release_repair.log; M=/mnt/sdc/ml/models; N=Cyber-Tiel-Coder-27B-A3B
RD=/srv/ml/repos/omnimergekit/recipes/cyber_tiel_coder_35b_a3b_prune; OMK=/srv/ml/repos/omnimergekit
export LLAMA_CPP_HOME=/mnt/sdc/ml/llama.cpp-b12386; PYO=/srv/ml/envs/envs/omnimergekit/bin/python
TPL_SHA=b725155f2fce78b339a6f0ce7ef6e9a8c34240b39f8548e51e7b53eb583dda33
AC=$D/imatrix/ac_ornith-1.5-moe; AC_SHA=7bdcf12b8bb3ea09dced71e78aa7ebd8da16f67a3ee032a02198d940fe929408
ADAPTER_SHA=ab52fbe34d69317a; ts(){ date -u +%FT%TZ; }
echo $$ > $D/release_repair.pid
grep -q "^$D/release_repair.pid|" $D/ops_chains.txt || echo "$D/release_repair.pid|bash $RD/runhost/release_repair.sh|$L" >> $D/ops_chains.txt
echo "[$(ts)] RR_START repo $(git -C $OMK rev-parse --short HEAD)" >> $L
# 0 folders
if [ -d $M/$N-r5s50 ]; then
  ls $M/$N/*.safetensors >/dev/null 2>&1 && { echo "[$(ts)] RR_ABORT $M/$N still has weights" >> $L; exit 1; }
  [ -e $M/$N.v1_prerepair_meta ] && { echo "[$(ts)] RR_ABORT $M/$N.v1_prerepair_meta exists" >> $L; exit 1; }
  mv $M/$N $M/$N.v1_prerepair_meta && mv $M/$N-r5s50 $M/$N || { echo "[$(ts)] RR_FAIL rename models" >> $L; exit 1; }
  echo "{\"repair\": \"bm-910 escape repair round 5, dpo_r5/step00050\", \"adapter_sha\": \"$ADAPTER_SHA\", \"merged\": \"merge_lora_safetensors.py, 250 tensors, scale 2.0\", \"gates\": \"1-4 passed 2026-12-06\"}" > $M/$N/.repair_r5s50
  echo "[$(ts)] RR_RENAMED models $N-r5s50 -> $N" >> $L; fi
[ -f $M/$N/.repair_r5s50 ] || { echo "[$(ts)] RR_ABORT $M/$N is not the repaired build" >> $L; exit 1; }
RC=$D/release/$N
if [ -d $RC ] && [ ! -f $RC/.repair_r5s50 ]; then
  [ -e $RC.v1_prerepair ] && { echo "[$(ts)] RR_ABORT $RC.v1_prerepair exists" >> $L; exit 1; }
  mv $RC $RC.v1_prerepair && echo "[$(ts)] RR_RENAMED release/$N -> $N.v1_prerepair" >> $L; fi
mkdir -p $RC; touch $RC/.repair_r5s50
[ "$(sha256sum $AC/calib_train.txt | cut -d' ' -f1)" = "$AC_SHA" ] || { echo "[$(ts)] RR_ABORT AC corpus sha" >> $L; exit 1; }
gpu_ok(){ local f; f=$(nvidia-smi --id=1 --query-gpu=memory.free --format=csv,noheader,nounits); [ "$f" -ge 80000 ] || { echo "[$(ts)] RR_ABORT GPU1 free ${f}MiB < 80000" >> $L; exit 3; }; }
engine(){  # $1 tiers $2 extra
  gpu_ok
  ( cd $OMK/scripts && taskset -c 0-15 $PYO quantize_gguf.py --model $M/$N --output-dir $RC --only $1 $2 \
      --no-upload --no-sanity-check --base-model-id ManniX-ITA/$N --chat-template-sha256 $TPL_SHA --ngl 99 --threads 16 ) >> $RC/quantize_gguf.log 2>&1 \
    || { echo "[$(ts)] RR_FAIL engine $1: $(grep -a -iE 'error|fail' $RC/quantize_gguf.log | tail -1 | cut -c1-200)" >> $L; exit 1; }
}
# 1 base + Q8_0
[ -s $RC/$N-Q8_0.gguf ] || { engine Q8_0 --no-imatrix; [ -s $RC/$N-Q8_0.gguf ] && [ -s $RC/$N-BF16.gguf ] || { echo "[$(ts)] RR_FAIL Q8_0/base missing" >> $L; exit 1; }; }
echo "[$(ts)] RR_BASE_Q8 $(cd $RC && ls -l $N-BF16.gguf $N-Q8_0.gguf | awk '{printf "%s=%.1fG ", $9, $5/2^30}')" >> $L
# 2 imatrix on the repaired BF16
IM=$RC/imatrix.ac_ornith-1.5-moe.gguf
if [ ! -s $RC/imatrix.dat ]; then gpu_ok
  last=$(ls $IM.at_* 2>/dev/null | sed 's/.*\.at_//' | sort -n | tail -1)
  RES=(); [ -n "$last" ] && RES=(--in-file $IM.at_$last --chunk $last) && echo "[$(ts)] RR_IMATRIX_RESUME from chunk $last" >> $L
  echo "[$(ts)] RR_IMATRIX_START" >> $L
  taskset -c 0-15 $LLAMA_CPP_HOME/build/bin/llama-imatrix -m $RC/$N-BF16.gguf -f $AC/calib_train.txt -o $IM -ngl 99 --chunks -1 \
    --parse-special --save-frequency 500 "${RES[@]}" > $RC/imatrix.log 2>&1 || { echo "[$(ts)] RR_FAIL imatrix rc=$? (resume = rerun)" >> $L; exit 1; }
  [ -s $IM ] || { echo "[$(ts)] RR_FAIL imatrix empty" >> $L; exit 1; }
  cp $IM $RC/imatrix.dat; echo "[$(ts)] RR_IMATRIX sha $(sha256sum $IM | cut -c1-16)" >> $L; fi
# 3 Q4_K_M with the new imatrix
[ -s $RC/$N-Q4_K_M.gguf ] || engine Q4_K_M ""
[ -s $RC/$N-Q4_K_M.gguf ] || { echo "[$(ts)] RR_FAIL Q4_K_M missing" >> $L; exit 1; }
echo "[$(ts)] RR_QUANTS $(cd $RC && ls -l $N-*.gguf | awk '{printf "%s=%.1fG ", $9, $5/2^30}') | $(grep -aE 'KLD [0-9]' $RC/quantize_gguf.log | tr -s ' ' | tr '\n' '|')" >> $L
echo "[$(ts)] RR_DONE" >> $L
