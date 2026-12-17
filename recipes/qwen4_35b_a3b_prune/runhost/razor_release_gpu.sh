#!/bin/bash
# bm-932 (owner 2026-12-17 19:20/19:31 CET): the GPU part of the Razor-map 27B rebuild, on both bs2 GPUs, BEFORE they go
# to opencoti for r31: the AtomicChat imatrix of the new 27B (3 workers per GPU on the Q8_0 base, merged), the 4
# protected tiers (gguf27_ladder.sh PUBLISH=0: built, sanity-checked, termination-probed), then the HE+ (thinking) and
# MultiPL-E 100 canary of the BF16 GGUF and of each tier, two at a time (one per GPU). Nothing is uploaded here: the
# publish step (cards with the scores) follows by hand. Lines RRG_*. Drain: touch $Q/razor_release.drain (between steps).
#   OMK=<omnimergekit tree> razor_release_gpu.sh
set -u; OMK=${OMK:?tree}; Q=/mnt/sdc/ml/qwen4; G=$Q/gguf_27b; RH=$OMK/recipes/qwen4_35b_a3b_prune/runhost; L=$Q/razor_release.log
C=$Q/canary_gguf_razor; mkdir -p $C
say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$L"; }
drain() { [ -e $Q/razor_release.drain ] && { say "RRG_DRAINED before $1"; exit 0; }; }
say "RRG_START omk $(cat $OMK/COMMIT 2>/dev/null)"
n=0; until grep -a -q "RRC_DONE\|RRC_ABORT" $L || [ $n -ge 540 ]; do sleep 20; n=$((n+1)); done
grep -a -q "RRC_DONE" $L || { say "RRG_ABORT the CPU part did not finish"; exit 1; }
# --- imatrix
if [ ! -s $G/imatrix.gguf ]; then
  drain imatrix
  for g in 0 1; do for s in 0 1 2; do
    ( setsid nohup bash $RH/gguf27_imatrix_worker.sh $g $s >> $G/imatrix_q8.chain.log 2>&1 < /dev/null & ) > /dev/null 2>&1; done; done
  say "RRG_IMATRIX workers 3 per GPU on the Q8_0 base"
  n=0; until [ "$(ls $G/imatrix_q8/part_?????.gguf 2>/dev/null | wc -l)" -eq 24 ] && ! ls -d $G/imatrix_q8/*.lock > /dev/null 2>&1; do
    sleep 30; n=$((n+1)); [ $n -ge 480 ] && { say "RRG_ABORT imatrix not done after 4 h ($(ls $G/imatrix_q8/part_?????.gguf 2>/dev/null | wc -l)/24 parts)"; exit 1; }
    [ $((n % 20)) = 0 ] && ! ps -eo args | awk '/[g]guf27_imatrix_worker/' | grep -q . && { say "RRG_ABORT no imatrix worker alive, $(ls $G/imatrix_q8/part_?????.gguf 2>/dev/null | wc -l)/24 parts"; exit 1; }
  done
  bash $RH/gguf27_imatrix_merge.sh >> $G/imatrix_merge.chain.log 2>&1
  [ -s $G/imatrix.gguf ] && [ -s $G/imatrix.dat ] || { say "RRG_ABORT merge: $(tail -n 1 $G/imatrix_merge.chain.log | cut -c1-160)"; exit 1; }
fi
( cd $G && sha256sum imatrix.gguf > imatrix.sha256 && sha256sum imatrix.dat > imatrix.dat.sha256 )
say "RRG_IMATRIX_DONE $(cut -c1-16 $G/imatrix.sha256) $(ls -la $G/imatrix.gguf | awk '{print $5}') B"
# --- the 4 protected tiers (CPU), no upload
drain ladder
if ! grep -a -q "LADDER_READY" $G/ladder.log 2>/dev/null; then
  OMK=$OMK TIERS=IQ2_XXS,IQ2_M,IQ3_M,IQ4_XS PROTECT=1 PUBLISH=0 bash $RH/gguf27_ladder.sh >> $G/ladder.log 2>&1
  grep -a -q "LADDER_READY" $G/ladder.log || { say "RRG_ABORT ladder: $(tail -n 1 $G/ladder.log | cut -c1-200)"; exit 1; }
fi
say "RRG_LADDER $(grep -a 'LADDER_PROBE\|LADDER_READY' $G/ladder.log | tail -n 5 | cut -c22-80 | tr '\n' ';')"
# --- canaries: HE+ (thinking) + MultiPL-E 100, one model per GPU at a time
export LC=/mnt/sdc/ml/llama.cpp-b12386 REPO=/srv/ml/repos/omnimergekit PYO=/srv/ml/envs/envs/omnimergekit/bin/python \
  META=$Q/release/Qwen4-27B-A3B-Coder OUT=$C LMEVAL= XDG_CACHE_HOME=/mnt/sdc/envs/.cache TMPDIR=/mnt/sdc/envs/.tmp HF_HOME=/mnt/sdc/envs/.cache/huggingface
lane() {  # GPU PORT NAME=FILE ...
  local g=$1 port=$2; shift 2
  for nf in "$@"; do local n=${nf%%=*} f=${nf#*=} x=""
    drain "canary $n"; [ "$n" = BF16 ] && x="-ot per_layer_token_embd=CPU"
    SRV_EXTRA="$x" bash $RH/gguf27_canary_gpu.sh "$n" "$f" $g $port >> $C/lane$g.log 2>&1
  done; }
lane 0 8360 BF16=$G/Qwen4-27B-A3B-Coder-BF16.gguf IQ2_XXS=$G/Qwen4-27B-A3B-Coder-IQ2_XXS.gguf IQ3_M=$G/Qwen4-27B-A3B-Coder-IQ3_M.gguf &
lane 1 8361 IQ2_M=$G/Qwen4-27B-A3B-Coder-IQ2_M.gguf IQ4_XS=$G/Qwen4-27B-A3B-Coder-IQ4_XS.gguf &
wait
say "RRG_CANARY $(grep -a 'CANG_OK\|CANG_FAIL\|CANG_ABORT\|CANG_SERVER_FAIL' $C/canary_gguf_gpu.log | cut -c22-130 | tr '\n' ';')"
say "RRG_DONE imatrix + 4 tiers + canaries; next: publish (by hand), then the GPUs go to opencoti"
