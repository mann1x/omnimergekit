#!/bin/bash
# bm-932: the HE+ (thinking) + MultiPL-E 100 canary of the Razor 27B GGUFs, one model per GPU at a time (the canary
# part of razor_release_gpu.sh, rerun after the MultiPL-E request fix). A model whose HE+ is already scored is served
# again for MultiPL-E; omk_eval's cache returns its HE+ answers without new generation. Lines RCL_*.
#   OMK=<omnimergekit tree> razor_canary_lanes.sh "GPU0_MODELS" "GPU1_MODELS"     e.g. "BF16 IQ2_XXS IQ3_M" "IQ2_M IQ4_XS"
set -u; OMK=${OMK:?tree}; Q=/mnt/sdc/ml/qwen4; G=$Q/gguf_27b; RH=$OMK/recipes/qwen4_35b_a3b_prune/runhost; C=$Q/canary_gguf_razor
L=$Q/razor_release.log; say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$L"; }
export LC=/mnt/sdc/ml/llama.cpp-b12386 REPO=/srv/ml/repos/omnimergekit PYO=/srv/ml/envs/envs/omnimergekit/bin/python \
  META=$Q/release/Qwen4-27B-A3B-Coder OUT=$C LMEVAL= XDG_CACHE_HOME=/mnt/sdc/envs/.cache TMPDIR=/mnt/sdc/envs/.tmp HF_HOME=/mnt/sdc/envs/.cache/huggingface
lane() {  # GPU PORT MODEL ...
  local g=$1 port=$2; shift 2
  for n in "$@"; do local x=""; [ "$n" = BF16 ] && x="-ot per_layer_token_embd=CPU"
    [ -e $Q/razor_release.drain ] && { say "RCL_DRAINED before $n"; return; }
    SRV_EXTRA="$x" bash $RH/gguf27_canary_gpu.sh "$n" "$G/Qwen4-27B-A3B-Coder-$n.gguf" $g $port >> $C/lane$g.log 2>&1
  done; }
say "RCL_START omk $(cat $OMK/COMMIT 2>/dev/null) gpu0: ${1:?} gpu1: ${2:?}"
# shellcheck disable=SC2086
lane 0 8360 $1 & lane 1 8361 $2 & wait
say "RCL_DONE $(grep -a 'CANG_OK\|CANG_FAIL\|CANG_ABORT\|CANG_SERVER_FAIL' $C/canary_gguf_gpu.log | tail -n 12 | cut -c22-120 | tr '\n' ';')"
