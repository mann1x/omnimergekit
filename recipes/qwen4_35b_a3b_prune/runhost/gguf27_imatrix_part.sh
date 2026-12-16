#!/bin/bash
# bm-928: one part of the AtomicChat imatrix of Qwen4-27B-A3B-Coder (BF16 GGUF) on one bs2 GPU.
#   gguf27_imatrix_part.sh GPU FROM_CHUNK N_CHUNKS NAME      (N_CHUNKS -1 = to the end)
# Corpus: AtomicChat/calib-corpora builds/ornith-1.5-moe/calib_train.txt (sha256 7bdcf12b..., 4,819,828 tokens: the token
# count AtomicChat states for its own Qwen4 imatrix; Qwen4's vocabulary and chat markers are those of the Qwen3.x family).
# --parse-special, 512-token chunks. The n-gram table stays on the host. Parts are merged by gguf27_imatrix_merge.sh.
set -uo pipefail
GPU=${1:?gpu}; FROM=${2:?from chunk}; N=${3:?chunks}; NAME=${4:?part name}
Q=/mnt/sdc/ml/qwen4; G=$Q/gguf_27b; L=/mnt/sdc/ml/llama.cpp-b12386/build/bin
M=$G/Qwen4-27B-A3B-Coder-BF16.gguf; C=$Q/ac_corpus_ornith-1.5-moe/calib_train.txt; O=$G/imatrix_parts; mkdir -p $O
say() { echo "[$(date -u +%FT%TZ)] $*"; }
[ -s $M ] || { say "IMAT_FAIL $NAME no BF16"; exit 1; }
[ "$(sha256sum $C | cut -d' ' -f1)" = 7bdcf12b8bb3ea09dced71e78aa7ebd8da16f67a3ee032a02198d940fe929408 ] || { say "IMAT_FAIL $NAME corpus sha"; exit 1; }
[ -e $O/$NAME.gguf ] && { say "IMAT_SKIP $NAME exists"; exit 0; }
for _ in $(seq 1 60); do used=$(nvidia-smi -i $GPU --query-gpu=memory.used --format=csv,noheader,nounits); [ "${used:-99999}" -lt 2000 ] && break; sleep 20; done
[ "${used:-99999}" -lt 2000 ] || { say "IMAT_FAIL $NAME GPU$GPU busy ($used MiB)"; exit 1; }
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU TMPDIR=/mnt/sdc/envs/tmp XDG_CACHE_HOME=/mnt/sdc/envs/xdg_cache
say "IMAT_START $NAME gpu $GPU from $FROM chunks $N"
taskset -c $((GPU * 8))-$((GPU * 8 + 7)) $L/llama-imatrix -m $M -f $C --parse-special -c 512 -b 2048 -ngl 99 -t 8 \
  -ot "per_layer_token_embd=CPU" --from-chunk $FROM --chunks $N --output-format gguf -ofreq 200 -o $O/$NAME.part.gguf \
  > $O/$NAME.log 2>&1; rc=$?
[ $rc -eq 0 ] && [ -s $O/$NAME.part.gguf ] && mv $O/$NAME.part.gguf $O/$NAME.gguf
say "IMAT_RC $NAME $rc $(ls -la $O/$NAME.gguf 2>/dev/null | awk '{print $5}')"
