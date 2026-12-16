#!/bin/bash
# bm-928: the four plain imatrix quants of Qwen4-27B-A3B-Coder (owner 2026-12-16: one per 1/2/3/4-bit class, evenly spaced
# in file size, simple quantizations) and their upload, through the canonical scripts/quantize_gguf.py.
#   OMK=<omnimergekit tree> gguf27_quant_publish.sh [extra quantize_gguf.py flags, e.g. --no-upload]
# Inputs in $G: Qwen4-27B-A3B-Coder-BF16.gguf (omk_qad.gguf_dense) and imatrix.dat (gguf27_imatrix_merge.sh).
# Per-tensor rules, all tiers:
#   hc_=q8_0       the stream-mixing projections (hc_*, output_hc_*, nextn.hc_head_*): llama-quantize has no Qwen4 policy and
#                  would give them the tier type down to 1 bit; output_hc_* have no imatrix entry at all.
#   blk.40.=q4_k   the draft (MTP) block: the imatrix never covers it (it does not run during calibration).
# The n-gram table (128 columns) cannot take a K or IQ type; llama-quantize falls back to 4-bit for it at every tier here.
# CPU only: both GPUs are training. Sentinels Q27_START / Q27_RC <rc>.
set -uo pipefail
OMK=${OMK:?path of the omnimergekit tree}
G=/mnt/sdc/ml/qwen4/gguf_27b; PY=/srv/ml/envs/envs/omnimergekit/bin/python3.11
TIERS=${TIERS:-IQ1_M,IQ2_M,IQ3_M,IQ4_XS}; THREADS=${THREADS:-24}; CORES=${CORES:-8-31}
export LLAMA_CPP_HOME=/mnt/sdc/ml/llama.cpp-b12386 CUDA_VISIBLE_DEVICES= OMK_NO_README=1
export TMPDIR=/mnt/sdc/envs/tmp XDG_CACHE_HOME=/mnt/sdc/envs/xdg_cache
say() { echo "[$(date -u +%FT%TZ)] $*"; }
[ -s $G/Qwen4-27B-A3B-Coder-BF16.gguf ] && [ -s $G/imatrix.dat ] || { say "Q27_RC 1 missing BF16 or imatrix.dat"; exit 1; }
say "Q27_START tiers $TIERS threads $THREADS cores $CORES omk $(cat $OMK/COMMIT 2> /dev/null) imatrix $(sha256sum $G/imatrix.dat | cut -c1-16)"
nice -n 5 taskset -c $CORES $PY $OMK/scripts/quantize_gguf.py \
  --model /mnt/sdc/ml/qwen4/release/Qwen4-27B-A3B-Coder --base-model-id ManniX-ITA/Qwen4-27B-A3B-Coder \
  --repo ManniX-ITA/Qwen4-27B-A3B-Coder-GGUF --output-dir $G --base-precision bf16 --only "$TIERS" \
  --tensor-type hc_=q8_0 --tensor-type 'blk.40.=q4_k' --no-base-upload --keep-local --no-kld --threads $THREADS "$@"
rc=$?
say "Q27_RC $rc $(ls -la $G/Qwen4-27B-A3B-Coder-IQ*.gguf 2> /dev/null | awk '{print $5}' | tr '\n' ' ')"
exit $rc
