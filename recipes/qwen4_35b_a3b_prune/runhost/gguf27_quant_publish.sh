#!/bin/bash
# bm-928 / bm-933: the imatrix quants of Qwen4-27B-A3B-Coder (owner 2026-12-16: one per bit class, evenly spaced in file
# size; "we ship 3 tiers for now") and their upload, through the canonical scripts/quantize_gguf.py.
#   OMK=<omnimergekit tree> [PROTECT=1|0] [TIERS=IQ2_M,IQ3_M,IQ4_XS] gguf27_quant_publish.sh [quantize_gguf.py flags, e.g. --no-upload]
# Inputs in $G: Qwen4-27B-A3B-Coder-BF16.gguf (omk_qad.gguf_dense) and imatrix.dat (gguf27_imatrix_merge.sh).
# Per-tensor rules, all tiers:
#   hc_=q8_0       the stream-mixing projections (hc_*, output_hc_*, nextn.hc_head_*): llama-quantize has no Qwen4 policy and
#                  would give them the tier type down to 1 bit; output_hc_* have no imatrix entry at all.
#   blk.40.=q4_k   the draft (MTP) block: the imatrix never covers it (it does not run during calibration).
# PROTECT=1 (default; owner 2026-12-17 "republish the ggufs with protected recipe", bm-931/bm-933): every always-on tensor
# high, only the routed experts take the tier type. llama-quantize's own mixes put attention, the SSM mixer, the shared
# experts and token_embd at the tier's low type (IQ2_M: IQ2_S / IQ3_S); those run on every token, the routed experts on
# 8 of 192. Measured on IQ2_M, 32 eval windows: klk 0.306 -> 0.131, HumanEval+ 78.0 -> 84.8 % (thinking 84.1 -> 92.1 %)
# for +0.79 GB. First match wins, so the draft block keeps blk.40.=q4_k.
#   attn_=q6_k  shexp=q8_0  ssm_=q6_k  ple_=q6_k  ^token_embd=q6_k
# PROTECT=0 reproduces the first release (Hub revision ab06f687, 2026-12-16).
# The n-gram table (128 columns) cannot take a K or IQ type; llama-quantize falls back to 4-bit for it at every tier here.
# CPU only: both GPUs are training. Sentinels Q27_START / Q27_RC <rc>.
set -uo pipefail
OMK=${OMK:?path of the omnimergekit tree}
G=/mnt/sdc/ml/qwen4/gguf_27b; PY=/srv/ml/envs/envs/omnimergekit/bin/python3.11
TIERS=${TIERS:-IQ2_M,IQ3_M,IQ4_XS}; THREADS=${THREADS:-24}; CORES=${CORES:-8-31}; PROTECT=${PROTECT:-1}
HIGH=(); [ "$PROTECT" = 1 ] && HIGH=(--tensor-type attn_=q6_k --tensor-type shexp=q8_0 --tensor-type ssm_=q6_k --tensor-type ple_=q6_k --tensor-type '^token_embd=q6_k')
export LLAMA_CPP_HOME=/mnt/sdc/ml/llama.cpp-b12386 CUDA_VISIBLE_DEVICES= OMK_NO_README=1
export TMPDIR=/mnt/sdc/envs/tmp XDG_CACHE_HOME=/mnt/sdc/envs/xdg_cache
say() { echo "[$(date -u +%FT%TZ)] $*"; }
[ -s $G/Qwen4-27B-A3B-Coder-BF16.gguf ] && [ -s $G/imatrix.dat ] || { say "Q27_RC 1 missing BF16 or imatrix.dat"; exit 1; }
say "Q27_START tiers $TIERS protect $PROTECT threads $THREADS cores $CORES omk $(cat $OMK/COMMIT 2> /dev/null) imatrix $(sha256sum $G/imatrix.dat | cut -c1-16)"
nice -n 5 taskset -c $CORES $PY $OMK/scripts/quantize_gguf.py \
  --model /mnt/sdc/ml/qwen4/release/Qwen4-27B-A3B-Coder --base-model-id ManniX-ITA/Qwen4-27B-A3B-Coder \
  --repo ManniX-ITA/Qwen4-27B-A3B-Coder-GGUF --output-dir $G --base-precision bf16 --only "$TIERS" \
  --tensor-type hc_=q8_0 --tensor-type 'blk.40.=q4_k' "${HIGH[@]}" --no-base-upload --keep-local --no-kld --threads $THREADS "$@"
rc=$?
say "Q27_RC $rc $(ls -la $G/Qwen4-27B-A3B-Coder-IQ*.gguf 2> /dev/null | awk '{print $5}' | tr '\n' ' ')"
exit $rc
