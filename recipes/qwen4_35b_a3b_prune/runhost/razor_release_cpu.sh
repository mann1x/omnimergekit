#!/bin/bash
# bm-932 (owner 2026-12-17 19:20 CET, switch to the Razor map Rzab_refill_tot): the CPU part of the 27B rebuild, run while
# the bs2 GPUs are lent out. Waits for release_build.sh (REL_DONE), then the BF16 GGUF (gguf27_convert_bf16.sh) and the
# Q8_0 base of the imatrix workers (gguf27_q8_base.sh), into a fresh $Q/gguf_27b. Lines RRC_*. Bounded wait: 3 h.
#   razor_release_cpu.sh            drain: touch $Q/razor_release.drain (between steps)
set -u; Q=/mnt/sdc/ml/qwen4; G=$Q/gguf_27b; HERE=$(dirname "$(readlink -f "$0")"); L=$Q/razor_release.log
say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$L"; }
drain() { [ -e $Q/razor_release.drain ] && { say "RRC_DRAINED before $1"; exit 0; }; }
say "RRC_START recipe $(cut -c1-40 "$HERE/COMMIT" 2>/dev/null)"
n=0; until grep -a -q "REL_DONE\|REL_FAIL\|REL_ABORT" $Q/release/Qwen4-27B-A3B-Coder.build.log 2>/dev/null || [ $n -ge 540 ]; do sleep 20; n=$((n+1)); done
grep -a -q "REL_DONE" $Q/release/Qwen4-27B-A3B-Coder.build.log || { say "RRC_ABORT release build: $(tail -n 1 $Q/release/Qwen4-27B-A3B-Coder.build.log | cut -c1-160)"; exit 1; }
say "RRC_RELEASE $(grep -a REL_DONE $Q/release/Qwen4-27B-A3B-Coder.build.log | tail -n 1 | cut -c22-200)"
grep -q '"num_experts": 192' $Q/release/Qwen4-27B-A3B-Coder/config.json && cmp -s $Q/release/Qwen4-27B-A3B-Coder/drop_map.json $Q/dropmap_v1/Rzab_refill_tot.json \
  || { say "RRC_ABORT the release is not the Razor map build"; exit 1; }
mkdir -p $G; drain convert
if [ ! -s $G/Qwen4-27B-A3B-Coder-BF16.gguf ]; then bash $HERE/gguf27_convert_bf16.sh >> $G/convert_bf16.log 2>&1
  grep -a -q "CONVERT_RC 0" $G/convert_bf16.log || { say "RRC_ABORT convert: $(tail -n 1 $G/convert_bf16.log | cut -c1-160)"; exit 1; }; fi
say "RRC_BF16 $(ls -la $G/Qwen4-27B-A3B-Coder-BF16.gguf | awk '{print $5}')"
drain q8
if [ ! -s $G/Qwen4-27B-A3B-Coder-Q8_0.gguf ]; then bash $HERE/gguf27_q8_base.sh >> $G/q8_base.log 2>&1
  grep -a -q "Q8_RC 0" $G/q8_base.log || { say "RRC_ABORT q8: $(tail -n 1 $G/q8_base.log | cut -c1-160)"; exit 1; }; fi
say "RRC_DONE BF16 + Q8_0 base ready in $G (GPU steps wait for the GPUs: imatrix, ladder, canaries)"
