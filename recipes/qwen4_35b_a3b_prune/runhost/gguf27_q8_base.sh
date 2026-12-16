#!/bin/bash
# bm-928: Q8_0 of the pruned Qwen4-27B (no imatrix needed for Q8_0): the low-memory base that lets 3 imatrix workers share one GPU.
G=/mnt/sdc/ml/qwen4/gguf_27b; L=/mnt/sdc/ml/llama.cpp-b12386/build/bin
echo "[$(date -u +%FT%TZ)] Q8_START"
CUDA_VISIBLE_DEVICES= nice -n 5 taskset -c 16-31 $L/llama-quantize $G/Qwen4-27B-A3B-Coder-BF16.gguf $G/Qwen4-27B-A3B-Coder-Q8_0.gguf.part Q8_0 16 > $G/q8_base.quant.log 2>&1; rc=$?
[ $rc -eq 0 ] && mv $G/Qwen4-27B-A3B-Coder-Q8_0.gguf.part $G/Qwen4-27B-A3B-Coder-Q8_0.gguf
echo "[$(date -u +%FT%TZ)] Q8_RC $rc $(ls -la $G/Qwen4-27B-A3B-Coder-Q8_0.gguf 2>/dev/null | awk '{print $5}')"
