#!/bin/bash
# bm-928: BF16 GGUF of the pruned Qwen4-27B-A3B-Coder with omk_qad.gguf_dense (llama.cpp b12386 converter + Qwen4 staging).
Q=/mnt/sdc/ml/qwen4; G=$Q/gguf_27b; L=/mnt/sdc/ml/llama.cpp-b12386; OMK=/mnt/sdc/omk-model-optimizer/code/omk-qwen4qad
export CUDA_VISIBLE_DEVICES= TMPDIR=/mnt/sdc/envs/tmp XDG_CACHE_HOME=/mnt/sdc/envs/xdg_cache HF_HUB_OFFLINE=1 OMP_NUM_THREADS=16 PYTHONPATH=$OMK
cd $OMK
echo "[$(date -u +%FT%TZ)] CONVERT_START llama.cpp $(git -C $L log --oneline -1 | cut -c1-40)"
nice -n 10 taskset -c 16-31 /mnt/sdc/envs/omk-modelopt-q4/bin/python -W ignore -m omk_qad.gguf_dense --model $Q/release/Qwen4-27B-A3B-Coder \
  --out $G/Qwen4-27B-A3B-Coder-BF16.gguf.part --llama-cpp $L --outtype bf16; rc=$?
[ $rc -eq 0 ] && mv $G/Qwen4-27B-A3B-Coder-BF16.gguf.part $G/Qwen4-27B-A3B-Coder-BF16.gguf && mv $G/Qwen4-27B-A3B-Coder-BF16.gguf.part.convert.json $G/Qwen4-27B-A3B-Coder-BF16.gguf.convert.json
echo "[$(date -u +%FT%TZ)] CONVERT_RC $rc $(ls -la $G/Qwen4-27B-A3B-Coder-BF16.gguf 2>/dev/null | awk '{print $5}')"
