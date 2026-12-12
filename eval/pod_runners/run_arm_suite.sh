#!/usr/bin/env bash
# run_arm_suite.sh — ONE eval arm on ONE GPU of a pod, through the canonical eval_suite_llama.sh (omk_eval).
#
# Two arms run side by side, one per GPU (bm-905 ternary-vs-ternary, owner 2026-12-12): each gets its own
# CUDA_VISIBLE_DEVICES, server port and workspace (results / logs / stop signals never shared), and both run the
# SAME template list in the SAME order, so every bench lands on both arms at about the same time.
#
# Usage: run_arm_suite.sh <variant> <gpu> <gguf> <port> [extra eval_suite_llama.sh args...]
# Env (defaults = the bm-905 pod layout; override per pod):
#   OMK_POD_ROOT   /workspace            pod root (repo at $OMK_POD_ROOT/omnimergekit, ws at $OMK_POD_ROOT/ws_<variant>)
#   OMK_PY         /workspace/miniconda/envs/omnimergekit/bin/python
#   OMK_TOKENIZER  /workspace/tok/Qwen3.8-27B   (vendor tokenizer, same for every arm)
#   OMK_SERVER_BIN /opt/oc/opencoti            (opencoti-llamafile -> omk --backend llamafile)
#   SAMPLER / SAMPLER_PROFILE  recommended / eval/models/qwen3_6.yaml
#   TEMPLATES      csv, the bench order (default below)
#   QUANT          served-name suffix (default ptq1_0)
# Stop/pause one arm: echo stop|pause|resume > $OMK_POD_ROOT/ws_<variant>/signals/chain.signal
set -uo pipefail
VAR=${1:?variant}; GPU=${2:?gpu index}; GGUF=${3:?gguf}; PORT=${4:?port}; shift 4
R=${OMK_POD_ROOT:-/workspace}
export OMK_ROOT=$R/omnimergekit
export OMK_WS=$R/ws_$VAR
export OMK_PY=${OMK_PY:-$R/miniconda/envs/omnimergekit/bin/python}
export LM_EVAL_BIN=${LM_EVAL_BIN:-$(dirname "$OMK_PY")/lm-eval}
export OMK_TOKENIZER=${OMK_TOKENIZER:-$R/tok/Qwen3.8-27B}
PATH=$(dirname "$OMK_PY"):$PATH; export PATH
export CUDA_VISIBLE_DEVICES=$GPU
export HOME=$OMK_WS/home            # llamafile unpack dir per arm (never shared between the two servers)
export MPE_MODE=native              # MultiPL-E scored with the pod's native toolchains (no docker on a pod)
export HF_ALLOW_CODE_EVAL=1
[ -n "${HF_TOKEN:-}" ] || { [ -s /root/.cache/huggingface/token ] && HF_TOKEN=$(cat /root/.cache/huggingface/token) && export HF_TOKEN; }
mkdir -p "$OMK_WS/logs" "$OMK_WS/signals" "$HOME"
[ -e "$HOME/.cache" ] || ln -s /root/.cache "$HOME/.cache"   # HF datasets/tokens cache stays shared
T=${TEMPLATES:-ifeval_100,gsm8k_100,math500_100,humaneval_full,humanevalplus_full,gpqa_diamond_full,arc_challenge_full,multipl_e_100,lcb_medium_55_v4,aime_30,lcb_v6_77q}
exec bash "$OMK_ROOT/eval/eval_suite_llama.sh" --variant "$VAR" --gguf "$GGUF" --port "$PORT" \
  --server-bin "${OMK_SERVER_BIN:-/opt/oc/opencoti}" --quant "${QUANT:-ptq1_0}" \
  --sampler "${SAMPLER:-recommended}" --sampler-profile "${SAMPLER_PROFILE:-$OMK_ROOT/eval/models/qwen3_6.yaml}" \
  --only "$T" "$@"
