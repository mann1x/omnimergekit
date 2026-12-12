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
#   OMK_SERVER_BIN /opt/oc/opencoti            the opencoti-llamafile binary
#   OMK_SUITE_BACKEND llama|llamafile          llama (default) = the plain omk `llama` backend, exactly what the
#                  published Qwen3.8 v6 cohort ran (reasoning OFF on code benches, deepseek + budget on the rest),
#                  served by the opencoti binary through a `llama-server` shim in $OMK_POD_ROOT/ocbin.
#                  llamafile = omk --backend llamafile (thinking ON for code benches too; the template stop strings
#                  `\ndef` / closing fence then fire inside the reasoning and cut every HumanEval answer, pod 65458383).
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
# Reasoning effort (owner 2026-12-12): the Qwen3.8 GGUF chat template (vendor, inherited by v6) defaults
# reasoning_effort to xhigh and then injects "Reasoning effort is set to xhigh. Please think carefully..." into the
# system turn whenever thinking is on. xollama's qwen3.8 renderer uses medium (no line). v6 thinks ~1.7x longer per
# request under the xhigh line, Bonsai 2.5 does not. Served as a server default through opencoti's env
# LLAMA_ARG_CHAT_TEMPLATE_KWARGS; reasoning-off benches (code) render no effort line either way.
# OMK_REASONING_EFFORT=xhigh|medium|low, or "template" to leave the GGUF default untouched.
OMK_REASONING_EFFORT=${OMK_REASONING_EFFORT:-medium}
if [ "$OMK_REASONING_EFFORT" != template ]; then
  export LLAMA_ARG_CHAT_TEMPLATE_KWARGS="{\"reasoning_effort\":\"$OMK_REASONING_EFFORT\"}"
fi
echo "run_arm_suite: reasoning_effort=$OMK_REASONING_EFFORT LLAMA_ARG_CHAT_TEMPLATE_KWARGS=${LLAMA_ARG_CHAT_TEMPLATE_KWARGS:-<unset>}"
# Answer-only stops (owner 2026-12-12): needs the `answer-stop` lm-eval patch (pod_eval_bootstrap --patches
# ...,answer-stop). Refuse to run without it: a silent fallback would put the stops back inside the thinking.
export OMK_ANSWER_ONLY_STOP=${OMK_ANSWER_ONLY_STOP:-1}
if [ "$OMK_ANSWER_ONLY_STOP" = 1 ]; then
  "$OMK_PY" -c 'import inspect,lm_eval.models.api_models as m,lm_eval.models.openai_completions as o; assert "_omk_cut_answers" in inspect.getsource(m) and "OMK_ANSWER_ONLY_STOP" in inspect.getsource(o)' \
    || { echo "ERR: OMK_ANSWER_ONLY_STOP=1 but the answer-stop lm-eval patch is not installed in $OMK_PY" >&2; exit 3; }
fi
[ -n "${HF_TOKEN:-}" ] || { [ -s /root/.cache/huggingface/token ] && HF_TOKEN=$(cat /root/.cache/huggingface/token) && export HF_TOKEN; }
mkdir -p "$OMK_WS/logs" "$OMK_WS/signals" "$HOME"
[ -e "$HOME/.cache" ] || ln -s /root/.cache "$HOME/.cache"   # HF datasets/tokens cache stays shared
SB=${OMK_SERVER_BIN:-/opt/oc/opencoti}
BACKEND_ARGS=()
if [ "${OMK_SUITE_BACKEND:-llama}" = llamafile ]; then
  BACKEND_ARGS=(--server-bin "$SB")
else
  export LLAMA_BIN=$R/ocbin
  mkdir -p "$LLAMA_BIN"
  printf '#!/bin/sh\n# omk llama-backend shim (run_arm_suite.sh): opencoti-llamafile needs --server first\nexec /bin/sh %s --server "$@"\n' "$SB" > "$LLAMA_BIN/llama-server"
  chmod +x "$LLAMA_BIN/llama-server"
fi
# multipl_e_100 FIRST: its per-language scores (published v6 Q6_K: rs 0.85 / java 0.90 / js 0.93) are the earliest
# check that the code-bench path is sound; humaneval_full_think = the v6 card's "HumanEval (thinking)" row (owner 12-12).
T=${TEMPLATES:-multipl_e_100,ifeval_100,gsm8k_100,math500_100,humaneval_full,humaneval_full_think,humanevalplus_full,gpqa_diamond_full,arc_challenge_full,lcb_medium_55_v4,aime_30,lcb_v6_77q}
exec bash "$OMK_ROOT/eval/eval_suite_llama.sh" --variant "$VAR" --gguf "$GGUF" --port "$PORT" \
  "${BACKEND_ARGS[@]}" --quant "${QUANT:-ptq1_0}" \
  --sampler "${SAMPLER:-recommended}" --sampler-profile "${SAMPLER_PROFILE:-$OMK_ROOT/eval/models/qwen3_6.yaml}" \
  --only "$T" "$@"
