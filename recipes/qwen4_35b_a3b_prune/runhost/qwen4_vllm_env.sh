#!/bin/bash
# bm-919 step 2 prerequisite: a vLLM that can serve Qwen4 (recipes.vllm.ai/Qwen/Qwen4-35B-A3B: "Requires vLLM >= 0.36.0
# (not released yet -- nightly wheel)"; bs2 has 0.20.2 and 0.27.1, neither knows qwen4_moe). venv on /mnt/sdc (bs2 root fs
# is at its 200 G floor: env, caches and temp files all stay off it). Install line = the recipe's. Lines QENV_*.
set -uo pipefail
E=/mnt/sdc/envs/vllm-qwen4; L=/mnt/sdc/envs/vllm-qwen4.install.log; BASE=/srv/ml/envs/envs/omk-grpo/bin/python
export PIP_CACHE_DIR=/mnt/sdc/envs/.cache/pip UV_CACHE_DIR=/mnt/sdc/envs/.cache/uv TMPDIR=/mnt/sdc/envs/.tmp XDG_CACHE_HOME=/mnt/sdc/envs/.cache
mkdir -p /mnt/sdc/envs $PIP_CACHE_DIR $UV_CACHE_DIR $TMPDIR
say(){ echo "$(date -u +%T) $*" | tee -a $L; }
[ -x $E/bin/python ] || $BASE -m venv $E >> $L 2>&1 || { say "QENV_FAIL venv"; exit 1; }
$E/bin/python -m pip install -q -U pip uv >> $L 2>&1 || { say "QENV_FAIL pip/uv"; exit 1; }
VIRTUAL_ENV=$E $E/bin/uv pip install -U vllm --torch-backend=auto --extra-index-url https://wheels.vllm.ai/nightly >> $L 2>&1 \
  || { say "QENV_FAIL vllm install: $(tail -2 $L | tr '\n' ' ' | cut -c1-300)"; exit 1; }
v=$($E/bin/python -c "
import importlib.metadata as m, torch
print('vllm', m.version('vllm'), 'torch', torch.__version__, 'transformers', m.version('transformers'), 'cuda', torch.version.cuda)" 2>&1 | tail -1)
q=$(grep -rl -i qwen4 $E/lib/python3*/site-packages/vllm/model_executor/models 2>/dev/null | wc -l)
say "QENV_DONE $v qwen4_model_files $q $(du -sh $E | cut -f1) root_free $(df -BG --output=avail / | tail -1 | tr -dc 0-9)G"
