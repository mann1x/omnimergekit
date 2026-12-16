#!/bin/bash
# bm-919: one more corpus part against the servers of the RUNNING chain (onpolicy_p1p3.sh), without restarting it.
#   gen_extra.sh TAG PROMPTS PARALLEL        (launch detached: setsid nohup)
# Same generator call as the chain's gen(); capture dir $O/cap_TAG, log $O/gen_TAG.log, lines CO_GEN_EXIT in p1p3.log.
# ctl.sh drain / stop reach it through its control file; a chain rerun (ctl.sh resume) continues the same capture dir.
set -u
D=/mnt/sdc/ml/qwen4; O=${CO_DIR:-$D/onpolicy}; L=$O/p1p3.log; NAME=${CO_NAME:-qwen4-35b-a3b-bf16}; PB=${CO_PORT_BASE:-8330}
U0=http://127.0.0.1:$PB; U1=http://127.0.0.1:$((PB + 1)); URLS=$U0,$U1
OMK=${OMK:-/mnt/sdc/omk-model-optimizer/code/omk-qwen4corpus}; PY=/srv/ml/envs/envs/omk-modelopt/bin/python
SAMPLER='{"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 0.0, "repetition_penalty": 1.0}'
[ $# -eq 3 ] && [ -s "$2" ] || { echo "usage: gen_extra.sh TAG PROMPTS PARALLEL"; exit 2; }
curl -sf -m 10 $U0/v1/models >/dev/null && curl -sf -m 10 $U1/v1/models >/dev/null \
  || { echo "[$(date -u +%FT%TZ)] CO_EXTRA_ABORT $1: servers not up" >> $L; exit 1; }
( cd $OMK && taskset -c 16-23 $PY -m omk_qad.replay generate --prompts $2 --url $URLS --model $NAME --out $O/cap_$1 \
    --max-tokens 24576 --parallel $3 --sampler-override "$SAMPLER" --extra-body '{"return_token_ids": true}' ) >> $O/gen_$1.log 2>&1
echo "[$(date -u +%FT%TZ)] CO_GEN_EXIT $1 rc=$? $(tail -1 $O/gen_$1.log | cut -c1-200)" >> $L
