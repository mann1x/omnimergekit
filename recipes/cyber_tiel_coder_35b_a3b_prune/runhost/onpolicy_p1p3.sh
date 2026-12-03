#!/bin/bash
# bm-909 step 1, parts P1 (train-prompt replay) + P3 (code prompts) of the Cyber-Tiel-Coder-27B-A3B on-policy KD corpus.
# Owner 2026-12-03 ~12:3x CET: plan approved ("as planned"; docs/plans/plan_bm909_cybertiel_coder_onpolicy_corpus.md).
# Same prompt files and replay pipeline as the v6 corpus v1 (runs/v6_onpolicy); model = the RELEASED BF16 Coder; server = vLLM
# BF16 like the v6 :8301 server except: max_num_seqs 20 (owner <= ~20 requests), sampler = the Cyber-Tiel card's coding setting
# (temp 0.6, top-p 0.95, top-k 20, min-p 0) via --override-generation-config. 20 concurrent requests split 8/8/2/2 across
# P1 train / P3 train / P1 eval / P3 eval. Hour-1 rate check is done by the hourly tick (CO_* lines + vLLM metrics).
# Drainable: setsid group leader + ops_chains.txt (group kill stops server + generators); rerun = omk_qad.replay generate resumes
# from each capture dir (finished prompts kept). GPU1 only (exported; nvidia-smi checks use physical --id=1).
set -u
export CUDA_VISIBLE_DEVICES=1
D=/mnt/sdc/ml/cybertiel; O=$D/onpolicy; mkdir -p $O; L=$O/p1p3.log
RD=/srv/ml/repos/omnimergekit/recipes/cyber_tiel_coder_35b_a3b_prune
M=/mnt/sdc/ml/models/Cyber-Tiel-Coder-27B-A3B; NAME=ctcoder-bf16; PORT=8311; URL=http://127.0.0.1:$PORT
P=/mnt/sdc/omk-model-optimizer/runs/v6_onpolicy; OMK=/mnt/sdc/omk-model-optimizer/code/omk-cybertiel  # omk-v6attn + replay --sampler-override (omk 9ed1ef443)
# Prompt rows carry v6's sampler (temp 1, top_k 20, top_p .95, min_p .05), which wins over the server config: force the card's.
SAMPLER='{"temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0}'
VLLM_PY=${VLLM_PY:-/srv/ml/envs/envs/omk-grpo/bin/python}   # vLLM 0.27.1 = the v6 :8301 server's; 0.20.2 400s on object tool-call arguments
ts(){ date -u +%FT%TZ; }
echo $$ > $O/p1p3.pid
grep -q "^$O/p1p3.pid|" $D/ops_chains.txt || echo "$O/p1p3.pid|bash $RD/runhost/onpolicy_p1p3.sh|$L" >> $D/ops_chains.txt
echo "[$(ts)] CO_START repo $(git -C /srv/ml/repos/omnimergekit rev-parse --short HEAD) vllm $($VLLM_PY -c 'import vllm;print(vllm.__version__)' 2>/dev/null)" >> $L
[ -f $M/.rb_identical ] || { echo "[$(ts)] CO_ABORT $M is not the identity-checked release build" >> $L; exit 1; }
f=$(nvidia-smi --id=1 --query-gpu=memory.used --format=csv,noheader,nounits); [ "$f" -lt 2000 ] || { echo "[$(ts)] CO_ABORT GPU1 busy ${f}MiB" >> $L; exit 3; }
taskset -c 0-15 $VLLM_PY -m vllm.entrypoints.openai.api_server --model $M --served-model-name $NAME --host 127.0.0.1 --port $PORT \
  --dtype bfloat16 --trust-remote-code --max-model-len 65536 --max-num-seqs 20 --max-num-batched-tokens 8192 --enable-prefix-caching \
  --reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_coder --gpu-memory-utilization 0.92 \
  --override-generation-config '{"temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0}' > $O/vllm.log 2>&1 < /dev/null &
SV=$!
for i in $(seq 1 120); do curl -sf $URL/v1/models >/dev/null && break; kill -0 $SV 2>/dev/null || { echo "[$(ts)] CO_FAIL vLLM died: $(grep -a -iE 'error|exception' $O/vllm.log | tail -1 | cut -c1-300)" >> $L; exit 1; }; sleep 10; done
curl -sf $URL/v1/models >/dev/null || { echo "[$(ts)] CO_FAIL vLLM not ready after 20 min" >> $L; kill $SV; exit 1; }
echo "[$(ts)] CO_SERVER_UP $(grep -a -m1 'Default sampling\|sampling params' $O/vllm.log | cut -c1-200)" >> $L
gen(){  # $1 tag $2 prompts $3 parallel
  ( cd $OMK && taskset -c 0-15 python3 -m omk_qad.replay generate --prompts $2 --url $URL --model $NAME --out $O/cap_$1 \
      --max-tokens 24576 --parallel $3 --sampler-override "$SAMPLER" ) > $O/gen_$1.log 2>&1
  echo "[$(ts)] CO_GEN_EXIT $1 rc=$? $(tail -1 $O/gen_$1.log | cut -c1-200)" >> $L; }
gen p1_train $P/prompts.v2.train.jsonl 8 & G1=$!   # v2 = string tool-call arguments (what v6 ran)
gen p3_train $P/prompts.code.train.jsonl 8 & G2=$!
gen p1_eval $P/prompts.v2.eval.jsonl 2 & G3=$!
gen p3_eval $P/prompts.code.eval.jsonl 2 & G4=$!
wait $G1 $G2 $G3 $G4
kill $SV 2>/dev/null; wait $SV 2>/dev/null
grep -aq "CO_GEN_EXIT .* rc=[1-9]" <(grep -a CO_GEN_EXIT $L | tail -4) && { echo "[$(ts)] CO_FAIL a generator failed (rerun resumes)" >> $L; exit 1; }
echo "[$(ts)] CO_DONE p1p3" >> $L
