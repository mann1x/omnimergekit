#!/bin/bash
# bm-919 step 2, parts P1 (train-prompt replay) + P3 (code prompts) of the Qwen4-35B-A3B on-policy corpus (the teacher
# corpus for the 27B expert prune: competence maps, then K-FAC / QAD calibration after the corpus gate).
# Owner 2026-12-15 11:33 CET: "go download the bf16 and start on-policy corpus generation, use both gpu to be fast. make
# sure we can drain and resume as needed".
# Same prompt files and replay pipeline as the v6 corpus v1 and the Cyber-Tiel Coder corpus (so the corpora are
# comparable); model = stock Qwen/Qwen4-35B-A3B BF16 at the pinned revision; ONE vLLM server PER GPU (ports 8330 / 8331),
# each <= 20 concurrent sequences; one generator per part sends to both servers (omk_qad.replay --url a,b: least in flight).
# Sampler = the model card's thinking-mode recommendation, every value explicit (overrides the v6 sampler in the prompt
# rows). reasoning_effort / preserve_thinking = the model's defaults (high / on). No MTP speculation, default KV dtype:
# the corpus is the plain BF16 teacher's.
# Every response carries the server's exact token ids (return_token_ids: prompt_token_ids + choices[].token_ids): vLLM
# serves Qwen4 with tokenizer_mode=qwen4 (the reference chat encoding, NOT the Jinja compat template, whose ids can
# differ), so maps and windows are built from the ids the model saw and wrote, never from a re-render.
# Drain / resume (ctl.sh beside this file):
#   ctl.sh drain   generators finish their in-flight requests and exit, then this chain stops both servers (CO_DRAINED)
#   ctl.sh stop    immediate: the whole process group is killed (in-flight requests are re-asked on resume)
#   ctl.sh resume  reruns this chain: servers restart, finished prompts are skipped (capture dirs are the state)
#   ctl.sh status  chain log tail + per-part counts + server metrics
# Registered in $D/ops_chains.txt (pidfile|relaunch|log). Lines CO_* in $L.
set -u
D=/mnt/sdc/ml/qwen4; O=$D/onpolicy; mkdir -p $O; L=$O/p1p3.log
HERE=$(cd "$(dirname "$0")" && pwd)
M=/mnt/sdc/ml/models/Qwen4-35B-A3B; NAME=qwen4-35b-a3b-bf16; URLS=http://127.0.0.1:8330,http://127.0.0.1:8331
Q=$D/prompts; P=/mnt/sdc/omk-model-optimizer/runs/v6_onpolicy; OMK=${OMK:-/mnt/sdc/omk-model-optimizer/code/omk-qwen4corpus}
VLLM=${VLLM:-/mnt/sdc/envs/vllm-qwen4/bin/vllm}; PY=/srv/ml/envs/envs/omk-modelopt/bin/python
SAMPLER='{"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 0.0, "repetition_penalty": 1.0}'
export XDG_CACHE_HOME=/mnt/sdc/envs/.cache TMPDIR=/mnt/sdc/envs/.tmp HF_HUB_OFFLINE=1 VLLM_ENGINE_READY_TIMEOUT_S=3600
export CUDA_DEVICE_ORDER=PCI_BUS_ID FLASHINFER_WORKSPACE_BASE=/mnt/sdc/envs/flashinfer_home   # JIT kernel cache off the root fs
ts(){ date -u +%FT%TZ; }; say(){ echo "[$(ts)] $*" >> $L; }
[ "$(ps -o pgid= -p $$ | tr -d ' ')" = "$$" ] || { say "CO_ABORT not a process-group leader (launch with setsid)"; exit 2; }
if [ -s $O/p1p3.pid ] && kill -0 "$(cat $O/p1p3.pid)" 2>/dev/null && [ "$(cat $O/p1p3.pid)" != "$$" ]; then say "CO_ABORT already running (pid $(cat $O/p1p3.pid))"; exit 2; fi
echo $$ > $O/p1p3.pid; rm -f $O/drain
grep -q "^$O/p1p3.pid|" $D/ops_chains.txt 2>/dev/null || echo "$O/p1p3.pid|setsid nohup bash $HERE/onpolicy_p1p3.sh|$L" >> $D/ops_chains.txt
say "CO_START script $(sha256sum "$0" | cut -c1-12) omk $(cat $OMK/COMMIT 2>/dev/null) vllm $($(dirname $VLLM)/python -c 'import vllm;print(vllm.__version__)' 2>/dev/null)"
grep -q "QDL_DONE" $M/download.log 2>/dev/null && ! grep -q "QDL_FAIL" <(tail -3 $M/download.log) || { say "CO_ABORT $M: download not complete"; exit 1; }
for g in 0 1; do f=$(nvidia-smi --id=$g --query-gpu=memory.used --format=csv,noheader,nounits); [ "$f" -lt 2000 ] || { say "CO_ABORT GPU$g busy ${f}MiB"; exit 3; }; done
SV=()
for g in 0 1; do
  port=$((8330 + g)); c0=$((g * 8)); c1=$((g * 8 + 7))
  CUDA_VISIBLE_DEVICES=$g taskset -c $c0-$c1 $VLLM serve $M --served-model-name $NAME --host 127.0.0.1 --port $port \
    --dtype bfloat16 --trust-remote-code --max-model-len 65536 --max-num-seqs 20 --enable-prefix-caching \
    --gpu-memory-utilization 0.92 --disable-flashinfer-autotune \
    --reasoning-parser qwen4 --enable-auto-tool-choice --tool-call-parser qwen4 \
    --override-generation-config "$SAMPLER" > $O/vllm_gpu$g.log 2>&1 < /dev/null &
  SV+=($!)
done
stop_servers(){ kill "${SV[@]}" 2>/dev/null; wait "${SV[@]}" 2>/dev/null; }
for g in 0 1; do
  url=http://127.0.0.1:$((8330 + g))
  for i in $(seq 1 360); do curl -sf $url/v1/models >/dev/null && break
    kill -0 ${SV[$g]} 2>/dev/null || { say "CO_FAIL vLLM gpu$g died: $(grep -a -iE 'error|exception|Traceback' $O/vllm_gpu$g.log | tail -1 | cut -c1-300)"; stop_servers; exit 1; }
    sleep 10; done
  curl -sf $url/v1/models >/dev/null || { say "CO_FAIL vLLM gpu$g not ready after 60 min"; stop_servers; exit 1; }
  say "CO_SERVER_UP gpu$g $(nvidia-smi --id=$g --query-gpu=memory.used --format=csv,noheader) $(grep -a -m1 -iE 'default sampling|generation config' $O/vllm_gpu$g.log | cut -c1-220)"
done
gen(){  # $1 tag $2 prompts $3 parallel [$4 limit]
  ( cd $OMK && taskset -c 16-23 $PY -m omk_qad.replay generate --prompts $2 --url $URLS --model $NAME --out $O/cap_$1 \
      --max-tokens 24576 --parallel $3 --sampler-override "$SAMPLER" --extra-body '{"return_token_ids": true}' ${4:+--limit $4} ) >> $O/gen_$1.log 2>&1
  say "CO_GEN_EXIT $1 rc=$? $(tail -1 $O/gen_$1.log | cut -c1-200)"; }
# Smoke first (once): 12 eval prompts of each part, then an automatic check; the bulk starts only after $O/smoke.ok exists
# (written by smoke_check.py on PASS, or by hand after a look). The servers stay up meanwhile (at most 45 min).
if [ ! -e $O/smoke.ok ]; then
  gen smoke_p1 $P/prompts.v2.eval.jsonl 8 12 & A=$!; gen smoke_p3 $P/prompts.code.eval.jsonl 8 12 & B=$!; wait $A $B
  $PY $HERE/smoke_check.py $O/cap_smoke_p1 $O/cap_smoke_p3 > $O/smoke_report.txt 2>&1 && touch $O/smoke.ok
  say "CO_SMOKE $(tail -1 $O/smoke_report.txt | cut -c1-300)"
  for i in $(seq 1 270); do [ -e $O/smoke.ok ] || [ -e $O/smoke.reject ] || [ -e $O/drain ] && break; sleep 10; done
  [ -e $O/smoke.ok ] || { say "CO_SMOKE_STOP (no smoke.ok: see smoke_report.txt)"; stop_servers; exit 4; }
fi
gen p1_train $P/prompts.v2.train.jsonl 16 & G1=$!
gen p3_train $P/prompts.code.train.jsonl 16 & G2=$!
gen p1_eval $P/prompts.v2.eval.jsonl 4 & G3=$!
gen p3_eval $P/prompts.code.eval.jsonl 4 & G4=$!
# Owner 2026-12-15 12:12 CET: "Add a small corpus of Python in P3" -> 400 train + 20 eval (Magicoder + commitpackft, built by
# omk_qad.code_prompts --langs python, same seed and source revisions as the other six languages). On the first run these
# two were started beside the running chain with gen_extra.sh; a rerun skips what is finished (replay lock: one process
# per capture dir, so a still-running gen_extra makes these exit at once with rc 1 -> wait for it, then rerun).
gen p3py_train $Q/prompts.code_python.train.jsonl 4 & G5=$!
gen p3py_eval $Q/prompts.code_python.eval.jsonl 2 & G6=$!
# Owner 2026-12-15 12:12 CET: a small IMAGE part before the map (a text-only corpus gives no evidence about the experts
# that serve image tokens): 420 train + 48 eval, one image + one question each, six kinds (chart, document, scene text,
# photo, UI screenshot, web page -> HTML); omk_qad.image_prompts + omk/models/qwen4-35b-a3b/corpus/image_spec.json.
gen pimg_train $Q/prompts.image.train.jsonl 4 & G7=$!
gen pimg_eval $Q/prompts.image.eval.jsonl 2 & G8=$!
wait $G1 $G2 $G3 $G4 $G5 $G6 $G7 $G8
stop_servers
[ -e $O/drain ] && { say "CO_DRAINED (resume: ctl.sh resume)"; exit 0; }
grep -aq "CO_GEN_EXIT .* rc=[1-9]" <(grep -a CO_GEN_EXIT $L | tail -8) && { say "CO_FAIL a generator failed (rerun resumes)"; exit 1; }
say "CO_DONE p1p3"
