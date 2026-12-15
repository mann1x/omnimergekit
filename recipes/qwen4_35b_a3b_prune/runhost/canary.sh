#!/bin/bash
# bm-919: quick coding canary of one model on one GPU (owner 2026-12-15: "score them with quick coding evals like HE+
# and MPE100"): serve the BF16 checkpoint with vLLM (thinking off, greedy as the templates send it), run omk_eval
# humanevalplus_full + multipl_e_100, stop the server. Same basis for the stock 35B and every pruned candidate.
#   canary.sh GPU NAME MODEL_DIR [TEMPLATE ...]      default templates: humanevalplus_full multipl_e_100
# Results: $Q/canary/NAME/<template>/ (summary.json = the score). Resumable (omk_eval sqlite cache); a template with
# a summary.json is skipped. Lines CAN_*.
set -u
G=${1:?gpu}; N=${2:?name}; M=${3:?model dir}; shift 3; T=("$@"); [ ${#T[@]} -gt 0 ] || T=(humanevalplus_full multipl_e_100)
Q=/mnt/sdc/ml/qwen4; O=$Q/canary/$N; mkdir -p "$O"; L=$Q/canary/canary_gpu$G.log; PORT=$((8340 + G))
VLLM=/mnt/sdc/envs/vllm-qwen4/bin/vllm; REPO=/srv/ml/repos/omnimergekit; PYO=${PYO:-/srv/ml/envs/envs/omnimergekit/bin/python}
export XDG_CACHE_HOME=/mnt/sdc/envs/.cache TMPDIR=/mnt/sdc/envs/.tmp HF_HUB_OFFLINE=1 VLLM_ENGINE_READY_TIMEOUT_S=3600
export CUDA_DEVICE_ORDER=PCI_BUS_ID FLASHINFER_WORKSPACE_BASE=/mnt/sdc/envs/flashinfer_home HF_ALLOW_CODE_EVAL=1
say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$L"; }
score() { python3 -c "import json,glob,sys;f=sorted(glob.glob(sys.argv[1]+'/**/summary.json',recursive=True));d=json.load(open(f[-1])) if f else {};print(d.get('score','no-summary'), d.get('metric',''), (d.get('sampler') or {}).get('name',''))" "$1" 2>/dev/null; }
todo=(); for t in "${T[@]}"; do [ -n "$(find "$O/$t" -name summary.json 2>/dev/null | head -1)" ] && say "CAN_SKIP $N $t $(score "$O/$t")" || todo+=("$t"); done
[ ${#todo[@]} -gt 0 ] || { say "CAN_DONE $N (nothing to do)"; exit 0; }
used=$(nvidia-smi --id="$G" --query-gpu=memory.used --format=csv,noheader,nounits); [ "$used" -lt 2000 ] || { say "CAN_ABORT gpu$G busy ${used}MiB"; exit 3; }
c0=$((G * 8)); c1=$((G * 8 + 7))
( CUDA_VISIBLE_DEVICES=$G setsid nohup taskset -c $c0-$c1 $VLLM serve "$M" --served-model-name "$N" --host 127.0.0.1 --port $PORT \
    --dtype bfloat16 --trust-remote-code --max-model-len 32768 --max-num-seqs 16 --gpu-memory-utilization 0.92 \
    --disable-flashinfer-autotune --reasoning-parser qwen4 --default-chat-template-kwargs '{"reasoning_effort": "off"}' \
    >> "$O/vllm.log" 2>&1 < /dev/null & echo $! > "$O/server.pid" )
sleep 2; spid=$(cat "$O/server.pid")
stop() { kill -TERM "$spid" 2>/dev/null; for i in $(seq 1 60); do kill -0 "$spid" 2>/dev/null || break; sleep 2; done; }
for i in $(seq 1 360); do curl -sf -m 10 http://127.0.0.1:$PORT/v1/models > /dev/null && break
  kill -0 "$spid" 2>/dev/null || { say "CAN_SERVER_FAIL $N: $(grep -a -iE 'error|exception' "$O/vllm.log" | tail -1 | cut -c1-240)"; exit 1; }; sleep 10; done
curl -sf -m 10 http://127.0.0.1:$PORT/v1/models > /dev/null || { say "CAN_SERVER_FAIL $N not ready"; stop; exit 1; }
# thinking must be OFF (the code benches' basis). The probe is a question the model reasons about at the default effort,
# so an answer with no reasoning shows the server default {"reasoning_effort": "off"} is applied.
probe() { curl -s -m 600 http://127.0.0.1:$PORT/v1/chat/completions -H 'Content-Type: application/json' -d "{\"model\": \"$N\", \"max_tokens\": 1500, \"temperature\": 0, $1 \"messages\": [{\"role\": \"user\", \"content\": \"How many integers from 1 to 1000 are divisible by 7 but not by 11? Explain briefly.\"}]}" \
  | python3 -c "import json,sys; m=json.load(sys.stdin)['choices'][0]['message']; r=(m.get('reasoning') or m.get('reasoning_content') or ''); c=m.get('content') or ''; print(len(r), len(c), int('<think>' in c))"; }
p_off=$(probe ""); p_on=$(probe '"chat_template_kwargs": {"reasoning_effort": "high"},')
say "CAN_SERVER_UP $N gpu$G $(nvidia-smi --id="$G" --query-gpu=memory.used --format=csv,noheader) probe (reasoning chars / content chars / think tag) default: $p_off | forced high: $p_on"
case "$p_off" in "0 "[1-9]*" 0") ;; *) say "CAN_ABORT $N: thinking is not off (or no answer) on this server"; stop; exit 1;; esac
for t in "${todo[@]}"; do
  ( cd $REPO/eval && taskset -c $c0-$c1 "$PYO" omk_eval.py --model "$M" --tokenizer "$M/tokenizer-compat" --served-name "$N" --template "$t" \
      --backend vllm --no-server --port $PORT --results-dir "$O/$t" ${OMK_EXTRA:-} ) > "$O/$t.log" 2>&1 \
    && say "CAN_OK $N $t $(score "$O/$t")" || say "CAN_FAIL $N $t $(tail -1 "$O/$t.log" | cut -c1-200)"
done
stop; say "CAN_DONE $N"
