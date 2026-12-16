#!/bin/bash
# bm-919: quick coding canary of one model on one GPU (owner 2026-12-15: "score them with quick coding evals like HE+
# and MPE100"): serve the BF16 checkpoint with vLLM (thinking off, greedy as the templates send it), run omk_eval
# humanevalplus_full + multipl_e_100, stop the server. Same basis for the stock 35B and every pruned candidate.
#   canary.sh GPU NAME MODEL_DIR [TEMPLATE ...]      default templates: humanevalplus_full_think multipl_e_100
# Then a multilingual loop screen (loop_screen.py: 128 held-out multilingual + ifchat_v2 prompts, thinking on).
# Results: $Q/canary/NAME/<template>/ (summary.json = the score), $Q/canary/NAME/loopscreen/summary.json. Resumable (omk_eval sqlite cache); a template with
# a numeric score in its summary.json is skipped. Lines CAN_*.
set -u
G=${1:?gpu}; N=${2:?name}; M=${3:?model dir}; shift 3; T=("$@"); [ ${#T[@]} -gt 0 ] || T=(humanevalplus_full_think multipl_e_100)
HERE=$(dirname "$(readlink -f "$0")"); Q=/mnt/sdc/ml/qwen4; O=$Q/canary/$N; mkdir -p "$O"; L=$Q/canary/canary_gpu$G.log; PORT=$((8340 + G))
VLLM=/mnt/sdc/envs/vllm-qwen4/bin/vllm; REPO=/srv/ml/repos/omnimergekit; PYO=${PYO:-/srv/ml/envs/envs/omnimergekit/bin/python}
# caches and temp files stay on /mnt/sdc (the root filesystem is below its floor); the eval tools find lm-eval through PATH
# and may fetch a bench dataset, so only the server runs with the Hub offline
# The SERVER keeps the exact environment of servers.sh: with the eval env first in PATH, flashinfer rebuilt all its
# kernels at start (several minutes, 2026-12-15); the eval-only settings go in EVENV and are applied per eval command.
export XDG_CACHE_HOME=/mnt/sdc/envs/.cache TMPDIR=/mnt/sdc/envs/.tmp VLLM_ENGINE_READY_TIMEOUT_S=3600
EVENV=(env "PATH=$(dirname "$PYO"):$PATH" HF_HOME=/mnt/sdc/envs/.cache/huggingface)
export CUDA_DEVICE_ORDER=PCI_BUS_ID FLASHINFER_WORKSPACE_BASE=/mnt/sdc/envs/flashinfer_home HF_ALLOW_CODE_EVAL=1
say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$L"; }
score() { python3 -c "import json,glob,sys;f=sorted(glob.glob(sys.argv[1]+'/**/summary.json',recursive=True));d=json.load(open(f[-1])) if f else {};print(d.get('score','no-summary'), d.get('metric',''), (d.get('sampler') or {}).get('name',''))" "$1" 2>/dev/null; }
scored() { python3 -c "import json,glob,sys;f=sorted(glob.glob(sys.argv[1]+'/**/summary.json',recursive=True));sys.exit(0 if f and isinstance(json.load(open(f[-1])).get('score'),(int,float)) else 1)" "$1" 2>/dev/null; }
todo=(); for t in "${T[@]}"; do scored "$O/$t" && say "CAN_SKIP $N $t $(score "$O/$t")" || todo+=("$t"); done
need_ls=0; [ "${LOOPSCREEN:-1}" = 1 ] && ! grep -q '"scored": 128' "$O/loopscreen/summary.json" 2>/dev/null && need_ls=1
for so in ${LOOP_SEEDS:-}; do grep -q '"scored": 128' "$O/loopscreen_s$so/summary.json" 2>/dev/null || need_ls=2; done
need_vis=0; [ "${VISION:-0}" = 1 ] && [ ! -s "$O/vision_eval.json" ] && need_vis=1
[ ${#todo[@]} -gt 0 ] || [ $need_ls != 0 ] || [ $need_vis = 1 ] || { say "CAN_DONE $N (nothing to do)"; exit 0; }
used=$(nvidia-smi --id="$G" --query-gpu=memory.used --format=csv,noheader,nounits); [ "$used" -lt 2000 ] || { say "CAN_ABORT gpu$G busy ${used}MiB"; exit 3; }
c0=$((G * 8)); c1=$((G * 8 + 7))
e0=$((16 + G * 4)); e1=$((19 + G * 4))   # eval tools and scorer on their own cores, beside the server's
# Owner 2026-12-15 20:29 CET: HE+ runs WITH thinking (stock: 92.7 % in 277 s vs 90.9 % in 124 s without). The server
# default is the model's own (reasoning_effort high); MPE100 keeps thinking off through a per-request
# chat_template_kwargs (its answers are capped at 1,024 tokens). THINK=0 = the old basis (server default thinking off,
# use the template humanevalplus_full).
TK=(); [ "${THINK:-1}" = 0 ] && TK=(--default-chat-template-kwargs '{"reasoning_effort": "off"}')
( HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=$G setsid nohup taskset -c $c0-$c1 $VLLM serve "$M" --served-model-name "$N" --host 127.0.0.1 --port $PORT \
    --dtype bfloat16 --trust-remote-code --max-model-len 32768 --max-num-seqs 16 --gpu-memory-utilization 0.92 \
    --disable-flashinfer-autotune --reasoning-parser qwen4 "${TK[@]}" \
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
p_def=$(probe ""); p_on=$(probe '"chat_template_kwargs": {"reasoning_effort": "high"},'); p_no=$(probe '"chat_template_kwargs": {"reasoning_effort": "off"},')
say "CAN_SERVER_UP $N gpu$G $(nvidia-smi --id="$G" --query-gpu=memory.used --format=csv,noheader) load $(grep -a -o 'Model loading took.*' "$O/vllm.log" | tail -1 | grep -o '[0-9.]* seconds') probe (reasoning chars / content chars / think tag) default: $p_def | high: $p_on | off: $p_no"
case "$p_no" in "0 "[1-9]*" 0") ;; *) say "CAN_ABORT $N: a request with reasoning_effort off still reasons (or gives no answer)"; stop; exit 1;; esac
if [ "${THINK:-1}" = 1 ]; then case "$p_def" in "0 "*) say "CAN_ABORT $N: THINK=1 but the default answer has no reasoning"; stop; exit 1;; esac
else case "$p_def" in "0 "[1-9]*" 0") ;; *) say "CAN_ABORT $N: THINK=0 but the default answer reasons (or is empty)"; stop; exit 1;; esac; fi
for t in "${todo[@]}"; do
  X=(); case "$t" in multipl_e*) X=(--metadata 'backend_args.chat_template_kwargs={"reasoning_effort": "off"}');; esac
  ( cd $REPO/eval && "${EVENV[@]}" taskset -c $e0-$e1 "$PYO" omk_eval.py --model "$M" --tokenizer "$M/tokenizer-compat" --served-name "$N" --template "$t" \
      --backend vllm --no-server --port $PORT --results-dir "$O/$t" "${X[@]}" ${OMK_EXTRA:-} ) > "$O/$t.log" 2>&1 \
    && say "CAN_OK $N $t $(score "$O/$t")" || say "CAN_FAIL $N $t $(tail -1 "$O/$t.log" | cut -c1-200)"
done
# multilingual loop screen on the same server (thinking on per request, card sampler); LOOPSCREEN=0 skips it
if [ $need_ls != 0 ] && ! grep -q '"scored": 128' "$O/loopscreen/summary.json" 2>/dev/null; then
  taskset -c $e0-$e1 python3 -I "$HERE/../loop_screen.py" --base-url http://127.0.0.1:$PORT/v1 --model "$N" \
    --prompts /mnt/sdc/omk-model-optimizer/runs/v6_onpolicy/prompts.v2.eval.jsonl --out "$O/loopscreen" > "$O/loopscreen.log" 2>&1
  say "CAN_LOOPS $N $(tail -1 "$O/loopscreen.log" | cut -c1-200)"
fi
# LOOP_SEEDS="1000 2000": further passes of the loop screen with other seeds (finalists; 128 prompts cannot rank)
for so in ${LOOP_SEEDS:-}; do
  grep -q '"scored": 128' "$O/loopscreen_s$so/summary.json" 2>/dev/null && continue
  taskset -c $e0-$e1 python3 -I "$HERE/../loop_screen.py" --base-url http://127.0.0.1:$PORT/v1 --model "$N" --seed-offset "$so" \
    --prompts /mnt/sdc/omk-model-optimizer/runs/v6_onpolicy/prompts.v2.eval.jsonl --out "$O/loopscreen_s$so" > "$O/loopscreen_s$so.log" 2>&1
  say "CAN_LOOPS $N seed+$so $(tail -1 "$O/loopscreen_s$so.log" | cut -c1-200)"
done
# VISION=1: the 48 held-out image prompts (6 kinds) answered on the same server with the generator and sampler of the
# corpus (thinking as the server default, card sampler), scored by image_score.py like the stock model's answers
# ($Q/vision_check/base35b_eval.json). A sanity check that the vision path still answers, not a benchmark (8 rows a kind).
if [ $need_vis = 1 ]; then
  OMKQ=${OMKQ:-/mnt/sdc/omk-model-optimizer/code/omk-qwen4corpus}
  ( cd "$OMKQ" && taskset -c $e0-$e1 /srv/ml/envs/envs/omk-modelopt/bin/python -m omk_qad.replay generate \
      --prompts $Q/prompts/prompts.image.eval.jsonl --url http://127.0.0.1:$PORT --model "$N" --out "$O/vision_cap" \
      --max-tokens 24576 --parallel 4 --extra-body '{"return_token_ids": true}' \
      --sampler-override '{"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 0.0, "repetition_penalty": 1.0}' ) > "$O/vision_gen.log" 2>&1
  python3 -I "$HERE/../image_score.py" --cap "$O/vision_cap" --rowmap $Q/prompts/prompts.image.train.rowmap.jsonl --split eval \
    -o "$O/vision_eval.json" > "$O/vision_score.log" 2>&1
  say "CAN_VISION $N $(python3 -I -c "
import json, sys
d = json.load(open(sys.argv[1]))['kinds']
print(' '.join(f\"{k} {v['found']}/{v['rows']}\" if v['scored'] else f\"{k} answered {v['answered']}/{v['rows']}\" for k, v in d.items()))" "$O/vision_eval.json" 2>&1 | tail -1 | cut -c1-200)"
fi
stop; say "CAN_DONE $N"
