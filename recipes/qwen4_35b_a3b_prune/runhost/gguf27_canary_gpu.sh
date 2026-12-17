#!/bin/bash
# bm-928: HumanEval+ canary of one Qwen4-27B GGUF tier on one GPU (owner 2026-12-16: "transfer to solidpc the iq2_m and
# score it there with HE+"): llama-server of the engine commit the bs2 runs use (b12386), every layer on the GPU, and the
# omk_eval template humanevalplus_full_think (164 problems, greedy, thinking ON = the model's default: the basis of the
# BF16 numbers on the model card). THINK=0 = template humanevalplus_full with --reasoning off, the basis of
# gguf27_canary_cpu.sh, so a file scored there can be cross-checked here.
#   gguf27_canary_gpu.sh NAME GGUF GPU PORT [LIMIT]       MPE=0: HE+ only (default: HE+ then MultiPL-E 100)
# SRV_EXTRA: extra llama-server arguments, e.g. "-ot per_layer_token_embd=CPU" for the BF16 file (96 GB: its n-gram
# table stays on the host so the rest fits one 96 GB card).
# Host paths come from the environment (defaults = solidpc): LC llama.cpp tree, REPO omnimergekit, PYO eval python,
# META model directory holding tokenizer-compat, OUT results root, LMEVAL directory holding the lm_eval package to
# import (a copy of the one in bs2's eval environment, so both hosts score with the same lm-eval; empty = the env's own).
# Results: $OUT/NAME/<template>/ (summary.json = the score). Resumable (omk_eval sqlite cache). Lines CANG_*.
set -u
N=${1:?name}; F=${2:?gguf}; G=${3:?gpu}; PORT=${4:?port}; LIMIT=${5:-0}
B=/srv/dev-disk-by-uuid-f8b1803e-334f-4f4b-af3b-f802bb6883c5/backup_models
LC=${LC:-/shared/dev/llama.cpp-b12386}; REPO=${REPO:-/shared/dev/omnimergekit}; PYO=${PYO:-/root/anaconda3/envs/omnimergekit/bin/python}
META=${META:-$B/Qwen/Qwen4-27B-A3B-Coder-meta}; OUT=${OUT:-$B/eval_results/qwen4_27b_gguf_canary}; LMEVAL=${LMEVAL-/shared/dev/lm_eval_bs2}
THINK=${THINK:-1}; BUDGET=${BUDGET:-12288}; SLOTS=${SLOTS:-4}; CTX=${CTX:-81920}; THREADS=${THREADS:-6}
if [ "$THINK" = 1 ]; then T=humanevalplus_full_think; RS=(--reasoning-format deepseek --reasoning-budget "$BUDGET")
else T=humanevalplus_full; RS=(--reasoning off); fi
O=$OUT/$N; mkdir -p "$O"; L=$OUT/canary_gguf_gpu.log
export HF_ALLOW_CODE_EVAL=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
# the env's own libstdc++ first: on solidpc (Debian 11) sqlite3 -> libicui18n needs CXXABI_1.3.15, which the system
# library loaded earlier by another import does not have (lm-eval died at its cache with an ImportError)
PYLIB=$(dirname "$(dirname "$PYO")")/lib
EVENV=(env "PATH=$(dirname "$PYO"):$PATH" "LD_LIBRARY_PATH=$PYLIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ${LMEVAL:+PYTHONPATH=$LMEVAL})
say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$L"; }
score() { python3 -I -c "import json,glob,sys;f=sorted(glob.glob(sys.argv[1]+'/**/summary.json',recursive=True));d=json.load(open(f[-1])) if f else {};print(d.get('score','no-summary'), d.get('metric',''), (d.get('sampler') or {}).get('name',''))" "$1" 2>/dev/null; }
[ -s "$F" ] || { say "CANG_ABORT $N no file $F"; exit 1; }
[ -x "$LC/build/bin/llama-server" ] || { say "CANG_ABORT $N no $LC/build/bin/llama-server"; exit 1; }
[ -d "$META/tokenizer-compat" ] || { say "CANG_ABORT $N no $META/tokenizer-compat"; exit 1; }
used=$(nvidia-smi --id="$G" --query-gpu=memory.used --format=csv,noheader,nounits); [ "${used:-99999}" -lt 2000 ] || { say "CANG_ABORT $N gpu$G busy ${used} MiB"; exit 3; }
lmv=$("${EVENV[@]}" "$PYO" -c "import lm_eval; print(lm_eval.__version__, lm_eval.__file__)" 2>&1 | tail -n 1)
( CUDA_VISIBLE_DEVICES=$G setsid nohup "$LC/build/bin/llama-server" -m "$F" --host 127.0.0.1 --port "$PORT" -c "$CTX" --parallel "$SLOTS" \
    -ngl 99 -t "$THREADS" --no-warmup --jinja "${RS[@]}" ${SRV_EXTRA:-} --alias "$N" >> "$O/server.$T.log" 2>&1 < /dev/null & echo $! > "$O/server.pid" )
sleep 2; spid=$(cat "$O/server.pid")
stop() { kill -TERM "$spid" 2>/dev/null; for _ in $(seq 1 30); do kill -0 "$spid" 2>/dev/null || break; sleep 2; done; }
for _ in $(seq 1 240); do curl -s -m 5 "http://127.0.0.1:$PORT/health" 2>/dev/null | grep -q '"status":"ok"' && break
  kill -0 "$spid" 2>/dev/null || { say "CANG_SERVER_FAIL $N: $(tail -n 2 "$O/server.$T.log" | tr '\n' ' ' | cut -c1-240)"; exit 1; }; sleep 5; done
curl -s -m 5 "http://127.0.0.1:$PORT/health" | grep -q '"status":"ok"' || { say "CANG_SERVER_FAIL $N not ready"; stop; exit 1; }
# the thinking basis must be the one asked for: a question the model reasons about by default
p=$(curl -s -m 900 "http://127.0.0.1:$PORT/v1/chat/completions" -H 'Content-Type: application/json' -d "{\"model\": \"$N\", \"max_tokens\": 4000, \"temperature\": 0, \"messages\": [{\"role\": \"user\", \"content\": \"How many prime numbers are there between 100 and 150? Answer with the number.\"}]}" \
  | python3 -I -c "import json,sys; j=json.load(sys.stdin); m=j['choices'][0]['message']; r=(m.get('reasoning') or m.get('reasoning_content') or ''); c=m.get('content') or ''; t=j.get('timings') or {}; print(len(r), len(c), int('<think>' in c), round(t.get('predicted_per_second', 0)))")
say "CANG_SERVER_UP $N gpu$G $(nvidia-smi --id="$G" --query-gpu=memory.used --format=csv,noheader) think $THINK budget $BUDGET slots $SLOTS ctx $CTX engine $(git -C "$LC" log --oneline -1 | cut -c1-9) lm-eval $lmv probe (reasoning chars / content chars / think tag / tok per s) $p"
if [ "$THINK" = 1 ]; then case "$p" in "0 "*|"") say "CANG_ABORT $N: THINK=1 but the answer has no reasoning (or the request failed)"; stop; exit 1;; [1-9]*" "[1-9]*" 0 "*) ;; *) say "CANG_ABORT $N: reasoning leaks into the answer, or the answer is empty"; stop; exit 1;; esac
else case "$p" in "0 "[1-9]*" 0 "*) ;; *) say "CANG_ABORT $N: the server still reasons with --reasoning off (or gives no answer)"; stop; exit 1;; esac; fi
X=(); [ "$LIMIT" != 0 ] && X=(--limit "$LIMIT")
# MPE=1 (default; owner 2026-12-17 "score for each HE+ and MPE"): MultiPL-E 100 on the same server after HE+, thinking
# off per request (chat_template_kwargs reasoning_effort off, answers capped at 1,024 tokens) exactly as canary.sh sends
# it to the BF16 vLLM server, so the GGUF and BF16 numbers share one basis.
# enable_thinking false as well: llama-server started with thinking on (HE+) passes enable_thinking=true to the template,
# and the Qwen4 template refuses that next to reasoning_effort off ("Conflicting thinking settings", HTTP 500 on every
# request; 2026-12-17 Razor canaries).
for TT in $T ${MPE_TEMPLATE:-multipl_e_100}; do
  [ "$TT" != "$T" ] && [ "${MPE:-1}" != 1 ] && continue
  R=$O/$TT; [ "$LIMIT" != 0 ] && R=$O/${TT}_limit$LIMIT
  MX=(); case "$TT" in multipl_e*) MX=(--metadata 'backend_args.chat_template_kwargs={"reasoning_effort": "off", "enable_thinking": false}');; esac
  ( cd "$REPO/eval" && "${EVENV[@]}" "$PYO" omk_eval.py --model "$META" --tokenizer "$META/tokenizer-compat" --served-name "$N" --template $TT \
      --backend llama --no-server --port "$PORT" --results-dir "$R" "${X[@]}" "${MX[@]}" ) > "$R.log" 2>&1 \
    && say "CANG_OK $N $TT limit $LIMIT $(score "$R")" || say "CANG_FAIL $N $TT $(tail -n 1 "$R.log" | cut -c1-200)"
done
stop
