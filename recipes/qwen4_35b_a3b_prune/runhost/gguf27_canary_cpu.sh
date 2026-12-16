#!/bin/bash
# bm-928: HumanEval+ canary of one Qwen4-27B GGUF tier on bs2 CPUs (both GPUs train): the omk_eval template
# humanevalplus_full (164 problems, greedy, thinking OFF: at ~10 tok/s on CPU the thinking basis of canary.sh would take
# hours per file). Used to rank candidate files for the lowest tier; same eval tree and tokenizer as canary.sh.
#   gguf27_canary_cpu.sh NAME GGUF CORES PORT [LIMIT]      e.g. iq2xxs .../iq2xxs.gguf 8-15 18411
# NPREDICT=n caps every answer at n tokens on the SERVER (the requests, and so the cache keys, stay the template's):
# an answer that runs to the template's 16,384 tokens takes ~30 min at 9 tok/s, which is lm-eval's request timeout, so
# the client retries it for ever (the plain IQ2_XXS run of 2026-12-16 sat at 162/164 for 4 h). With the cap such an
# answer is cut and scored as it is; rerun the same command with NPREDICT to finish a stuck run from its cache.
# Results: $Q/canary_gguf/NAME/humanevalplus_full/ (summary.json = the score). Resumable (omk_eval sqlite cache). Lines CANQ_*.
set -u
N=${1:?name}; F=${2:?gguf}; CORES=${3:?cores a-b}; PORT=${4:?port}; LIMIT=${5:-0}
Q=/mnt/sdc/ml/qwen4; O=$Q/canary_gguf/$N; mkdir -p "$O"; L=$Q/canary_gguf/canary_gguf.log; T=humanevalplus_full
LC=/mnt/sdc/ml/llama.cpp-b12386; REPO=/srv/ml/repos/omnimergekit; PYO=/srv/ml/envs/envs/omnimergekit/bin/python
M=$Q/release/Qwen4-27B-A3B-Coder; a=${CORES%-*}; b=${CORES#*-}; TH=$((b - a + 1))
export XDG_CACHE_HOME=/mnt/sdc/envs/.cache TMPDIR=/mnt/sdc/envs/.tmp HF_ALLOW_CODE_EVAL=1 CUDA_VISIBLE_DEVICES=
EVENV=(env "PATH=$(dirname "$PYO"):$PATH" HF_HOME=/mnt/sdc/envs/.cache/huggingface)
say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$L"; }
score() { python3 -c "import json,glob,sys;f=sorted(glob.glob(sys.argv[1]+'/**/summary.json',recursive=True));d=json.load(open(f[-1])) if f else {};print(d.get('score','no-summary'), d.get('metric',''), (d.get('sampler') or {}).get('name',''))" "$1"; }
[ -s "$F" ] || { say "CANQ_ABORT $N no file $F"; exit 1; }
( setsid nohup taskset -c $CORES $LC/build/bin/llama-server -m "$F" --host 127.0.0.1 --port $PORT -c 65536 --parallel 4 -ngl 0 -t $TH -tb $TH \
    --no-warmup --jinja --reasoning off ${NPREDICT:+-n $NPREDICT} --alias "$N" >> "$O/server.log" 2>&1 < /dev/null & echo $! > "$O/server.pid" )
sleep 2; spid=$(cat "$O/server.pid")
stop() { kill -TERM "$spid" 2>/dev/null; for _ in $(seq 1 30); do kill -0 "$spid" 2>/dev/null || break; sleep 2; done; }
for _ in $(seq 1 180); do curl -s -m 5 http://127.0.0.1:$PORT/health 2>/dev/null | grep -q '"status":"ok"' && break
  kill -0 "$spid" 2>/dev/null || { say "CANQ_SERVER_FAIL $N: $(tail -n 2 "$O/server.log" | tr '\n' ' ' | cut -c1-200)"; exit 1; }; sleep 5; done
curl -s -m 5 http://127.0.0.1:$PORT/health | grep -q '"status":"ok"' || { say "CANQ_SERVER_FAIL $N not ready"; stop; exit 1; }
# thinking must be OFF: a question the model reasons about by default has to come back with no reasoning text
p=$(curl -s -m 900 http://127.0.0.1:$PORT/v1/chat/completions -H 'Content-Type: application/json' -d "{\"model\": \"$N\", \"max_tokens\": 800, \"temperature\": 0, \"messages\": [{\"role\": \"user\", \"content\": \"How many prime numbers are there between 40 and 60? Answer with the number.\"}]}" \
  | python3 -c "import json,sys; m=json.load(sys.stdin)['choices'][0]['message']; r=(m.get('reasoning') or m.get('reasoning_content') or ''); c=m.get('content') or ''; print(len(r), len(c), int('<think>' in c))")
say "CANQ_SERVER_UP $N cores $CORES threads $TH${NPREDICT:+ server cap $NPREDICT tokens} engine $(git -C $LC log --oneline -1 | cut -c1-9) probe (reasoning chars / content chars / think tag) $p"
case "$p" in "0 "[1-9]*" 0") ;; *) say "CANQ_ABORT $N: the server still reasons with --reasoning off (or gives no answer)"; stop; exit 1;; esac
X=(); [ "$LIMIT" != 0 ] && X=(--limit "$LIMIT")
( cd $REPO/eval && "${EVENV[@]}" "$PYO" omk_eval.py --model "$M" --tokenizer "$M/tokenizer-compat" --served-name "$N" --template $T \
    --backend llama --no-server --port $PORT --results-dir "$O/$T" "${X[@]}" ) > "$O/$T.log" 2>&1 \
  && say "CANQ_OK $N $T limit $LIMIT $(score "$O/$T")" || say "CANQ_FAIL $N $T $(tail -n 1 "$O/$T.log" | cut -c1-200)"
stop
