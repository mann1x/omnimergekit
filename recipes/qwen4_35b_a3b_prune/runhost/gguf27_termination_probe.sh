#!/usr/bin/env bash
# bm-928: termination smoke of one Qwen4 GGUF tier, the bs2 /srv/ml/scripts/smoke_gguf.sh probe (same 5 prompts, same verdicts)
# with the server binary, device and context as arguments: the Qwen4 files need a llama.cpp with qwen4exp, and both GPUs train.
#   gguf27_termination_probe.sh <gguf> <port> <gpu index | cpu> [max_tokens=1024] [llama.cpp tree]
# Healthy = short answer + finish=stop. Ruminator = hits max_tokens (finish=length) or the server errors. Thinking off.
# Prints one line per prompt and "RESULT: n/5 STOP, m/5 BROKEN"; exit 0 only at 5/5.
set -uo pipefail
GGUF="${1:?gguf}"; PORT="${2:?port}"; DEV="${3:?gpu index or cpu}"; MAXTOK="${4:-1024}"; LC="${5:-/mnt/sdc/ml/llama.cpp-b12386}"
PY=/srv/ml/envs/envs/omnimergekit/bin/python; LOG="$GGUF.termination.log"
[ -f "$GGUF" ] || { echo "[FATAL] missing $GGUF"; exit 1; }
if [ "$DEV" = cpu ]; then export CUDA_VISIBLE_DEVICES=; NGL=0; else export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$DEV; NGL=99; fi
echo "==== termination smoke $(basename "$GGUF")  dev=$DEV port=$PORT maxtok=$MAXTOK  $(date -u +%FT%TZ)  engine $(git -C "$LC" log --oneline -1 2> /dev/null | cut -c1-9) ===="
"$LC/build/bin/llama-server" -m "$GGUF" --port "$PORT" -c 8192 -ngl $NGL -t "${THREADS:-12}" --parallel 1 --no-warmup --jinja --reasoning off > "$LOG" 2>&1 &
srv=$!
trap 'kill $srv 2>/dev/null; wait $srv 2>/dev/null' EXIT
for _ in $(seq 1 150); do
  kill -0 $srv 2> /dev/null || { echo "[FATAL] server exited: $(tail -n 2 "$LOG" | tr '\n' ' ' | cut -c1-200)"; exit 1; }
  curl -s -m 3 "http://localhost:$PORT/health" 2> /dev/null | grep -q '"status":"ok"' && break; sleep 2
done
PROMPTS=(
  "What is the capital of France? Answer with one word."
  "Write a Python function add(a, b) that returns a+b. Only the code."
  "What is 7 times 6? Give only the number."
  "Reverse the string 'hello'. Give only the result."
  "Name three primary colors, comma-separated."
)
rum=0; ok=0
for p in "${PROMPTS[@]}"; do
  body=$("$PY" -c 'import json,sys;print(json.dumps({"model":"s","messages":[{"role":"user","content":sys.argv[1]}],"max_tokens":int(sys.argv[2]),"temperature":0}))' "$p" "$MAXTOK")
  resp=$(curl -s -m 600 "http://localhost:$PORT/v1/chat/completions" -H 'Content-Type: application/json' -d "$body")
  verdict=$("$PY" - "$resp" <<'PYEOF'
import json, sys
r = sys.argv[1]
try:
    d = json.loads(r)
    if "error" in d:
        print(f"    500-ERR len={len(r):6d} msg={str(d['error'].get('message', ''))[:60]!r}")
        sys.exit(7)
    ch = d["choices"][0]; m = ch["message"]
    c = (m.get("content") or "") or (m.get("reasoning_content") or ""); fr = ch.get("finish_reason")
    flag = "RUMINATE" if fr == "length" else ("STOP-ok" if fr == "stop" else fr)
    print(f"    {flag:9s} len={len(c):6d} finish={fr!s:8s} tok={d.get('usage', {}).get('completion_tokens')} head={c[:70]!r}")
    sys.exit(0 if fr == "stop" else 7)
except SystemExit:
    raise
except Exception as e:
    print(f"    PARSE-ERR {e} raw0={r[:60]!r}")
    sys.exit(7)
PYEOF
)
  echo "$verdict"
  if echo "$verdict" | grep -q "STOP-ok"; then ok=$((ok+1)); else rum=$((rum+1)); fi
done
echo "==== RESULT: $ok/5 STOP, $rum/5 BROKEN ===="
[ $ok -eq 5 ]
