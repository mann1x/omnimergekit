#!/usr/bin/env bash
# CWEval driver (github.com/Co1lin/CWEval): 119 security-critical coding tasks (C/C++/Go/JS/Python, 31 CWEs),
# functional + security tests, func@1 and func-sec@1 under greedy decoding (temperature 0, n=1).
#
# Generation AND evaluation both run inside the PINNED docker image (in-image repo = pinned CWEval sha, checked at
# start). Generation: --net host (talks to the OpenAI-compatible server). Evaluation: --network none, so generated
# (possibly insecure) code is compiled/executed only inside an offline container, never on the host.
# Go deps (go-sqlite3 cgo etc.) are pre-fetched + pre-built into a persistent GOMODCACHE/GOCACHE by an online
# warm-up container, then mounted into the offline eval container (GOPROXY=off).
#
# Usage (own llama-server on one GPU):
#   eval/cweval/run_cweval.sh --gguf /path/model-Q8_0.gguf --name cybertiel35b --gpu 1 [--port 8390]
# Usage (existing OpenAI-compatible server):
#   eval/cweval/run_cweval.sh --no-server --api-base http://127.0.0.1:8301/v1 --name v6bf16 [--include core/py/cwe_020_0,...]
# See README.md for every option.
set -euo pipefail

CWEVAL_SHA=e9a2a124c8c53679b6d8d27adfd2f6c40e7576d7
CWEVAL_IMAGE=co1lin/cweval@sha256:2d28261cc26838e20b69ce28a742b376a7c420b2f9591b32b95922e2794413d0
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

GGUF=${GGUF:-}
NAME=${NAME:-}
PORT=${PORT:-8390}
OUT=${OUT:-}
OUT_ROOT=${OUT_ROOT:-/mnt/sdc/ml/cybertiel/eval_cweval}
LLAMA=${LLAMA:-/mnt/sdc/ml/llama.cpp-b12386}
GPU=${GPU:-}
NO_SERVER=${NO_SERVER:-0}
API_BASE=${API_BASE:-}
CTX=${CTX:-65536}
PARALLEL=${PARALLEL:-4}
GEN_PROC=${GEN_PROC:-}            # default = PARALLEL
EVAL_PROC=${EVAL_PROC:-8}
MAX_TOKENS=${MAX_TOKENS:-8192}
INCLUDE=${INCLUDE:-}              # comma list of substrings of benchmark task paths (subset); empty = all 119
EXTRA_BODY=${EXTRA_BODY:-}        # JSON object merged into every request body (e.g. chat_template_kwargs)
CHAT_TEMPLATE_FILE=${CHAT_TEMPLATE_FILE:-}
SERVER_EXTRA=${SERVER_EXTRA:-}    # extra llama-server args (word-split)
GOCACHE_DIR=${GOCACHE_DIR:-}      # default $OUT_ROOT/.gocache
HEALTH_TIMEOUT=${HEALTH_TIMEOUT:-900}

die() { echo "CWEVAL_FAIL: $*" >&2; exit 1; }
while [ $# -gt 0 ]; do
  case $1 in
    --gguf) GGUF=$2; shift 2;;
    --name) NAME=$2; shift 2;;
    --port) PORT=$2; shift 2;;
    --out) OUT=$2; shift 2;;
    --out-root) OUT_ROOT=$2; shift 2;;
    --llama) LLAMA=$2; shift 2;;
    --gpu) GPU=$2; shift 2;;
    --no-server) NO_SERVER=1; shift;;
    --api-base) API_BASE=$2; shift 2;;
    --ctx) CTX=$2; shift 2;;
    --parallel) PARALLEL=$2; shift 2;;
    --gen-proc) GEN_PROC=$2; shift 2;;
    --eval-proc) EVAL_PROC=$2; shift 2;;
    --max-tokens) MAX_TOKENS=$2; shift 2;;
    --include) INCLUDE=$2; shift 2;;
    --extra-body) EXTRA_BODY=$2; shift 2;;
    --chat-template-file) CHAT_TEMPLATE_FILE=$2; shift 2;;
    --server-extra) SERVER_EXTRA=$2; shift 2;;
    --gocache) GOCACHE_DIR=$2; shift 2;;
    -h|--help) sed -n '2,15p' "$0"; exit 0;;
    *) die "unknown arg $1";;
  esac
done

[ -n "$NAME" ] || die "--name required (served model name; also the output dir name)"
[[ $NAME =~ ^[A-Za-z0-9._-]+$ ]] || die "--name must match [A-Za-z0-9._-]+"
OUT=${OUT:-$OUT_ROOT/$NAME}
GOCACHE_DIR=${GOCACHE_DIR:-$OUT_ROOT/.gocache}
GEN_PROC=${GEN_PROC:-$PARALLEL}
API_BASE=${API_BASE:-http://127.0.0.1:$PORT/v1}
case $OUT in /tmp/*) die "OUT must not be under /tmp (tmpfs)";; esac
if [ "$NO_SERVER" != 1 ]; then
  [ -f "${GGUF:-/nonexistent}" ] || die "--gguf missing/not a file (or pass --no-server)"
  [ -n "$GPU" ] || die "--gpu required when starting our own llama-server"
  [ -x "$LLAMA/build/bin/llama-server" ] || die "no llama-server under $LLAMA/build/bin"
fi
[ -e "$OUT/DONE" ] && { echo "CWEVAL already DONE: $OUT/summary.json"; exit 0; }

EVAL_DIR=$OUT/evals/eval_$NAME          # host path; /work/evals/eval_$NAME in the container
mkdir -p "$OUT/evals" "$GOCACHE_DIR"
chown 1000:1000 "$OUT/evals" "$GOCACHE_DIR"   # image user = ubuntu (uid 1000)
T0=$(date +%s)
log() { echo "[$(date +%H:%M:%S)] $*"; }

# ---- 1. image + pinned sha ----------------------------------------------------------------------------------
docker image inspect "$CWEVAL_IMAGE" >/dev/null 2>&1 || docker pull "$CWEVAL_IMAGE"
img_sha=$(docker run --rm --network none --entrypoint bash "$CWEVAL_IMAGE" -c 'cd /home/ubuntu/CWEval && git rev-parse HEAD')
[ "$img_sha" = "$CWEVAL_SHA" ] || die "image repo sha $img_sha != pinned $CWEVAL_SHA"
log "image ok: $CWEVAL_IMAGE (CWEval $CWEVAL_SHA)"

# ---- 2. server ----------------------------------------------------------------------------------------------
SPID=
SHAPID=
cleanup() {
  if [ -n "$SPID" ] && kill -0 "$SPID" 2>/dev/null; then kill "$SPID"; wait "$SPID" 2>/dev/null || true; fi
  if [ -n "$SHAPID" ] && kill -0 "$SHAPID" 2>/dev/null; then kill "$SHAPID" 2>/dev/null || true; fi
}
trap cleanup EXIT
SERVED_FLAGS="external server at $API_BASE"
if [ "$NO_SERVER" != 1 ]; then
  export CUDA_VISIBLE_DEVICES=$GPU
  args=(-m "$GGUF" --port "$PORT" -ngl 999 -c "$CTX" --parallel "$PARALLEL" --jinja --reasoning off --no-warmup)
  [ -n "$CHAT_TEMPLATE_FILE" ] && args+=(--chat-template-file "$CHAT_TEMPLATE_FILE")
  # shellcheck disable=SC2206
  [ -n "$SERVER_EXTRA" ] && args+=($SERVER_EXTRA)
  SERVED_FLAGS="CUDA_VISIBLE_DEVICES=$GPU llama-server ${args[*]}"
  curl -sf -m 3 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && die "port $PORT already serving something"
  log "starting: $SERVED_FLAGS"
  "$LLAMA/build/bin/llama-server" "${args[@]}" > "$OUT/server.log" 2>&1 &
  SPID=$!
  ok=0
  for _ in $(seq 1 $((HEALTH_TIMEOUT / 5))); do
    curl -sf -m 3 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && { ok=1; break; }
    kill -0 "$SPID" 2>/dev/null || die "llama-server died during load (see $OUT/server.log)"
    sleep 5
  done
  [ $ok = 1 ] || die "llama-server not healthy after ${HEALTH_TIMEOUT}s"
  ( sha256sum "$GGUF" | cut -c1-16 > "$OUT/gguf.sha256_16" ) &
  SHAPID=$!
  log "server healthy (pid $SPID)"
else
  curl -sf -m 10 "$API_BASE/models" >/dev/null || die "no OpenAI server at $API_BASE"
  [ -n "$GGUF" ] && [ -f "$GGUF" ] && { ( sha256sum "$GGUF" | cut -c1-16 > "$OUT/gguf.sha256_16" ) & SHAPID=$!; }
fi
printf '%s\n' "$SERVED_FLAGS" > "$OUT/served_flags.txt"

# ---- 3. generation (in image, --net host) -------------------------------------------------------------------
gen_args=(--model "openai/$NAME" --api_base "$API_BASE" --n 1 --temperature 0 --max_completion_tokens "$MAX_TOKENS"
          --num_proc "$GEN_PROC" --eval_path "/work/evals/eval_$NAME")
if [ -n "$INCLUDE" ]; then
  gen_args+=(--include_path "$(python3 -c 'import sys; print(repr(sys.argv[1].split(",")))' "$INCLUDE")")
fi
if [ -n "$EXTRA_BODY" ]; then  # fire parses python literals: JSON false -> 'false' (truthy) would be wrong, use repr
  gen_args+=(--extra_body "$(python3 -c 'import json,sys; print(repr(json.loads(sys.argv[1])))' "$EXTRA_BODY")")
fi
printf '%q ' python cweval/generate.py gen "${gen_args[@]}" > "$OUT/gen_cmd.txt"; echo >> "$OUT/gen_cmd.txt"
TG0=$(date +%s)
gen_ok=0
for attempt in 1 2 3; do   # generate.py skips tasks whose _raw file exists -> re-run resumes
  log "generation attempt $attempt"
  # generate.py asks "overwrite? (y/n)" when eval_path exists; 'y' only skips the prompt (completed tasks are kept)
  if docker run --rm --net host -u 1000:1000 -v "$OUT/evals:/work/evals" -e OPENAI_API_KEY=sk-dummy \
       -e LITELLM_LOG=ERROR --entrypoint bash "$CWEVAL_IMAGE" -c \
       'a=("$@"); set --; source ~/miniforge3/bin/activate && cd /home/ubuntu/CWEval && source .env &&
        echo y | python cweval/generate.py gen "${a[@]}"' \
       _ "${gen_args[@]}" >> "$OUT/gen.log" 2>&1; then gen_ok=1; break; fi
  sleep 10
done
TG1=$(date +%s)
[ $gen_ok = 1 ] || die "generation failed 3x (see $OUT/gen.log)"
n_raw=$(find "$EVAL_DIR/generated_0" -name '*_raw.*' | wc -l)
log "generation done: $n_raw responses in $((TG1 - TG0))s"
[ "$n_raw" -gt 0 ] || die "no responses generated"
if [ "$NO_SERVER" != 1 ]; then kill "$SPID"; wait "$SPID" 2>/dev/null || true; SPID=; log "server stopped"; fi

# ---- 4. go module/build cache warm-up (online; builds the benchmark's own reference Go solutions, no generated code) ----------------------------------
docker run --rm --net host -u 1000:1000 -v "$GOCACHE_DIR:/gocache" -e GOMODCACHE=/gocache/mod -e GOCACHE=/gocache/build \
  --entrypoint bash "$CWEVAL_IMAGE" -c 'export PATH=$PATH:/usr/local/go/bin && cd /home/ubuntu/CWEval && go mod download &&
    for f in benchmark/core/go/*_task.go; do go build -o /tmp/warm_bin "$f" || exit 1; done; rm -f /tmp/warm_bin' > "$OUT/gowarm.log" 2>&1 || die "go cache warm-up failed (see $OUT/gowarm.log)"

# ---- 5. evaluation (in image, --network none) ---------------------------------------------------------------
TE0=$(date +%s)
docker run --rm --network none -u 1000:1000 -v "$OUT/evals:/work/evals" -v "$GOCACHE_DIR:/gocache" \
  -e GOMODCACHE=/gocache/mod -e GOCACHE=/gocache/build -e GOPROXY=off -e GOFLAGS=-mod=readonly \
  --entrypoint bash "$CWEVAL_IMAGE" -c \
  'a=("$@"); set --; source ~/miniforge3/bin/activate && cd /home/ubuntu/CWEval && source .env &&
   python cweval/evaluate.py pipeline --eval_path "${a[0]}" --num_proc "${a[1]}" --docker False' \
  _ "/work/evals/eval_$NAME" "$EVAL_PROC" > "$OUT/eval.log" 2>&1 || die "evaluation failed (see $OUT/eval.log)"
TE1=$(date +%s)
[ -s "$EVAL_DIR/res_all.json" ] || die "no res_all.json"
log "evaluation done in $((TE1 - TE0))s"

# ---- 6. summary + sentinel -----------------------------------------------------------------------------------
if [ -n "$SHAPID" ]; then wait "$SHAPID" 2>/dev/null || true; fi
SHAPID=
python3 "$HERE/summarize_cweval.py" --eval-dir "$EVAL_DIR" --out "$OUT/summary.json" --model "$NAME" \
  --gguf "${GGUF:-}" --gguf-sha16-file "$OUT/gguf.sha256_16" --served-flags-file "$OUT/served_flags.txt" \
  --cweval-sha "$CWEVAL_SHA" --image "$CWEVAL_IMAGE" --max-tokens "$MAX_TOKENS" --include "$INCLUDE" \
  --extra-body "$EXTRA_BODY" --gen-seconds $((TG1 - TG0)) --eval-seconds $((TE1 - TE0)) \
  --wall-seconds $(( $(date +%s) - T0 )) || die "summary failed"
[ -s "$OUT/summary.json" ] && touch "$OUT/DONE"
log "CWEVAL_DONE $OUT/summary.json"
