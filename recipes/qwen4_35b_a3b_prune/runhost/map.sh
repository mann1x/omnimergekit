#!/bin/bash
# bm-919 Qwen4 expert routing map on bs2 (one GPU per shard). The claim for the GPU is taken by the caller.
#   map.sh probe GPU [N]          forward N sequences spread over the lengths, write nothing (QMAP_PROBE lines)
#   map.sh start GPU SHARD/N      run one shard (resumes from its state; skips when already running)
#   map.sh drain [SHARD]          stop after the current sequence (state saved); all shards when none is named
#   map.sh merge N                sum the N shard maps into $MAP/merged
#   map.sh status
# CPUS=a-b: the cores of a started shard (default 16-23; two shards side by side need two sets)
# Inputs: the corpus built by corpus_build.sh ($CORPUS, seqs.<part>.jsonl). PARTS can be overridden:
#   PARTS="p1_eval p3_eval" map.sh probe 0
set -u
Q=/mnt/sdc/ml/qwen4; CORPUS=${CORPUS:-$Q/corpus_v1}; MAP=${MAP:-$Q/map_v1}; PR=$Q/prompts
HERE=$(dirname "$(readlink -f "$0")"); TOOL=$HERE/../qwen4_expert_map.py
PY=${PY:-/mnt/sdc/envs/vllm-qwen4/bin/python}; MODEL=${MODEL:-/mnt/sdc/ml/models/Qwen4-35B-A3B}  # MODEL=DIR: another checkpoint
PARTS=${PARTS:-p1_train p3_train p3py_train pimg_train p2_train}
# Packages the map needs but the serving venv lacks live OUTSIDE it and are put on sys.path by the tool:
#   ACCEL (accelerate, required by device_map) always; EXTRA=/mnt/sdc/envs/qwen4-map-extra adds the optional
#   linear-attention kernels (flash-linear-attention).
ACCEL=${ACCEL:-/mnt/sdc/envs/qwen4-map-accel}
X=(--extra-path "$ACCEL"); [ -n "${EXTRA:-}" ] && X+=(--extra-path "$EXTRA")
# turns that end in a degenerate loop are forwarded only up to the loop (written by loop_cuts.py)
[ -s "$CORPUS/map_cuts.json" ] && X+=(--cuts "$CORPUS/map_cuts.json")
# DROPMAP=drop.json: map the PRUNED model (the router cannot select the dropped experts); use a MAP dir of its own
[ -n "${DROPMAP:-}" ] && X+=(--drop-map "$DROPMAP")
# RAZOR=1: also the RAZOR / REAP sums per (key, layer, class, expert) (bm-932; rz in map.npz); a MAP dir of its own
[ -n "${RAZOR:-}" ] && X+=(--razor)
# PATCH=file.py::SPEC: a change of the weights to measure (ngram_table_quant.py); use a MAP dir of its own
[ -n "${PATCH:-}" ] && X+=(--patch "$PATCH")
# XARGS="...": more qwen4_expert_map.py arguments (the CPU tests: --device cpu --checkpoint-every 1)
# shellcheck disable=SC2206
[ -n "${XARGS:-}" ] && X+=($XARGS)
export HF_HOME=${HF_HOME:-/mnt/sdc/envs/hf_home} TMPDIR=${MAP_TMPDIR:-/mnt/sdc/envs/tmp} XDG_CACHE_HOME=${XDG_CACHE_HOME:-/mnt/sdc/envs/xdg_cache}
export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
mkdir -p "$MAP" "$TMPDIR" "$HF_HOME" "$XDG_CACHE_HOME"
say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$MAP/map.log"; }
args=()
for p in $PARTS; do
  f=$CORPUS/seqs.$p.jsonl; [ -s "$f" ] || { say "QMAP_ABORT missing $f"; exit 1; }
  case $p in pimg_*) args+=(--part "$p=$f=$PR/prompts.image.${p#pimg_}.jsonl");; *) args+=(--part "$p=$f");; esac
done
alive() { [ -f "$1" ] && kill -0 "$(cat "$1")" 2>/dev/null; }
case ${1:-status} in
probe)
  g=${2:?gpu}; n=${3:-12}
  CUDA_VISIBLE_DEVICES=$g nice taskset -c 16-23 "$PY" -I "$TOOL" --model $MODEL "${args[@]}" --out "$MAP/probe" \
    --probe "$n" --probe-tag "${TAG:-a}" ${CHUNK:+--chunk $CHUNK} "${X[@]}" 2>&1 | grep -a -E "^QMAP|Error|error|Traceback|  File" | tee -a "$MAP/probe.log";;
start)
  g=${2:?gpu}; sh=${3:?shard i/n}; d=$MAP/shard_${sh%%/*}; mkdir -p "$d"
  alive "$d/pid" && { say "QMAP shard $sh already running (pid $(cat "$d/pid"))"; exit 0; }
  rm -f "$d/drain"
  ( CUDA_VISIBLE_DEVICES=$g setsid nohup nice taskset -c "${CPUS:-16-23}" "$PY" -I "$TOOL" --model $MODEL "${args[@]}" \
      --out "$d" --shard "$sh" ${CHUNK:+--chunk $CHUNK} "${X[@]}" < /dev/null >> "$d/run.log" 2>&1 &
    echo $! > "$d/pid" )
  sleep 2; say "QMAP_LAUNCH shard $sh gpu $g pid $(cat "$d/pid") parts: $PARTS";;
drain)
  for d in "$MAP"/shard_${2:-*}; do [ -d "$d" ] && { touch "$d/drain"; say "QMAP drain requested: $d"; }; done;;
merge)
  n=${2:?shards}; dirs=(); for i in $(seq 0 $((n - 1))); do dirs+=("$MAP/shard_$i"); done
  "$PY" -I "$TOOL" --merge "${dirs[@]}" --out "$MAP/merged" 2>&1 | tee -a "$MAP/map.log";;
status)
  for d in "$MAP"/shard_*; do [ -d "$d" ] || continue
    echo "$(basename "$d") $(alive "$d/pid" && echo RUNNING || echo stopped) $(grep -a -E '^QMAP_(PROGRESS|DONE|DRAINED|ABORT|START|RESUME)' "$d/run.log" 2>/dev/null | tail -1 | cut -c1-200) fails=$(grep -a -c '^QMAP_SEQ_FAIL' "$d/run.log" 2>/dev/null)"
  done;;
*) echo "usage: map.sh probe GPU [N] | start GPU SHARD/N | drain [SHARD] | merge N | status"; exit 2;;
esac
