#!/bin/bash
# bm-919: score candidate drop maps on the held-out corpus with the real model (one GPU, one candidate after another).
# Each candidate = the stock model with the dropped experts masked in the router (identical to the pruned model, see
# tiny_model_check.py), forwarded teacher-forced over the held-out parts: NLL and top-1 of the model's own generated
# tokens, to compare with the stock model's (map_v1_eval_all). Nothing is built or published.
#   dropmap_eval.sh GPU NAME [NAME ...]     NAME = a drop map in $D without .json (A_freq, B_target_f32, ...)
# Resumable (a finished candidate is skipped). Drain: touch $D/eval/drain (+ MAP=$D/eval/NAME map.sh drain).
set -u
G=${1:?gpu}; shift; Q=/mnt/sdc/ml/qwen4; D=${D:-$Q/dropmap_v1}; HERE=$(dirname "$(readlink -f "$0")")
mkdir -p "$D/eval"; L=$D/eval/eval_gpu$G.log
say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$L"; }
say "DE_START gpu $G candidates: $* recipe $(cut -c1-40 "$HERE/COMMIT" 2>/dev/null)"
for n in "$@"; do
  [ -e "$D/eval/drain" ] && { say "DE_DRAINED before $n"; exit 0; }
  [ -s "$D/$n.json" ] || { say "DE_FAIL no drop map $D/$n.json"; exit 1; }
  M=$D/eval/$n
  grep -a -q '^QMAP_DONE' "$M/shard_0/run.log" 2>/dev/null && { say "DE_SKIP $n already done"; continue; }
  MAP=$M DROPMAP=$D/$n.json PARTS="p2_eval p3_eval p3py_eval p1_eval pimg_eval" bash "$HERE/map.sh" start "$G" 0/1 \
    || { say "DE_FAIL launch $n"; exit 1; }
  pid=$(cat "$M/shard_0/pid"); while kill -0 "$pid" 2>/dev/null; do sleep 20; done
  say "DE_END $n $(grep -a -E '^QMAP_(DONE|DRAINED|ABORT)' "$M/shard_0/run.log" | tail -1 | cut -c1-160) fails=$(grep -a -c '^QMAP_SEQ_FAIL' "$M/shard_0/run.log")"
  grep -a -q '^QMAP_DONE' "$M/shard_0/run.log" || { say "DE_STOP $n did not finish"; exit 1; }
done
say "DE_DONE gpu $G"
