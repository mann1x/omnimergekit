#!/bin/bash
# bm-919: the routing maps of the replay parts on one GPU, one after the other (each resumable; see map.sh).
#   map_chain.sh GPU        1) held-out parts -> $Q/map_v1_eval (the stock model's baseline: routing + held-out NLL)
#                           2) train replay parts -> $Q/map_v1/shard_0
# Stop: `map.sh drain` on the running map (MAP=... map.sh drain) and `touch $Q/map_chain.drain`; rerun to resume.
# The agentic part (P2) is mapped separately when its runs are in (MAP=$Q/map_v1_p2 PARTS=p2_train map.sh start ..).
set -u
G=${1:?gpu}; Q=/mnt/sdc/ml/qwen4; HERE=$(dirname "$(readlink -f "$0")"); L=$Q/map_chain.log
say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$L"; }
run() { # MAP PARTS
  [ -e $Q/map_chain.drain ] && { say "MC_DRAINED before $1"; exit 0; }
  grep -a -q '^QMAP_DONE' "$1/shard_0/run.log" 2>/dev/null && { say "MC_SKIP $1 already done"; return 0; }
  MAP=$1 PARTS=$2 bash "$HERE/map.sh" start "$G" 0/1 || { say "MC_FAIL launch $1"; exit 1; }
  pid=$(cat "$1/shard_0/pid"); while kill -0 "$pid" 2>/dev/null; do sleep 30; done
  say "MC_END $1 $(grep -a -E '^QMAP_(DONE|DRAINED|ABORT)' "$1/shard_0/run.log" | tail -1 | cut -c1-200) fails=$(grep -a -c '^QMAP_SEQ_FAIL' "$1/shard_0/run.log")"
  grep -a -q '^QMAP_DONE' "$1/shard_0/run.log" || { say "MC_STOP $1 did not finish"; exit 1; }
}
say "MC_START gpu $G recipe $(cat "$HERE/COMMIT" 2>/dev/null | cut -c1-60)"
run $Q/map_v1_eval "p1_eval p3_eval p3py_eval pimg_eval"
run $Q/map_v1 "p1_train p3_train p3py_train pimg_train"
say "MC_DONE"
