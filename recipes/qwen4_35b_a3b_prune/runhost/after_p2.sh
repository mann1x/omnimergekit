#!/bin/bash
# bm-919: what follows the agentic part (P2). Resumable; every step skips when its output exists.
#   after_p2.sh [GRACE_MIN]
#   1) wait for Q4_P2_DONE; stop queued runs, give running ones GRACE_MIN (default 20) minutes, stop the rest
#   2) stop the GPU1 server (nothing else uses it)
#   3) rebuild only the agentic part of the corpus (the replay files are being read by the replay map)
#   4) corpus card (final)
#   5) routing map of the agentic part on GPU1: held-out runs, then train runs
#   6) when the replay map chain is done too: merge -> $Q/map_v1_all (train) and $Q/map_v1_eval_all (held out)
# Nothing here feeds a drop map: that waits for the owner's approval of the corpus card.
# Drain: touch $Q/after_p2.drain (+ MAP=<dir> map.sh drain for a running map); rerun to resume.
set -u
GRACE=${1:-20}; Q=/mnt/sdc/ml/qwen4; HERE=$(dirname "$(readlink -f "$0")"); L=$Q/after_p2.log; C=$Q/corpus_v1
A=/mnt/sdc/automaticum/bin/automaticum; export AUTOMATICUM_CONFIG=/mnt/sdc/automaticum/config
ARM=qwen4-35b-bf16-vllm-onpolicy; PY=/mnt/sdc/envs/vllm-qwen4/bin/python
say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$L"; }
drained() { [ -e $Q/after_p2.drain ] && { say "AP_DRAINED at $1"; exit 0; }; }
states() { (cd /mnt/sdc/automaticum/repo && $A run ls -arm-name $ARM -limit 10000 -json 2>/dev/null) | python3 -c "
import json,sys,collections
d=json.load(sys.stdin); r=d if isinstance(d,list) else d.get('runs',d); w=sys.argv[1]
if w=='count': print(json.dumps(dict(collections.Counter(str(x.get('verdict') or x.get('state')) for x in r))))
else: [print(x['id']) for x in r if x.get('state')==w]" "$1"; }
stop_runs() { for id in $(states "$1"); do (cd /mnt/sdc/automaticum/repo && $A run stop "$id" >/dev/null 2>&1); done; }
map_one() { # MAP PARTS
  drained "$1"
  grep -a -q '^QMAP_DONE' "$1/shard_0/run.log" 2>/dev/null && { say "AP_SKIP $1 already done"; return 0; }
  MAP=$1 PARTS=$2 bash "$HERE/map.sh" start 1 0/1 || { say "AP_FAIL launch $1"; exit 1; }
  pid=$(cat "$1/shard_0/pid"); while kill -0 "$pid" 2>/dev/null; do sleep 30; done
  say "AP_MAP_END $1 $(grep -a -E '^QMAP_(DONE|DRAINED|ABORT)' "$1/shard_0/run.log" | tail -1 | cut -c1-200) fails=$(grep -a -c '^QMAP_SEQ_FAIL' "$1/shard_0/run.log")"
  grep -a -q '^QMAP_DONE' "$1/shard_0/run.log" || { say "AP_STOP $1 did not finish"; exit 1; }
}
say "AP_START grace ${GRACE} min recipe $(cut -c1-40 "$HERE/COMMIT" 2>/dev/null)"
if [ ! -e $Q/after_p2.runs_closed ]; then
  while ! grep -a -q 'Q4_P2_DONE' $Q/onpolicy_p2/p2.log; do
    drained "wait for P2"
    if ! kill -0 "$(cat $Q/onpolicy_p2/p2.pid)" 2>/dev/null; then
      sleep 5; grep -a -q 'Q4_P2_DONE' $Q/onpolicy_p2/p2.log && break
      say "AP_STOP the P2 chain is not running and did not finish: $(tail -1 $Q/onpolicy_p2/p2.log | cut -c1-160)"; exit 1
    fi
    sleep 60
  done
  say "AP_P2_DONE $(states count)"
  stop_runs queued
  for i in $(seq 1 "$GRACE"); do [ -z "$(states running)" ] && break; drained "grace"; sleep 60; done
  stop_runs running; sleep 20
  say "AP_RUNS_CLOSED $(states count)"; touch $Q/after_p2.runs_closed
fi
drained "server stop"
bash "$HERE/servers.sh" stop 1 2>&1 | tail -1 | tee -a "$L"
for i in $(seq 1 30); do
  [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 1)" -lt 2000 ] && break; sleep 5
done
[ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 1)" -lt 2000 ] || { say "AP_STOP GPU1 is not free"; exit 1; }
if ! grep -a -q 'AP_CORPUS_DONE' "$L"; then
  drained "corpus build"
  P2_ONLY=1 bash "$HERE/corpus_build.sh" "$C" > /dev/null 2>&1; rc=$?
  tail -4 "$C/build.log" | cut -c1-400 | tee -a "$L"
  [ $rc -eq 0 ] && grep -a -q 'CB_DONE' <(tail -1 "$C/build.log") || { say "AP_STOP corpus build rc=$rc"; exit 1; }
  python3 "$HERE/../corpus_card.py" --corpus "$C" --vision $Q/vision_check/base35b_eval.json \
    --vision-train $Q/vision_check/base35b_train.json --note "$C/card_notes.md" -o "$C/card.md" 2>&1 | tail -1 | tee -a "$L"
  say "AP_CORPUS_DONE p2 train $(grep -a -c '' "$C/seqs.p2_train.jsonl") sequences, held out $(grep -a -c '' "$C/seqs.p2_eval.jsonl")"
fi
map_one $Q/map_v1_p2_eval "p2_eval"
map_one $Q/map_v1_p2 "p2_train"
while ! grep -a -q 'MC_DONE' $Q/map_chain.log; do
  drained "wait for the replay map"
  if ! kill -0 "$(cat $Q/map_chain.pid)" 2>/dev/null; then
    sleep 5; grep -a -q 'MC_DONE' $Q/map_chain.log && break
    say "AP_STOP the replay map chain is not running and did not finish"; exit 1
  fi
  sleep 60
done
"$PY" -I "$HERE/../qwen4_expert_map.py" --merge $Q/map_v1/shard_0 $Q/map_v1_p2/shard_0 --out $Q/map_v1_all 2>&1 | tail -2 | tee -a "$L"
"$PY" -I "$HERE/../qwen4_expert_map.py" --merge $Q/map_v1_eval/shard_0 $Q/map_v1_p2_eval/shard_0 --out $Q/map_v1_eval_all 2>&1 | tail -2 | tee -a "$L"
[ -s $Q/map_v1_all/map.npz ] && [ -s $Q/map_v1_eval_all/map.npz ] || { say "AP_STOP merge output missing"; exit 1; }
say "AP_DONE maps: $Q/map_v1_all (train) $Q/map_v1_eval_all (held out); card: $C/card.md"
