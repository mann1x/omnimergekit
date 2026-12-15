#!/bin/bash
# bm-919: coding canary over a list of models on one GPU, one after the other.
#   canary_chain.sh GPU NAME...      NAME = stock35b (the unpruned BF16) or a candidate drop map in $Q/dropmap_v1
# Per candidate: cand_build.sh (pruned checkpoint, 55 GiB written; the next one is pre-built during this one's
# evaluation) -> canary.sh (HE+ with thinking, MPE100, loop screen) -> when both scores
# exist, the checkpoint's weight shards are removed again (KEEP=1 keeps them): they are a 2-minute rebuild from the
# drop map + stock weights, and /mnt/sdc cannot hold more than two at a time. Results, logs and configs stay.
# Waits for the GPU to be free first. Drain: touch $Q/canary/drain (stops before the next model). Lines CC_* / CAN_*.
set -u; G=${1:?gpu}; shift; Q=/mnt/sdc/ml/qwen4; HERE=$(dirname "$(readlink -f "$0")"); O=$Q/canary; mkdir -p $O; L=$O/canary_gpu$G.log
TEMPLATES=${TEMPLATES:-humanevalplus_full_think multipl_e_100}
say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$L"; }
echo $$ > $O/chain_gpu$G.pid; say "CC_START gpu$G: $* (templates: $TEMPLATES) recipe $(cut -c1-40 "$HERE/COMMIT" 2>/dev/null)"
names=("$@")
for idx in "${!names[@]}"; do
  n=${names[$idx]}; nxt=${names[$((idx + 1))]:-}
  [ -e $O/drain ] && { say "CC_DRAINED before $n"; exit 0; }
  for i in $(seq 1 360); do [ "$(nvidia-smi --id=$G --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 2000 ] && break; sleep 10; done
  if [ "$n" = stock35b ]; then m=/mnt/sdc/ml/models/Qwen4-35B-A3B
  else m=$Q/cand/$n; bash "$HERE/cand_build.sh" "$n" >> "$L" 2>&1 || { say "CC_FAIL $n build"; continue; }; fi
  # the next candidate is built while this one is evaluated, so its weights are in the page cache at its start
  [ -n "$nxt" ] && [ "$nxt" != stock35b ] && ( PREWARM=1 setsid nohup bash "$HERE/cand_build.sh" "$nxt" >> "$L" 2>&1 < /dev/null & )
  # shellcheck disable=SC2086
  bash "$HERE/canary.sh" "$G" "$n" "$m" $TEMPLATES > /dev/null 2>&1; rc=$?
  ok=1; for t in $TEMPLATES; do python3 -c "import json,glob,sys;f=sorted(glob.glob(sys.argv[1]+'/**/summary.json',recursive=True));sys.exit(0 if f and isinstance(json.load(open(f[-1])).get('score'),(int,float)) else 1)" "$O/$n/$t" 2>/dev/null || ok=0; done
  grep -q '"scored": 128' "$O/$n/loopscreen/summary.json" 2>/dev/null || [ "${LOOPSCREEN:-1}" != 1 ] || ok=0
  say "CC_END $n rc=$rc all_scored=$ok"
  if [ "$n" != stock35b ] && [ $ok = 1 ] && [ -z "${KEEP:-}" ]; then rm -f $Q/cand/$n/model-*.safetensors $Q/cand/$n/BUILD_DONE; say "CC_FREED $n weight shards ($(df --output=avail -BG /mnt/sdc | tail -1 | tr -d ' ') free)"; fi
done
say "CC_DONE gpu$G"
