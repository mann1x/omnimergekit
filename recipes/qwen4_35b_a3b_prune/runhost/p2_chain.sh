#!/bin/bash
# bm-919 part 2 (agentic, automaticum) of the Qwen4-35B-A3B on-policy corpus. Owner 2026-12-15 12:12 "ok" (P2 as for v6 and
# the Coder) and 12:40 "you can start now P2, let's speed up" (beside P1/P3, not after: P2 is limited by the 8 lanes).
# Pool = the 59 train-* tasks v6 / Coder part 2 used; arm qwen4-35b-bf16-vllm-onpolicy (v6 t8s316 harness/tools/guards, stock
# Qwen4 BF16 on GPU1 :8331, card thinking sampler), wall 3600, --capture-requests; 1 PASS per task first (<= 4 real attempts,
# <= 2 TIMEOUTs), then fill to TARGET_PASS (155, as v6). Budget: BUDGET_H hours of this chain running with the server up.
# The server is NOT ours (servers.sh / the P1+P3 chain): while :8331 is down nothing is queued.
# Drain: ctl.sh drain (flag $O/drain: no new runs, chain exits; the endpoint is paused by ctl.sh so running runs are held).
# Resume: rerun (ctl.sh resume): not-real attempts are re-queued, keys are unique per task run index. Lines Q4_P2_*.
set -u -o pipefail
D=/mnt/sdc/ml/qwen4; O=${CO_P2_DIR:-$D/onpolicy_p2}; mkdir -p $O; L=$O/p2.log; HERE=$(cd "$(dirname "$0")" && pwd)
export AUTOMATICUM_CONFIG=/mnt/sdc/automaticum/config KEY_PREFIX=${KEY_PREFIX:-bm919-p2}; A=/mnt/sdc/automaticum/bin/automaticum
ARM=${CO_ARM:-qwen4-35b-bf16-vllm-onpolicy}; POOL=$O/p2_pool.txt; BUDGET_H=${BUDGET_H:-15}; URL=http://127.0.0.1:$((${CO_PORT_BASE:-8330} + 1))
ts(){ date -u +%FT%TZ; }; say(){ echo "[$(ts)] $*" >> $L; }
if [ -s $O/p2.pid ] && kill -0 "$(cat $O/p2.pid)" 2>/dev/null && [ "$(cat $O/p2.pid)" != "$$" ]; then say "Q4_P2_ABORT already running (pid $(cat $O/p2.pid))"; exit 2; fi
echo $$ > $O/p2.pid; rm -f $O/drain
grep -q "^$O/p2.pid|" $D/ops_chains.txt 2>/dev/null || echo "$O/p2.pid|setsid nohup bash $HERE/${CO_WRAP:-}p2_chain.sh|$L" >> $D/ops_chains.txt
cd /mnt/sdc/automaticum/repo
[ -s $POOL ] || $A task ls 2>/dev/null | awk '$1 ~ /^train-/ {print $1}' > $POOL
[ "$(wc -l < $POOL)" = 59 ] || { say "Q4_P2_FAIL pool has $(wc -l < $POOL) tasks, expected 59"; exit 1; }
touch $O/used_min; used_h(){ echo "scale=2; $(wc -l < $O/used_min)/60" | bc; }
plan(){ $A run ls -arm-name $ARM -limit 10000 -json 2>/dev/null | python3 $HERE/p2_plan.py $POOL; }
brief(){ python3 -c 'import json,sys; d=json.load(sys.stdin); d.pop("queue"); print(d)'; }
say "Q4_P2_START arm $ARM budget ${BUDGET_H}h used $(used_h)h script $(sha256sum "$0" | cut -c1-12)"
end=$(( $(date +%s) + 96*3600 )); k=0
while :; do
  [ -e $O/drain ] && { say "Q4_P2_DRAINED (no new runs; resume = ctl.sh resume) $(plan | brief)"; exit 0; }
  if ! curl -sf -m 10 $URL/v1/models >/dev/null; then
    [ $((k % 10)) -eq 0 ] && say "Q4_P2_WAIT server $URL is down: nothing queued"
    k=$((k+1)); sleep 60; continue
  fi
  echo 1 >> $O/used_min; u=$(used_h)
  p=$(plan) || { say "Q4_P2_WARN planner failed"; sleep 60; continue; }
  if python3 -c "import sys; sys.exit(0 if float('$u') >= float('$BUDGET_H') else 1)"; then
    for id in $($A run ls -arm-name $ARM -limit 10000 -json 2>/dev/null | python3 -c "import json,sys; d=json.load(sys.stdin); r=d if isinstance(d,list) else d.get('runs',d); [print(x['id']) for x in r if x.get('state')=='queued']"); do $A run stop $id >/dev/null 2>&1; done
    [ $((k % 10)) -eq 0 ] && say "Q4_P2_BUDGET used ${u}h >= ${BUDGET_H}h; queued runs stopped; $(echo "$p" | brief)"
    [ "$(echo "$p" | python3 -c 'import json,sys; print(json.load(sys.stdin)["active"])')" = 0 ] && break
    k=$((k+1)); sleep 60; continue
  fi
  echo "$p" | python3 -c 'import json,sys; d=json.load(sys.stdin); [print(t+"\t"+k+"\t"+l) for t,k,l in d["queue"]]' | while IFS=$'\t' read -r t key ln; do
    out=$($A run start --arm $ARM --task "$t" --lane "$ln" --wall-s 3600 --capture-requests --idempotency-key "$key" 2>&1 | tail -1); say "Q4_P2_QUEUE $t $ln $key $out"
  done
  echo "$p" | python3 -c 'import json,sys; sys.exit(0 if json.load(sys.stdin)["done"] else 1)' && break
  [ $((k % 30)) -eq 29 ] && say "Q4_P2_PROGRESS used ${u}h $(echo "$p" | brief)"
  [ "$(date +%s)" -gt $end ] && { say "Q4_P2_FAIL 96h wall"; exit 1; }
  k=$((k+1)); sleep 60
done
say "Q4_P2_COVERAGE used $(used_h)h $(plan | brief)"
say "Q4_P2_DONE"
