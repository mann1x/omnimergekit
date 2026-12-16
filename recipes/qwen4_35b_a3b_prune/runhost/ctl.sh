#!/bin/bash
# bm-919 Qwen4-35B-A3B on-policy corpus control:   ctl.sh status | drain | stop | resume
#   drain   lose nothing: replay generators finish their in-flight requests and exit; P2 queues nothing new and the
#           automaticum endpoint is paused (every run held, continues on resume); then both servers stop. Minutes.
#   stop    immediate: generators and servers are killed, P2 stops queueing and its endpoint is paused first (2 min wait;
#           if that times out the running runs fail and are re-queued on resume). In-flight replay requests are re-asked.
#   resume  servers up (servers.sh), replay parts restarted where they were (gens.sh), endpoint resumed, P2 chain restarted.
#   status  servers, per-part counts, P2 plan.
# Components: servers.sh (pid files server_gpuN.pid), gens.sh + gen_extra.sh (cap_*.pid), p2_chain.sh (onpolicy_p2/p2.pid).
set -u
D=/mnt/sdc/ml/qwen4; O=${CO_DIR:-$D/onpolicy}; O2=${CO_P2_DIR:-$D/onpolicy_p2}; L=$O/p1p3.log; PB=${CO_PORT_BASE:-8330}; HERE=$(cd "$(dirname "$0")" && pwd)
OMK=${OMK:-/mnt/sdc/omk-model-optimizer/code/omk-qwen4corpus}; PY=/srv/ml/envs/envs/omk-modelopt/bin/python
export AUTOMATICUM_CONFIG=/mnt/sdc/automaticum/config; A=/mnt/sdc/automaticum/bin/automaticum; EP=${CO_EP:-qwen4-35b-bf16-vllm-g1-8331}
ARM=${CO_ARM:-qwen4-35b-bf16-vllm-onpolicy}
gen_pids(){ for f in $O/cap_*.pid; do [ -e "$f" ] || continue; p=$(cat $f); kill -0 "$p" 2>/dev/null && case "$(ps -o args= -p "$p")" in *"omk_qad.replay generate"*) echo "$p";; esac; done; }
p2_alive(){ p=$(cat $O2/p2.pid 2>/dev/null); [ -n "$p" ] && kill -0 "$p" 2>/dev/null; }
p2_active(){ ( cd /mnt/sdc/automaticum/repo && $A run ls -arm-name $ARM -limit 10000 -json 2>/dev/null ) | python3 -c "import json,sys; d=json.load(sys.stdin); r=d if isinstance(d,list) else d.get('runs',d); print(sum(1 for x in r if x.get('state') in ('queued','running','held')))" 2>/dev/null || echo 0; }
hold_p2(){  # $1 = pause timeout
  mkdir -p $O2; touch $O2/drain
  [ "$(p2_active)" = 0 ] && { echo "P2: no active runs"; return 0; }
  ( cd /mnt/sdc/automaticum/repo && $A endpoint pause $EP --wait --timeout $1 ); rc=$?
  [ $rc = 0 ] && { touch $O2/endpoint_paused; echo "P2: endpoint paused, runs held"; return 0; }
  echo "P2: endpoint pause rc=$rc"; return $rc; }
case "${1:-status}" in
  drain)
    touch $O/drain
    for c in $O/cap_*; do [ -d "$c" ] && [ -e "$c.lock" ] && ( cd $OMK && $PY -m omk_qad.replay control --out "$c" drain | head -1 ); done
    hold_p2 30m || { ( cd /mnt/sdc/automaticum/repo && $A endpoint resume $EP --wait --timeout 5m ); echo "DRAIN_INCOMPLETE: P2 runs could not be held; endpoint resumed, servers left up (generators still drain)"; exit 1; }
    for i in $(seq 1 180); do [ -z "$(gen_pids)" ] && break; sleep 10; done
    [ -z "$(gen_pids)" ] || { echo "DRAIN_INCOMPLETE: generators still have requests in flight after 30 min; servers left up"; exit 1; }
    bash $HERE/servers.sh stop && echo "DRAINED (resume: ctl.sh resume)";;
  stop)
    touch $O/drain; hold_p2 2m || echo "P2 runs not held: they will fail and be re-queued on resume"
    for c in $O/cap_*; do [ -d "$c" ] && [ -e "$c.lock" ] && echo drain > "$c.control"; done
    for p in $(gen_pids); do kill -TERM "$p"; done
    bash $HERE/servers.sh stop && echo "STOPPED (in-flight replay requests are re-asked on resume)";;
  resume)
    bash $HERE/servers.sh start || { echo "RESUME_FAIL servers"; exit 1; }
    bash $HERE/gens.sh start
    if [ -e $O2/endpoint_paused ]; then ( cd /mnt/sdc/automaticum/repo && $A endpoint resume $EP --wait --timeout 10m ) && rm -f $O2/endpoint_paused || { echo "RESUME_FAIL endpoint resume (runs stay held; rerun ctl.sh resume)"; exit 1; }; fi
    if [ -e $O2/p2.log ] && ! grep -q "Q4_P2_DONE" $O2/p2.log && ! p2_alive; then ( setsid nohup bash $HERE/${CO_WRAP:-}p2_chain.sh > $O2/p2.nohup 2>&1 < /dev/null & ) > /dev/null 2>&1; echo "P2 chain restarted"; fi
    echo "RESUMED";;
  status)
    for g in 0 1; do curl -sf -m 5 http://127.0.0.1:$((PB + g))/v1/models >/dev/null && echo "server gpu$g UP (pid $(cat $O/server_gpu$g.pid 2>/dev/null))" || echo "server gpu$g DOWN"; done
    echo "generators running: $(gen_pids | wc -l)"; tail -3 $L 2>/dev/null | cut -c1-200
    for c in $O/cap_*.state.json; do [ -e "$c" ] && python3 -c "
import json; d=json.load(open('$c')); print('$(basename $c .state.json)', d['status'], 'rows', d['rows'], d['counts'], 'inflight', len(d['inflight']))"; done
    p2_alive && echo "P2 chain RUNNING" || echo "P2 chain not running"; [ -e $O2/endpoint_paused ] && echo "P2 endpoint PAUSED (runs held)"
    [ -e $O2/p2_pool.txt ] && ( cd /mnt/sdc/automaticum/repo && $A run ls -arm-name $ARM -limit 10000 -json 2>/dev/null | KEY_PREFIX=${KEY_PREFIX:-bm919-p2} python3 $HERE/p2_plan.py $O2/p2_pool.txt | python3 -c 'import json,sys; d=json.load(sys.stdin); d.pop("queue"); print("P2", d)' ); tail -1 $O2/p2.log 2>/dev/null | cut -c1-200;;
  *) echo "usage: ctl.sh status|drain|stop|resume"; exit 2;;
esac
