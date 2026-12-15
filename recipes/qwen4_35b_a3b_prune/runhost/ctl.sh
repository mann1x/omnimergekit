#!/bin/bash
# bm-919 on-policy corpus chain control: ctl.sh drain | stop | resume | status   (see onpolicy_p1p3.sh)
set -u
D=/mnt/sdc/ml/qwen4; O=$D/onpolicy; L=$O/p1p3.log; HERE=$(cd "$(dirname "$0")" && pwd)
OMK=${OMK:-/mnt/sdc/omk-model-optimizer/code/omk-qwen4corpus}; PY=/srv/ml/envs/envs/omk-modelopt/bin/python
pid=$(cat $O/p1p3.pid 2>/dev/null); alive(){ [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; }
case "${1:-status}" in
  drain) alive || { echo "not running"; exit 0; }
    touch $O/drain
    for c in $O/cap_*; do [ -d "$c" ] && [ -e "$c.lock" ] && ( cd $OMK && $PY -m omk_qad.replay control --out "$c" drain | head -1 ); done
    echo "DRAIN_REQUESTED: generators finish their in-flight requests, then the servers stop (CO_DRAINED in $L)";;
  stop) alive || { echo "not running"; exit 0; }
    [ "$(ps -o pgid= -p "$pid" | tr -d ' ')" = "$pid" ] || { echo "pid $pid is not its group leader: not killing"; exit 1; }
    touch $O/drain; kill -TERM -- -"$pid" && echo "STOPPED group $pid (in-flight requests are re-asked on resume)"
    for c in $O/cap_*; do [ -d "$c" ] && [ -e "$c.lock" ] && echo drain > "$c.control"; done;;  # side generators (gen_extra.sh) exit too
  resume) alive && { echo "already running (pid $pid)"; exit 0; }
    mkdir -p $O
    ( setsid nohup bash $HERE/onpolicy_p1p3.sh > $O/p1p3.nohup 2>&1 < /dev/null & ) > /dev/null 2>&1; echo "RESUMED (log $L)";;
  status) alive && echo "RUNNING pid $pid" || echo "NOT RUNNING"; tail -4 $L 2>/dev/null
    for c in $O/cap_*.state.json; do [ -e "$c" ] && python3 -c "
import json,sys; d=json.load(open('$c')); print('$(basename $c .state.json)', d['status'], 'rows', d['rows'], d['counts'], 'inflight', len(d['inflight']))"; done
    for p in 8330 8331; do curl -s -m 5 http://127.0.0.1:$p/metrics 2>/dev/null | awk -v p=$p '/^vllm:num_requests_(running|waiting)|^vllm:generation_tokens_total/ {printf "%s %s=%s  ", p, $1, $2} END {print ""}' | cut -c1-300; done;;
  *) echo "usage: ctl.sh drain|stop|resume|status"; exit 2;;
esac
