#!/bin/bash
# bm-919: the replay parts of the Qwen4-35B-A3B on-policy corpus (P1 conversations, P3 code incl. Python, image part).
#   gens.sh start    start every part that is not running (gen_extra.sh each; a finished part exits in seconds: every
#                    answered prompt is skipped) and one watcher (gens.sh watch)
#   gens.sh watch    wait until no generator runs; when every part is done: CO_DONE, and the GPU0 server is stopped
#                    (P2 uses only :8331) unless $O/keep_gpu0 exists
# Parts (same prompt files as v6 / the Coder + owner 2026-12-15 12:12: Python and images). 40 + 16 concurrent requests on
# two servers of 20 sequences each (the rest waits in the servers' queues).
# CO_* env (set by corpus27.sh) point the same script at another teacher: CO_DIR, CO_P2_DIR, CO_MODEL, CO_NAME, CO_PORT_BASE, CO_ARM, CO_EP.
set -u
D=/mnt/sdc/ml/qwen4; O=${CO_DIR:-$D/onpolicy}; L=$O/p1p3.log; HERE=$(cd "$(dirname "$0")" && pwd)
P=/mnt/sdc/omk-model-optimizer/runs/v6_onpolicy; Q=$D/prompts
PARTS="p1_train|$P/prompts.v2.train.jsonl|16
p3_train|$P/prompts.code.train.jsonl|16
p1_eval|$P/prompts.v2.eval.jsonl|4
p3_eval|$P/prompts.code.eval.jsonl|4
p3py_train|$Q/prompts.code_python.train.jsonl|4
p3py_eval|$Q/prompts.code_python.eval.jsonl|2
pimg_train|$Q/prompts.image.train.jsonl|4
pimg_eval|$Q/prompts.image.eval.jsonl|2"
say(){ echo "[$(date -u +%FT%TZ)] $*" >> $L; }
running(){ p=$(cat $O/cap_$1.pid 2>/dev/null); [ -n "$p" ] && kill -0 "$p" 2>/dev/null && case "$(ps -o args= -p "$p")" in *"omk_qad.replay generate"*) true;; *) false;; esac; }
complete(){ python3 - "$O/cap_$1.state.json" "$2" <<'PY'
import json, sys
try: d = json.load(open(sys.argv[1]))
except Exception: sys.exit(1)
rows = sum(1 for l in open(sys.argv[2]) if l.strip()); c = d.get("counts", {})
ok = sum(v for k, v in c.items() if k.startswith("finish:")) + c.get("skipped", 0)
sys.exit(0 if d.get("status") == "done" and ok >= rows and not c.get("error") else 1)
PY
}
case "${1:-}" in
  start)
    rm -f $O/drain
    echo "$PARTS" | while IFS='|' read -r t f n; do
      running $t && { echo "$t already running"; continue; }
      ( setsid nohup bash $HERE/gen_extra.sh $t $f $n > $O/extra_$t.nohup 2>&1 < /dev/null & ) > /dev/null 2>&1; echo "$t started"
    done
    w=$(cat $O/gens_watch.pid 2>/dev/null); [ -n "$w" ] && kill -0 "$w" 2>/dev/null || ( setsid nohup bash $HERE/gens.sh watch > $O/gens_watch.nohup 2>&1 < /dev/null & ) > /dev/null 2>&1;;
  watch)
    echo $$ > $O/gens_watch.pid; sleep 60
    while :; do any=0; for t in $(echo "$PARTS" | cut -d'|' -f1); do running $t && any=1; done; [ $any = 0 ] && break; sleep 30; done
    [ -e $O/drain ] && { say "CO_DRAINED generators (resume: ctl.sh resume)"; exit 0; }
    bad=""; while IFS='|' read -r t f n; do complete $t $f || bad="$bad $t"; done <<< "$PARTS"
    [ -n "$bad" ] && { say "CO_FAIL parts not complete:$bad (rerun: ctl.sh resume)"; exit 1; }
    say "CO_DONE replay parts (P1, P3, P3 Python, images)"
    [ -e $O/keep_gpu0 ] || { bash $HERE/servers.sh stop 0 >> $O/gens_watch.nohup 2>&1; say "CO_GPU0_FREE (P2 continues on :8331)"; };;
  *) echo "usage: gens.sh start|watch"; exit 2;;
esac
