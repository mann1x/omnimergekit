#!/bin/bash
# bm-926: what does quantizing ONLY the n-gram (engram) table cost? Each arm = the model (stock, or the pruned release
# with DROPMAP=...) with its table replaced in place by ngram_table_quant.py, forwarded teacher-forced over the held-out
# parts like dropmap_eval.sh: NLL and top-1 of the generated tokens against the unquantized model's map.
#   ngram_eval.sh GPU NAME=SPEC [NAME=SPEC ...]      e.g. tern=tern  tern_had=tern+had  q8=q8
#   SPEC "-" = no patch at all (the unpatched model: the reference map for STOCK= of dropmap_table.sh)
#   CPUS=a-b the cores of the map process (map.sh; two ngram_eval.sh side by side need two sets)
#   MODEL=DIR another checkpoint (default the stock 35B, see map.sh); NGOUT=DIR the output dir (default $T/ngram)
#   SPEC may hold @CAL, replaced by the calibration file (text train part, never the held-out parts):
#       tern_had_fit=tern+had+refit=@CAL:400000
# Out: $T/ngram/NAME (map dir), log $T/ngram/eval_gpu$G.log, lines NG_*.
# Drain at will: touch $O/drain (or SIGTERM this script): the running arm stops at its next sequence boundary with its
# sums saved (qwen4_expert_map state.json + map.npz), NG_DRAINED, exit 0, the GPU freed. Rerun = resume: an arm whose
# map.json is complete for its spec is skipped (NG_SKIP), an interrupted one continues from its last checkpoint (every
# 50 sequences, and at every drain; a SIGKILL loses at most the sequences since). The caller clears $O/drain.
set -u
G=${1:?gpu}; shift; Q=/mnt/sdc/ml/qwen4; T=${T:-$Q/ternary_v1}; HERE=$(dirname "$(readlink -f "$0")")
CAL=${CAL:-$Q/corpus_v1/seqs.p1_train.jsonl}; O=${NGOUT:-$T/ngram${DROPMAP:+_pruned}}; mkdir -p "$O"; L=$O/eval_gpu$G.log
say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$L"; }
trap 'touch "$O/drain"; say "NG_SIGTERM drain requested"' TERM
# a finished arm: map.json written (final save only) for this very spec, no sequence left
done_ok() {  # DIR SPEC
  python3 - "$1/map.json" "$1/state.json" "$2" <<'PY' 2>/dev/null
import json, sys
m = json.load(open(sys.argv[1])); s = json.load(open(sys.argv[2]))
want = None if sys.argv[3] == "-" else sys.argv[3]
spec = (m.get("patch") or {}).get("spec")
sys.exit(0 if spec == want and m["serial"] == s["serial"] and m["done"] == len(s["done"]) > 0 else 1)
PY
}
say "NG_START gpu $G arms: $* ${MODEL:+model $MODEL} ${DROPMAP:+drop map $DROPMAP} recipe $(cut -c1-40 "$HERE/COMMIT" 2>/dev/null)"
for arm in "$@"; do
  n=${arm%%=*}; spec=${arm#*=}; spec=${spec//@CAL/$CAL}
  [ -e "$O/drain" ] && { say "NG_DRAINED before $n"; exit 0; }
  M=$O/$n
  done_ok "$M/shard_0" "$spec" && { say "NG_SKIP $n already done (map.json complete)"; continue; }
  P="$HERE/../ngram_table_quant.py::$spec"; [ "$spec" = "-" ] && P=
  c0=$(cat "$M/shard_0/run.log" 2>/dev/null | wc -l)  # judge this run by its own lines only
  MAP=$M PATCH="$P" PARTS="${PARTS:-p2_eval p3_eval p3py_eval p1_eval pimg_eval}" \
    bash "$HERE/map.sh" start "$G" 0/1 || { say "NG_FAIL launch $n"; exit 1; }
  pid=$(cat "$M/shard_0/pid"); hwm=0; asked=0
  while kill -0 "$pid" 2>/dev/null; do  # the process's host peak (VmHWM, kB): the RAM a parallel run must budget
    h=$(awk '/^VmHWM/{print $2}' "/proc/$pid/status" 2>/dev/null); [ "${h:-0}" -gt "$hwm" ] && hwm=$h
    if [ -e "$O/drain" ] && [ $asked = 0 ]; then touch "$M/shard_0/drain"; asked=1; say "NG_DRAIN $n asked to stop at its next sequence"; fi
    sleep 5; done
  last=$(tail -n +$((c0 + 1)) "$M/shard_0/run.log" | grep -a -E '^QMAP_(DONE|DRAINED|ABORT)|^QPATCH_ABORT' | tail -1 | cut -c1-140)
  say "NG_END $n host_peak_gib $((hwm / 1048576)) $last | $(grep -a '^QPATCH_NGRAM' "$M/shard_0/run.log" | tail -1 | cut -c1-420)"
  case $last in
    QMAP_DRAINED*) say "NG_DRAINED in $n (resumes from its checkpoint)"; exit 0;;
    QMAP_DONE*) done_ok "$M/shard_0" "$spec" || { say "NG_STOP $n: QMAP_DONE but map.json incomplete"; exit 1; };;
    *) say "NG_STOP $n did not finish (killed? its last checkpoint stays, rerun resumes): $(tail -n +$((c0 + 1)) "$M/shard_0/run.log" | grep -a -E 'Error|Traceback' | tail -1 | cut -c1-200)"; exit 1;;
  esac
done
say "NG_DONE gpu $G"
