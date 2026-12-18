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
# Out: $T/ngram/NAME (map dir), log $T/ngram/eval_gpu$G.log, lines NG_*. Resumable; drain: touch $T/ngram/drain.
set -u
G=${1:?gpu}; shift; Q=/mnt/sdc/ml/qwen4; T=${T:-$Q/ternary_v1}; HERE=$(dirname "$(readlink -f "$0")")
CAL=${CAL:-$Q/corpus_v1/seqs.p1_train.jsonl}; O=${NGOUT:-$T/ngram${DROPMAP:+_pruned}}; mkdir -p "$O"; L=$O/eval_gpu$G.log
say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$L"; }
say "NG_START gpu $G arms: $* ${MODEL:+model $MODEL} ${DROPMAP:+drop map $DROPMAP} recipe $(cut -c1-40 "$HERE/COMMIT" 2>/dev/null)"
for arm in "$@"; do
  n=${arm%%=*}; spec=${arm#*=}; spec=${spec//@CAL/$CAL}
  [ -e "$O/drain" ] && { say "NG_DRAINED before $n"; exit 0; }
  M=$O/$n
  grep -a -q '^QMAP_DONE' "$M/shard_0/run.log" 2>/dev/null && { say "NG_SKIP $n already done"; continue; }
  P="$HERE/../ngram_table_quant.py::$spec"; [ "$spec" = "-" ] && P=
  MAP=$M PATCH="$P" PARTS="${PARTS:-p2_eval p3_eval p3py_eval p1_eval pimg_eval}" \
    bash "$HERE/map.sh" start "$G" 0/1 || { say "NG_FAIL launch $n"; exit 1; }
  pid=$(cat "$M/shard_0/pid"); hwm=0
  while kill -0 "$pid" 2>/dev/null; do  # the process's host peak (VmHWM, kB): the RAM a parallel run must budget
    h=$(awk '/^VmHWM/{print $2}' "/proc/$pid/status" 2>/dev/null); [ "${h:-0}" -gt "$hwm" ] && hwm=$h; sleep 20; done
  say "NG_END $n host_peak_gib $((hwm / 1048576)) $(grep -a -E '^QMAP_(DONE|DRAINED|ABORT)|^QPATCH_ABORT' "$M/shard_0/run.log" | tail -1 | cut -c1-140) | $(grep -a '^QPATCH_NGRAM' "$M/shard_0/run.log" | tail -1 | cut -c1-420)"
  grep -a -q '^QMAP_DONE' "$M/shard_0/run.log" || { say "NG_STOP $n did not finish: $(grep -a -E 'Error|Traceback' "$M/shard_0/run.log" | tail -1 | cut -c1-200)"; exit 1; }
done
say "NG_DONE gpu $G"
