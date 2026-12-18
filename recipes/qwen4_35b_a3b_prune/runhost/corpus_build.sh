#!/bin/bash
# bm-919 Qwen4 on-policy corpus -> token sequences + card numbers. CPU only (no GPU, no server needed).
#   corpus_build.sh [OUT]      default OUT=/mnt/sdc/ml/qwen4/corpus_v1; P2_ONLY=1 rebuilds only the agentic part
# Replay parts: exact ids from the captures (omk_qad.ids_corpus). P2: PASS runs' request archives, re-rendered with
# the reference encoding and checked against the server's token counts (omk_qad.ids_trajectory); held-out runs by
# (CO_DIR / CO_ARM / CO_MODEL, set by corpus27.sh, build another teacher's corpus: corpus27.sh corpus_build.sh OUT)
# p2_extract.py. Safe to re-run: every step rewrites its own outputs; nothing upstream is modified.
set -u
OUT=${1:-/mnt/sdc/ml/qwen4/corpus_v1}
Q=/mnt/sdc/ml/qwen4; O=${CO_DIR:-$Q/onpolicy}; C=/mnt/sdc/omk-model-optimizer/code/omk-qwen4corpus
V6=/mnt/sdc/omk-model-optimizer/runs/v6_onpolicy; PR=$Q/prompts
HERE=$(dirname "$(readlink -f "$0")")
PYO=/srv/ml/envs/envs/omk-modelopt/bin/python; PYT=/mnt/sdc/envs/vllm-qwen4/bin/python
ARM=${ARM:-${CO_ARM:-qwen4-35b-bf16-vllm-onpolicy}}; MODEL=${CO_MODEL:-/mnt/sdc/ml/models/Qwen4-35B-A3B}
mkdir -p "$OUT"; L=$OUT/build.log
say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$L"; }
say "CB_START out=$OUT code=$(cat $C/COMMIT) recipe=$(cat $HERE/COMMIT 2>/dev/null)"
PARTS=()
for spec in "p1_train=$V6/prompts.v2.train.jsonl" "p1_eval=$V6/prompts.v2.eval.jsonl" \
            "p3_train=$V6/prompts.code.train.jsonl" "p3_eval=$V6/prompts.code.eval.jsonl" \
            "p3py_train=$PR/prompts.code_python.train.jsonl" "p3py_eval=$PR/prompts.code_python.eval.jsonl" \
            "pimg_train=$PR/prompts.image.train.jsonl" "pimg_eval=$PR/prompts.image.eval.jsonl"; do
  n=${spec%%=*}; p=${spec#*=}
  [ -f "$p" ] || { say "CB_FAIL prompts missing: $p"; exit 1; }
  [ -d "$O/cap_$n" ] || { say "CB_FAIL capture missing: $O/cap_$n"; exit 1; }
  PARTS+=(--part "$n=$O/cap_$n=$p")
done
if [ -n "${P2_ONLY:-}" ]; then
  say "CB_REPLAY_KEPT (P2_ONLY: the replay sequence files are not rewritten, e.g. while a map reads them)"
else
  cd "$C" && nice taskset -c 24-31 "$PYO" -m omk_qad.ids_corpus "${PARTS[@]}" --out "$OUT" >> "$L" 2>&1 \
    || { say "CB_FAIL ids_corpus rc=$?"; exit 1; }
  say "CB_REPLAY_DONE $(grep -a -c '' "$OUT"/seqs.*.jsonl | tr '\n' ' ')"
fi
nice python3 "$HERE/p2_extract.py" --arm "$ARM" ${P2_SINCE:+--since "$P2_SINCE"} --difficulty "$V6/task_difficulty_20261202.txt" --out "$OUT/p2" \
  >> "$L" 2>&1; rc=$?
[ $rc -eq 0 ] || say "CB_WARN p2_extract rc=$rc (see log)"
for sp in train eval; do
  [ -s "$OUT/p2/runs.$sp.tsv" ] || { say "CB_P2 $sp: no runs listed"; continue; }
  nice taskset -c 24-31 "$PYT" -I "$C/omk_qad/ids_trajectory.py" --model "$MODEL" \
    --runs "$OUT/p2/runs" --tasks "$OUT/p2/runs.$sp.tsv" --part "p2_$sp" --out "$OUT/seqs.p2_$sp.jsonl" \
    > "$OUT/p2/traj_$sp.log" 2>&1; rc=$?
  [ $rc -eq 0 ] || { say "CB_FAIL ids_trajectory $sp rc=$rc (see $OUT/p2/traj_$sp.log)"; exit 1; }
  say "CB_P2 $sp $(grep -a TRAJ_DONE "$OUT/p2/traj_$sp.log" | tail -1 | cut -c1-600)"
done
say "CB_DONE $OUT"
