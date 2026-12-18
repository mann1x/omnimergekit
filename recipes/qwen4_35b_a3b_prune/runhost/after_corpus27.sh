#!/bin/bash
# bm-926: what follows the 27B on-policy corpus generation. Run through corpus27.sh (it needs the CO_* env):
#   corpus27.sh after_corpus27.sh [GRACE_MIN]
#   1) wait for CO_DONE (replay parts) and Q4_P2_DONE (agentic part)
#   2) stop queued agentic runs, give running ones GRACE_MIN (default 20) minutes, stop the rest; stop both servers
#   3) corpus_build.sh -> $Q/corpus_27b_v1 (token sequences of every part), vision check of the image answers,
#      corpus card $Q/corpus_27b_v1/card.md  = the QAD corpus gate (owner approval before any cache or training)
# Resumable (every step skips when its output exists). Drain: touch $Q/after_corpus27.drain. Lines AC27_*.
set -u
: "${CO_DIR:?run through corpus27.sh}" "${CO_P2_DIR:?}" "${CO_ARM:?}"
GRACE=${1:-20}; Q=/mnt/sdc/ml/qwen4; HERE=$(dirname "$(readlink -f "$0")"); T=${CORPUS_TAG:+_$CORPUS_TAG}
L=$Q/after_corpus27$T.log; C=${CORPUS_OUT:-$Q/corpus_27b_v1}   # CORPUS_TAG (corpus27.sh): another regen's own log + dir
A=/mnt/sdc/automaticum/bin/automaticum; export AUTOMATICUM_CONFIG=/mnt/sdc/automaticum/config
say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$L"; }
drained() { [ -e $Q/after_corpus27$T.drain ] && { say "AC27_DRAINED at $1"; exit 0; }; }
states() { (cd /mnt/sdc/automaticum/repo && $A run ls -arm-name "$CO_ARM" -limit 10000 -json 2>/dev/null) | python3 -c "
import json,sys,collections
d=json.load(sys.stdin); r=d if isinstance(d,list) else d.get('runs',d); w=sys.argv[1]
if w=='count': print(json.dumps(dict(collections.Counter(str(x.get('verdict') or x.get('state')) for x in r))))
else: [print(x['id']) for x in r if x.get('state')==w]" "$1"; }
stop_runs() { for id in $(states "$1"); do (cd /mnt/sdc/automaticum/repo && $A run stop "$id" >/dev/null 2>&1); done; }
say "AC27_START grace ${GRACE} min recipe $(cut -c1-40 "$HERE/COMMIT" 2>/dev/null)"
if [ ! -e "$CO_P2_DIR/runs_closed" ]; then
  while :; do
    drained "wait for the parts"
    a=0; b=0; grep -a -q 'CO_DONE' "$CO_DIR/p1p3.log" 2>/dev/null && a=1; grep -a -q 'Q4_P2_DONE' "$CO_P2_DIR/p2.log" 2>/dev/null && b=1
    [ $a = 1 ] && [ $b = 1 ] && break
    f=$(grep -a -h 'CO_FAIL\|CO_SERVER_FAIL\|Q4_P2_FAIL' "$CO_DIR/p1p3.log" "$CO_P2_DIR/p2.log" 2>/dev/null | tail -1)
    [ -n "$f" ] && [ ! -e "$Q/after_corpus27$T.seen_fail" ] && { say "AC27_WARN a part reported a failure (rerun: corpus27.sh ctl.sh resume): $(echo "$f" | cut -c1-200)"; touch "$Q/after_corpus27$T.seen_fail"; }
    sleep 60
  done
  say "AC27_PARTS_DONE $(states count)"
  stop_runs queued
  for i in $(seq 1 "$GRACE"); do [ -z "$(states running)" ] && break; drained "grace"; sleep 60; done
  stop_runs running; sleep 20
  say "AC27_RUNS_CLOSED $(states count)"; touch "$CO_P2_DIR/runs_closed"
fi
drained "server stop"
bash "$HERE/servers.sh" stop 2>&1 | tail -2 | tee -a "$L"
if ! grep -a -q 'AC27_CORPUS_DONE' "$L"; then
  drained "corpus build"
  bash "$HERE/corpus_build.sh" "$C" > /dev/null 2>&1; rc=$?
  tail -4 "$C/build.log" | cut -c1-400 | tee -a "$L"
  [ $rc -eq 0 ] && grep -a -q 'CB_DONE' <(tail -1 "$C/build.log") || { say "AC27_STOP corpus build rc=$rc"; exit 1; }
  for sp in eval train; do
    python3 -I "$HERE/../image_score.py" --cap "$CO_DIR/cap_pimg_$sp" --rowmap $Q/prompts/prompts.image.train.rowmap.jsonl --split $sp \
      -o "$C/vision_$sp.json" 2>&1 | tail -1 | tee -a "$L"
  done
  python3 "$HERE/../corpus_card.py" --corpus "$C" --vision "$C/vision_eval.json" --vision-train "$C/vision_train.json" \
    --title "Qwen4-27B-A3B-Coder on-policy corpus (QAD), ${CORPUS_TITLE:-corpus_27b_v1}" \
    $([ -s "$C/card_notes.md" ] && echo --note "$C/card_notes.md") -o "$C/card.md" 2>&1 | tail -1 | tee -a "$L"
  say "AC27_CORPUS_DONE $(grep -a -c '' "$C"/seqs.*.jsonl | sed 's|.*/seqs\.||' | tr '\n' ' ')"
fi
say "AC27_DONE corpus $C, card $C/card.md"
