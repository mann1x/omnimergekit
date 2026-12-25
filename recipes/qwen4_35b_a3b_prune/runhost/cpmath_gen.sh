#!/bin/bash
# bm-926 pass 2: generate the competitive-programming + math tier of the Qwen4-27B on-policy QAD corpus and turn it into
# token sequences. Run through corpus27.sh with CORPUS_TAG=cpmath (sets CO_DIR / CO_MODEL / ports / CORPUS_OUT):
#   CORPUS_TAG=cpmath corpus27.sh cpmath_gen.sh          (launch detached; rerun = resume: answered prompts are skipped)
# Steps: vLLM BF16 servers on both GPUs (servers.sh) -> 4 parts through gen_extra.sh (same generator call, sampler and
# 24,576-token cap as the run-8 corpus) -> servers stopped -> omk_qad.ids_corpus -> seqs.{cp,math}_{train,eval}.jsonl
# -> loop_cuts.py -> qad_cuts.auto.json. Prompts: build_cpmath_prompts.py (prompts_cpmath/). Drain: touch $CO_DIR/drain
# + `omk_qad.replay control --out $CO_DIR/cap_<part> drain` per part (= ctl.sh drain): in-flight requests finish, the
# generators exit, servers stop; rerun resumes. Markers CM_* in $CO_DIR/p1p3.log.
set -u
HERE=$(cd "$(dirname "$0")" && pwd); D=/mnt/sdc/ml/qwen4; O=${CO_DIR:?run through corpus27.sh}; L=$O/p1p3.log
PR=$D/prompts_cpmath; OUT=${CORPUS_OUT:?}; C=/mnt/sdc/omk-model-optimizer/code/omk-qwen4corpus; PYO=/srv/ml/envs/envs/omk-modelopt/bin/python
mkdir -p $O $OUT; say(){ echo "[$(date -u +%FT%TZ)] $*" >> $L; }
PARTS="cp_train|$PR/prompts.cp_train.jsonl|18
math_train|$PR/prompts.math_train.jsonl|18
cp_eval|$PR/prompts.cp_eval.jsonl|2
math_eval|$PR/prompts.math_eval.jsonl|2"
say "CM_START code=$(cat $C/COMMIT 2>/dev/null) model=$CO_MODEL"
bash $HERE/servers.sh start 0 1 || { say "CM_FAIL servers"; exit 1; }
say "CM_SERVERS_UP"
pids=""
while IFS='|' read -r t f n; do
  [ -s "$f" ] || { say "CM_FAIL prompts missing $f"; exit 1; }
  bash $HERE/gen_extra.sh $t $f $n & pids="$pids $!"
done <<< "$PARTS"
wait $pids
[ -e $O/drain ] && { bash $HERE/servers.sh stop 0 1; say "CM_DRAINED (rerun to resume)"; exit 0; }
bash $HERE/servers.sh stop 0 1; say "CM_SERVERS_STOPPED"
args=()
while IFS='|' read -r t f n; do args+=(--part "$t=$O/cap_$t=$f"); done <<< "$PARTS"
( cd $C && nice $PYO -m omk_qad.ids_corpus "${args[@]}" --out $OUT ) >> $OUT/build.log 2>&1 || { say "CM_FAIL ids_corpus (see $OUT/build.log)"; exit 1; }
say "CM_SEQS $(grep -a -c '' $OUT/seqs.*.jsonl | tr '\n' ' ')"
nice python3 $HERE/../loop_cuts.py --corpus $OUT --min-run 200 --max-period 4000 -o $OUT/qad_cuts.auto.json >> $OUT/build.log 2>&1 \
  && say "CM_DONE cuts $(python3 -c "import json;print(len(json.load(open('$OUT/qad_cuts.auto.json'))))" 2>/dev/null)" || say "CM_FAIL loop_cuts"
