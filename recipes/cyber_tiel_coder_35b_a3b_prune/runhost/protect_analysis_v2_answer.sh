#!/bin/bash
# Protect v2, ANSWER-ONLY tc: same v2 corpus (protect_analysis_v2.sh), whole rows forwarded, but only tokens after the last
# "<|im_start|>assistant\n" counted (--corpus-score-after). Reason: prompt tokens are 70-80 % of code rows and 98 % of MCQ rows
# and are formatted alike for delta and agree, diluting the delta-vs-control contrast. Output $P/v2/answer_only.
set -uo pipefail
D=/mnt/sdc/ml/cybertiel; V=$D/protect/v2; A=$V/answer_only; REPO=/srv/ml/repos/omnimergekit; RD=$REPO/recipes/cyber_tiel_coder_35b_a3b_prune
PYT=/srv/ml/envs/envs/omk-modelopt/bin/python; PYO=/srv/ml/envs/envs/omnimergekit/bin/python
SRC=/mnt/sdc/ml/models/Huihui-Ornith-1.5-35B-A3B-abliterated; CORPUS=$V/protect_corpus_v2.jsonl; MAP=$A/competence_protect_35b_halves_v2_answer.json
mkdir -p $A; ts(){ date -u +%FT%TZ; }
echo "[$(ts)] PA2A_ARMED pid $$ repo $(git -C $REPO rev-parse --short HEAD) corpus $(sha256sum $CORPUS | cut -c1-16)"
used=$(nvidia-smi -i 1 --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
[ -n "$used" ] && [ "$used" -le 20480 ] || { echo "[$(ts)] PA2A_GPU_FAIL GPU1 ${used:-?} MiB"; exit 1; }
export CUDA_VISIBLE_DEVICES=1
if [ ! -s $MAP ]; then
  taskset -c 0-15 $PYT $REPO/gemma4/neuron_analysis/expert_neuron_analysis_v5_targeted.py --model $SRC --device cuda:0 --corpus $CORPUS \
    --corpus-cat-field bench_half --tc-only --corpus-score-after $'<|im_start|>assistant\n' --checkpoint-every 25 --out $MAP > $A/map.log 2>&1 \
    || { echo "[$(ts)] PA2A_MAP_FAIL (see $A/map.log)"; exit 1; }
fi
echo "[$(ts)] PA2A_MAP_DONE $(stat -c %s $MAP) bytes; $(grep -m1 'score_after=' $A/map.log)"
OUT=$A/report; [ -e $OUT/protect_report.md ] && OUT=$A/report_$(date -u +%Y%m%dT%H%M%SZ)
taskset -c 0-15 $PYO $RD/protect_report.py --map $MAP --drop coder=$D/results/drop_map_184e_cybertiel_coder_tc.json \
  --drop neuromancer=$D/neuromancer/drop_map_184e_neuromancer_full.json --corpus-stats $CORPUS.stats.json --out-dir $OUT > $A/report.log 2>&1 \
  || { echo "[$(ts)] PA2A_REPORT_FAIL (see $A/report.log)"; exit 1; }
echo "[$(ts)] PA2A_REPORT $(tail -1 $A/report.log)"
echo "[$(ts)] PA2A_DONE $OUT/protect_report.md"
