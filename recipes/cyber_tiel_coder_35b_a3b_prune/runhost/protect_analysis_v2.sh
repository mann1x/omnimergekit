#!/bin/bash
# Protect analysis v2 = step 1 (owner 2026-12-02 "use MPE"): the v1 corpus (CWEval + CyberMetric/WMDP + Cybench PASS) PLUS
# the MultiPL-E code delta (humaneval/mbpp x cpp/go/js, mpe_delta_chain.sh) and the mbpp_full v2 py delta, then the same
# 35B tc map (halves A/B in one run) + protect_report. Everything goes to $P/v2 (v1 artifacts untouched, never overwritten).
# Gate: mpe_delta_chain.log MPE_DONE; port free; GPU1 <= 20 GB.
# Launch: setsid nohup bash protect_analysis_v2.sh > $P/v2/protect_analysis_v2.log 2>&1 < /dev/null & echo $! > $P/v2/pa2.pid
set -uo pipefail
D=/mnt/sdc/ml/cybertiel; P=$D/protect; V=$P/v2; REPO=/srv/ml/repos/omnimergekit; RD=$REPO/recipes/cyber_tiel_coder_35b_a3b_prune
PYT=/srv/ml/envs/envs/omk-modelopt/bin/python; PYO=/srv/ml/envs/envs/omnimergekit/bin/python
SRC=/mnt/sdc/ml/models/Huihui-Ornith-1.5-35B-A3B-abliterated; TPL=$RD/templates/cybertiel_sharp_v22.5.0_from_gguf.jinja
CORPUS=$V/protect_corpus_v2.jsonl; MAP=$V/competence_protect_35b_halves_v2.json
mkdir -p $V; ts(){ date -u +%FT%TZ; }
echo "[$(ts)] PA2_ARMED pid $$ repo $(git -C $REPO rev-parse --short HEAD)"
grep -q MPE_DONE $D/mpe_delta_chain.log || { echo "[$(ts)] PA2_GATE_FAIL no MPE_DONE"; exit 1; }
used=$(nvidia-smi -i 1 --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
[ -n "$used" ] && [ "$used" -le 20480 ] || { echo "[$(ts)] PA2_GPU_FAIL GPU1 has ${used:-?} MiB used (> 20 GB)"; exit 1; }
echo "[$(ts)] PA2_GPU_OK GPU1 ${used} MiB"
export CUDA_VISIBLE_DEVICES=1
if [ ! -s $CORPUS ]; then
  taskset -c 0-15 $PYT $RD/build_protect_corpus.py --cweval-root $D/eval_cweval --cyber-root $D/eval_cyber --cweval-repo /srv/ml/repos/CWEval \
    --cybench-jsonl $D/neuromancer/cyber_s123_full.jsonl --mpe-root $D/eval_mpe --mbpp-root $D/eval_mpe \
    --tok $SRC --template $TPL --out $CORPUS > $V/corpus.log 2>&1 || { echo "[$(ts)] PA2_CORPUS_FAIL"; exit 1; }
fi
echo "[$(ts)] PA2_CORPUS $(wc -l < $CORPUS) rows sha $(sha256sum $CORPUS | cut -c1-16)"
if [ ! -s $MAP ]; then
  echo "[$(ts)] PA2_MAP_START"
  taskset -c 0-15 $PYT $REPO/gemma4/neuron_analysis/expert_neuron_analysis_v5_targeted.py --model $SRC --device cuda:0 --corpus $CORPUS \
    --corpus-cat-field bench_half --tc-only --checkpoint-every 25 --out $MAP > $V/map.log 2>&1 || { echo "[$(ts)] PA2_MAP_FAIL (see $V/map.log)"; exit 1; }
fi
echo "[$(ts)] PA2_MAP_DONE $(stat -c %s $MAP) bytes"
OUT=$V/report; [ -e $OUT/protect_report.md ] && OUT=$V/report_$(date -u +%Y%m%dT%H%M%SZ)
taskset -c 0-15 $PYO $RD/protect_report.py --map $MAP --drop coder=$D/results/drop_map_184e_cybertiel_coder_tc.json \
  --drop neuromancer=$D/neuromancer/drop_map_184e_neuromancer_full.json --corpus-stats $CORPUS.stats.json --out-dir $OUT > $V/report.log 2>&1 \
  || { echo "[$(ts)] PA2_REPORT_FAIL (see $V/report.log)"; exit 1; }
echo "[$(ts)] PA2_REPORT $(tail -1 $V/report.log)"
echo "[$(ts)] PA2_DONE $OUT/protect_report.md"
