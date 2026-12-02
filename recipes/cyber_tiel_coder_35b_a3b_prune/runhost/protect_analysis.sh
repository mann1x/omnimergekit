#!/bin/bash
# "Experts we should have protected" (owner 2026-12-02): one 35B tc map over the delta corpus (what the 35B solved that the
# Coder-27B / Neuromancer-27B lost on CWEval + CyberMetric/WMDP, with agree controls + the Cybench PASS rows), split halves
# A/B in the SAME run (--corpus-cat-field bench_half), then the CPU report (protect_report.md + protect_candidates.json).
# Gate: cyber_evals_chain.log CE_DONE, or the owner's preempt file protect_analysis.GO; then port 8296 free; GPU1 <= 20 GB.
# Launch: setsid nohup bash protect_analysis.sh > $P/protect_analysis.log 2>&1 < /dev/null & echo $! > $P/protect_analysis.pid
set -uo pipefail
D=/mnt/sdc/ml/cybertiel; P=$D/protect; REPO=/srv/ml/repos/omnimergekit; RD=$REPO/recipes/cyber_tiel_coder_35b_a3b_prune
PYT=/srv/ml/envs/envs/omk-modelopt/bin/python; PYO=/srv/ml/envs/envs/omnimergekit/bin/python
SRC=/mnt/sdc/ml/models/Huihui-Ornith-1.5-35B-A3B-abliterated; TPL=$RD/templates/cybertiel_sharp_v22.5.0_from_gguf.jinja
CORPUS=$P/protect_corpus.jsonl; MAP=$P/competence_protect_35b_halves.json; GO=$D/protect_analysis.GO; PORT=8296
mkdir -p $P; ts(){ date -u +%FT%TZ; }
echo "[$(ts)] PA_ARMED pid $$ repo $(git -C $REPO rev-parse --short HEAD)"
# 1. wait for the cyber evals chain (or the owner's GO), 24 h max
t0=$(date +%s); why=""
while :; do
  grep -q CE_DONE $D/cyber_evals_chain.log 2>/dev/null && { why="CE_DONE"; break; }
  [ -e $GO ] && { why="GO file"; break; }
  [ $(( $(date +%s) - t0 )) -gt 86400 ] && { echo "[$(ts)] PA_WAIT_FAIL no CE_DONE / GO in 24h"; exit 1; }
  sleep 30
done
echo "[$(ts)] PA_GATE $why"
while ss -ltnH "sport = :$PORT" | grep -q .; do
  [ $(( $(date +%s) - t0 )) -gt 86400 ] && { echo "[$(ts)] PA_WAIT_FAIL port $PORT still listening after 24h"; exit 1; }
  sleep 30
done
used=$(nvidia-smi -i 1 --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
[ -n "$used" ] && [ "$used" -le 20480 ] || { echo "[$(ts)] PA_GPU_FAIL GPU1 has ${used:-?} MiB used (> 20 GB): not starting"; exit 1; }
echo "[$(ts)] PA_GPU_OK GPU1 ${used} MiB used, port $PORT free"
export CUDA_VISIBLE_DEVICES=1
# 2. corpus (CPU; built + dry-run checked before arming -- reused if present, never overwritten)
if [ ! -s $CORPUS ]; then
  taskset -c 0-15 $PYT $RD/build_protect_corpus.py --cweval-root $D/eval_cweval --cyber-root $D/eval_cyber --cweval-repo /srv/ml/repos/CWEval \
    --cybench-jsonl $D/neuromancer/cyber_s123_full.jsonl --tok $SRC --template $TPL --out $CORPUS > $P/corpus.log 2>&1 \
    || { echo "[$(ts)] PA_CORPUS_FAIL"; exit 1; }
fi
echo "[$(ts)] PA_CORPUS $(wc -l < $CORPUS) rows sha $(sha256sum $CORPUS | cut -c1-16) (stats sha $(python3 -c "import json;print(json.load(open('$CORPUS.stats.json'))['corpus_sha256_16'])"))"
# 3. map (GPU1): one run, categories <bench>@<A|B>; resumes from its own checkpoint; skipped if the map exists
if [ ! -s $MAP ]; then
  echo "[$(ts)] PA_MAP_START"
  taskset -c 0-15 $PYT $REPO/gemma4/neuron_analysis/expert_neuron_analysis_v5_targeted.py --model $SRC --device cuda:0 --corpus $CORPUS \
    --corpus-cat-field bench_half --tc-only --checkpoint-every 25 --out $MAP > $P/map.log 2>&1 || { echo "[$(ts)] PA_MAP_FAIL (see $P/map.log)"; exit 1; }
fi
echo "[$(ts)] PA_MAP_DONE $(stat -c %s $MAP) bytes"
# 4. report (CPU)
OUT=$P/report; [ -e $OUT/protect_report.md ] && OUT=$P/report_$(date -u +%Y%m%dT%H%M%SZ)
taskset -c 0-15 $PYO $RD/protect_report.py --map $MAP --drop coder=$D/results/drop_map_184e_cybertiel_coder_tc.json \
  --drop neuromancer=$D/neuromancer/drop_map_184e_neuromancer_full.json --corpus-stats $CORPUS.stats.json --out-dir $OUT > $P/report.log 2>&1 \
  || { echo "[$(ts)] PA_REPORT_FAIL (see $P/report.log)"; exit 1; }
echo "[$(ts)] PA_REPORT $(tail -1 $P/report.log)"
echo "[$(ts)] PA_DONE $OUT/protect_report.md"
