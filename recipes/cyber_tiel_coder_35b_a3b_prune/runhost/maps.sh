#!/bin/bash
# Cyber-Tiel competence maps on the Sharp-rendered corpus: (1) tc-only = Ornith Coder recipe, (2) full = tc + wnorm + neuron_act
export CUDA_VISIBLE_DEVICES=1
D=/mnt/sdc/ml/cybertiel; PY=/srv/ml/envs/envs/omk-modelopt/bin/python
M=/mnt/sdc/ml/models/Huihui-Ornith-1.5-35B-A3B-abliterated; C=$D/results/router_calib_corpus_cybertiel_sharp_full.jsonl
cd $D/code
ts(){ date -u +%FT%TZ; }
echo "[$(ts)] MAP_TC_START"
[ -e $D/results/competence_cybertiel_tc.json ] && { echo "[$(ts)] MAP_TC_EXISTS refuse"; exit 3; }
taskset -c 0-15 $PY expert_neuron_analysis_v5_targeted.py --model $M --device cuda:0 --corpus $C --corpus-cat-field bench --tc-only --checkpoint-every 25 --out $D/results/competence_cybertiel_tc.json
rc=$?; [ $rc -eq 0 ] && [ -s $D/results/competence_cybertiel_tc.json ] && echo "[$(ts)] MAP_TC_DONE" || { echo "[$(ts)] MAP_TC_FAIL rc=$rc"; exit 1; }
echo "[$(ts)] MAP_FULL_START"
[ -e $D/results/competence_cybertiel_full.json ] && { echo "[$(ts)] MAP_FULL_EXISTS refuse"; exit 3; }
taskset -c 0-15 $PY expert_neuron_analysis_v5_targeted.py --model $M --device cuda:0 --corpus $C --corpus-cat-field bench --checkpoint-every 25 --out $D/results/competence_cybertiel_full.json
rc=$?; [ $rc -eq 0 ] && [ -s $D/results/competence_cybertiel_full.json ] && echo "[$(ts)] MAP_FULL_DONE" || echo "[$(ts)] MAP_FULL_FAIL rc=$rc"
