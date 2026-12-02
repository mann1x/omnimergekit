#!/bin/bash
# Option 1 (owner 2026-12-02): re-weight the Coder drop map with ANSWER-ONLY code calibration.
#  1 corpus: the 35B's own passing code answers (MPE 6 cells + mbpp_full v2 + CWEval), ans_code_<lang>, halves A/B
#  2 map: answer-only tc (--corpus-score-after), GPU1
#  3 merge ONLY the @A categories into the recipe's competence_cybertiel_tc.json (half B stays out = offline check)
#  4 drop maps: base recipe args (must reproduce the shipped map) + variants adding ans_code_*@A at weight W
#  5 offline score: routing share on dropped experts per category (ans_code_*@B = held-out check; generic cats = cost)
set -uo pipefail
D=/mnt/sdc/ml/cybertiel; R=$D/reweight; REPO=/srv/ml/repos/omnimergekit; RD=$REPO/recipes/cyber_tiel_coder_35b_a3b_prune
PYT=/srv/ml/envs/envs/omk-modelopt/bin/python; PYO=/srv/ml/envs/envs/omnimergekit/bin/python
SRC=/mnt/sdc/ml/models/Huihui-Ornith-1.5-35B-A3B-abliterated; TPL=$RD/templates/cybertiel_sharp_v22.5.0_from_gguf.jinja
MDM=$REPO/recipes/qwen3_6_35b_a3b_prune/make_drop_map.py; BASEMAP=$D/results/competence_cybertiel_tc.json
SHIPPED=$D/results/drop_map_184e_cybertiel_coder_tc.json
C=$R/code_answers.jsonl; AMAP=$R/competence_code_answers_halves.json; MERGED=$R/competence_cybertiel_tc_plus_ansA.json
mkdir -p $R; ts(){ date -u +%FT%TZ; }
echo "[$(ts)] RW_ARMED pid $$ repo $(git -C $REPO rev-parse --short HEAD)"
# wait for GPU1 (bucket diagnostic), 1 h max
t0=$(date +%s)
while :; do
  used=$(nvidia-smi -i 1 --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
  [ -n "$used" ] && [ "$used" -le 2048 ] && break
  [ $(( $(date +%s) - t0 )) -gt 3600 ] && { echo "[$(ts)] RW_GPU_FAIL GPU1 busy ${used:-?} MiB after 1 h"; exit 1; }
  sleep 20
done
echo "[$(ts)] RW_GPU_OK"
export CUDA_VISIBLE_DEVICES=1
if [ ! -s $C ]; then
  (cd $RD && taskset -c 0-15 $PYT build_code_answer_corpus.py --mpe-root $D/eval_mpe --mbpp-root $D/eval_mpe --cweval-root $D/eval_cweval \
    --cweval-repo /srv/ml/repos/CWEval --tok $SRC --template $TPL --out $C) > $R/corpus.log 2>&1 || { echo "[$(ts)] RW_CORPUS_FAIL"; exit 1; }
fi
echo "[$(ts)] RW_CORPUS $(wc -l < $C) rows sha $(sha256sum $C | cut -c1-16)"
if [ ! -s $AMAP ]; then
  taskset -c 0-15 $PYT $REPO/gemma4/neuron_analysis/expert_neuron_analysis_v5_targeted.py --model $SRC --device cuda:0 --corpus $C \
    --corpus-cat-field bench_half --tc-only --corpus-score-after $'<|im_start|>assistant\n' --checkpoint-every 50 --out $AMAP > $R/map.log 2>&1 \
    || { echo "[$(ts)] RW_MAP_FAIL (see $R/map.log)"; exit 1; }
fi
echo "[$(ts)] RW_MAP_DONE"
[ -s $MERGED ] || $PYO $RD/merge_competence.py --base $BASEMAP --add $AMAP --only-suffix @A --out $MERGED > $R/merge.log 2>&1 \
  || { echo "[$(ts)] RW_MERGE_FAIL"; exit 1; }
COMMON="--drop-count 72 --score tc --agg wmax --cat-weight corpus_targeted_lcb=1.5 --cat-weight corpus_targeted_mpe=1.5 --floor-count 32 --mtp-strategy global"
ANS="corpus_ans_code_c@A corpus_ans_code_cpp@A corpus_ans_code_go@A corpus_ans_code_js@A corpus_ans_code_py@A"
# floor-cats pinned to the 8 generic categories so the floor is the SAME base channel in every variant
FLOOR="--floor-cats corpus_gsm8k,corpus_ifeval,corpus_arc_challenge,corpus_math500,corpus_mbpp,corpus_humaneval,corpus_aime2024,corpus_gpqa_diamond"
$PYO $MDM --competence-map $BASEMAP $COMMON -o $R/drop_base_repro.json > $R/dm_base.log 2>&1 || { echo "[$(ts)] RW_DM_FAIL base"; exit 1; }
python3 -c "import json,sys;a=json.load(open('$R/drop_base_repro.json'));b=json.load(open('$SHIPPED'));sys.exit(0 if all(sorted(a[k])==sorted(b[k]) for k in b) else 1)" \
  && echo "[$(ts)] RW_BASE_REPRO identical to shipped" || { echo "[$(ts)] RW_BASE_REPRO_FAIL differs from shipped"; exit 1; }
DROPS="--drop shipped=$SHIPPED"
for W in 1.5 2.0 3.0; do
  cw=""; for c in $ANS; do cw="$cw --cat-weight $c=$W"; done
  $PYO $MDM --competence-map $MERGED $COMMON $FLOOR $cw -o $R/drop_ansA_w$W.json > $R/dm_w$W.log 2>&1 || { echo "[$(ts)] RW_DM_FAIL w$W"; exit 1; }
  DROPS="$DROPS --drop ansA_w$W=$R/drop_ansA_w$W.json"
done
cw=""; for c in $ANS; do case $c in *go@A|*py@A) w=2.0;; *) w=1.5;; esac; cw="$cw --cat-weight $c=$w"; done
$PYO $MDM --competence-map $MERGED $COMMON $FLOOR $cw -o $R/drop_ansA_gopy2.json > $R/dm_gopy2.log 2>&1 || { echo "[$(ts)] RW_DM_FAIL gopy2"; exit 1; }
DROPS="$DROPS --drop ansA_gopy2=$R/drop_ansA_gopy2.json"
$PYO $RD/drop_share_eval.py --map $AMAP --map $BASEMAP --map $D/protect/v2/answer_only/competence_protect_35b_halves_v2_answer.json \
  $DROPS --out $R/drop_share_$(date -u +%Y%m%dT%H%M%SZ).json > $R/drop_share.log 2>&1 || { echo "[$(ts)] RW_EVAL_FAIL"; exit 1; }
echo "[$(ts)] RW_DONE $R/drop_share.log"
