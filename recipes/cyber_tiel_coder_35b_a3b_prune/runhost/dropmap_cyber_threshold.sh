#!/bin/bash
# Owner 2026-12-02: how much agentic/Cybench protection can the Coder drop map take without costing code (maybe helping it)?
# CPU only, after dropmap_reweight.sh. Merge cybench_pass@A (ANSWER-ONLY, protect v2 answer map) into the re-weight merged map,
# grid code-answer weight x cybench weight, score on HELD-OUT halves: ans_code_*@B (code), code_delta_* (protect answer map),
# cybench_pass@B, and the generic calibration categories.
# Env (optional): CT_DIR out dir, WA_LIST / WC_LIST weight grids (defaults = the first 4x6 grid, 2026-12-02 18:52Z).
set -uo pipefail
D=/mnt/sdc/ml/cybertiel; R=$D/reweight; T=${CT_DIR:-$R/cyber_threshold}; REPO=/srv/ml/repos/omnimergekit; RD=$REPO/recipes/cyber_tiel_coder_35b_a3b_prune
PYO=/srv/ml/envs/envs/omnimergekit/bin/python; MDM=$REPO/recipes/qwen3_6_35b_a3b_prune/make_drop_map.py
PMAP=$D/protect/v2/answer_only/competence_protect_35b_halves_v2_answer.json; AMAP=$R/competence_code_answers_halves.json
MERGED=$R/competence_cybertiel_tc_plus_ansA.json; M2=$R/cyber_threshold/competence_tc_plus_ansA_cybA.json
mkdir -p $T $R/cyber_threshold; ts(){ date -u +%FT%TZ; }
grep -q RW_DONE $R/reweight.log || { echo "[$(ts)] CT_GATE_FAIL no RW_DONE"; exit 1; }
# the protect map's categories carry no corpus_ prefix? merge keeps names as-is; keep only cybench_pass@A
[ -s $M2 ] || $PYO - "$MERGED" "$PMAP" "$M2" <<'PY' || { echo "[$(ts)] CT_MERGE_FAIL"; exit 1; }
import json, sys
base, add = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
src = [c for c in add["categories"] if c.endswith("cybench_pass@A")]
assert len(src) == 1, src
base["categories"]["corpus_cybench_ans@A"] = add["categories"][src[0]]
base["metadata"].setdefault("categories", []).append("corpus_cybench_ans@A")
base["metadata"].setdefault("merged_from", {})["corpus_cybench_ans@A"] = f"{sys.argv[2]}:{src[0]}"
json.dump(base, open(sys.argv[3], "w"))
PY
COMMON="--drop-count 72 --score tc --agg wmax --cat-weight corpus_targeted_lcb=1.5 --cat-weight corpus_targeted_mpe=1.5 --floor-count 32 --mtp-strategy global"
FLOOR="--floor-cats corpus_gsm8k,corpus_ifeval,corpus_arc_challenge,corpus_math500,corpus_mbpp,corpus_humaneval,corpus_aime2024,corpus_gpqa_diamond"
ANS="corpus_ans_code_c@A corpus_ans_code_cpp@A corpus_ans_code_go@A corpus_ans_code_js@A corpus_ans_code_py@A"
DROPS="--drop shipped=$D/results/drop_map_184e_cybertiel_coder_tc.json"
for WA in ${WA_LIST:-0 1.5 2.0 3.0}; do for WC in ${WC_LIST:-0 1.0 1.25 1.5 2.0 3.0}; do
  n=a${WA}_c${WC}; cw=""
  if [ "$WA" != 0 ]; then for c in $ANS; do cw="$cw --cat-weight $c=$WA"; done; else for c in $ANS; do cw="$cw --cat-weight $c=0"; done; fi
  cw="$cw --cat-weight corpus_cybench_ans@A=$WC"
  $PYO $MDM --competence-map $M2 $COMMON $FLOOR $cw -o $T/drop_$n.json > $T/dm_$n.log 2>&1 || { echo "[$(ts)] CT_DM_FAIL $n (see $T/dm_$n.log)"; exit 1; }
  DROPS="$DROPS --drop $n=$T/drop_$n.json"
done; done
$PYO $RD/drop_share_eval.py --map $AMAP --map $D/results/competence_cybertiel_tc.json --map $PMAP $DROPS --out $T/drop_share.json > $T/drop_share.log 2>&1 \
  || { echo "[$(ts)] CT_EVAL_FAIL"; exit 1; }
echo "[$(ts)] CT_DONE $T/drop_share.json"
