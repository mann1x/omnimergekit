#!/bin/bash
# bm-919: fifth batch = gate-weight scores (competence_cats_ws.json / --score wsum), after Uw (batch 3's U recipe on gate
# weight) beat U on agentic, code and images at equal multilingual loss (held-out NLL, 2026-12-15).
#   Uw2 ac20_ml20_ws   Uw with multilingual 2.0, ifchat_v2 1.75, ifchat_v1 1.0 (was 0.5), photo + scene_text 1.75
#   Uw3 ac20_bal_ws    Uw with every non-science conversation domain and every image kind at 1.75 (agentic + code stay 2.0)
#   Vw  share_p2_ws    batch 4's V (share greedy, pooled images) on gate-weight shares
set -u; set -f
Q=/mnt/sdc/ml/qwen4; OUT=${1:-$Q/dropmap_v1}; HERE=$(dirname "$(readlink -f "$0")"); R=$HERE/..
PY=/mnt/sdc/envs/vllm-qwen4/bin/python; MDM=$Q/repo/recipes/qwen3_6_35b_a3b_prune/make_drop_map.py
EVAL=${EVAL:-$Q/map_v1_eval_all}; DROP=${DROP:-64}; GEN=thinking+answer+tool+end
L=$OUT/candidates5.log; : > "$L"; say() { echo "$*" | tee -a "$L"; }
[ -s "$OUT/competence_cats_ws.json" ] || { say "DC5_FAIL run dropmap_candidates4.sh first"; exit 1; }
uw() { # multilingual ifchat_v2 ifchat_v1 photo+scene_text other-images math+cp
  local a=(--cat-weight agentic_gen=2.0 --cat-weight agentic_ctx=2.0 --cat-weight p1_multilingual=$1 --cat-weight p1_ifchat_v2=$2
           --cat-weight p1_ifchat_v1=$3 --cat-weight p1_science=0.0 --cat-weight p1_math=$6 --cat-weight p1_cp=$6)
  for c in cpp csharp go java rust typescript python; do a+=(--cat-weight "code_$c=2.0"); done
  for c in photo scene_text; do a+=(--cat-weight "img_$c=$4"); done
  for c in chart document ui webpage; do a+=(--cat-weight "img_$c=$5"); done
  echo "${a[@]}"
}
mk() { python3 "$MDM" --competence-map "$OUT/competence_cats_ws.json" --drop-count "$DROP" --score tc --agg wmax --floor-count 32 --mtp-strategy global "$@" 2>&1 | tail -1 | cut -c1-200 | tee -a "$L"; }
say "DC5_START recipe $(cut -c1-40 "$HERE/COMMIT" 2>/dev/null)"
# shellcheck disable=SC2046
{ mk $(uw 2.0 1.75 1.0 1.75 1.5 0.5) -o "$OUT/Uw2_ac20_ml20_ws.json"; mk $(uw 1.75 1.75 1.75 1.75 1.75 1.75) -o "$OUT/Uw3_ac20_bal_ws.json"; }
nice taskset -c 24-31 "$PY" -I "$R/share_drop_map.py" --competence-map "$OUT/competence_cats.json" --drop-count "$DROP" --power 2 --score wsum \
  --domain 'agentic=4:^agentic_gen$' --domain 'code=4:^code_' --domain 'multilingual=3:^p1_multilingual$' --domain 'ifchat_v2=2.5:^p1_ifchat_v2$' \
  --domain 'images=2.5:^img_' --domain 'tools=2.5:^p1_(agentic|hermes|opencode|kimi31b|swe)$' --domain 'agentic_ctx=2:^agentic_ctx$' \
  --domain 'ifchat_v1=2:^p1_ifchat_v1$' --domain 'math=1.5:^p1_math$' --domain 'cp=1.5:^p1_cp$' --domain 'other_ctx=1:^other_ctx$' \
  --domain 'science=0.5:^p1_science$' -o "$OUT/Vw_share_p2_ws.json" 2>&1 | tail -1 | cut -c1-300 | tee -a "$L"
D=(); for f in Uw2_ac20_ml20_ws Uw3_ac20_bal_ws Vw_share_p2_ws Uw_ac20_ml175_ws V_share_p2; do [ -s "$OUT/$f.json" ] || { say "DC5_FAIL $f"; exit 1; }; D+=(--drop "$OUT/$f.json"); done
E=(--group "agentic_gen=^p2_eval\\|@$GEN" --group "code_gen=^p3(py)?_eval\\|@$GEN" --group "tools_gen=^p1_eval\\|(agentic|hermes|opencode|kimi31b|swe)\$@$GEN"
   --group "multiling_gen=^p1_eval\\|multilingual\$@$GEN" --group "ifchat_v2_gen=^p1_eval\\|ifchat_v2\$@$GEN"
   --group "ifchat_v1_gen=^p1_eval\\|ifchat_v1\$@$GEN" --group "math_gen=^p1_eval\\|math\$@$GEN" --group "science_gen=^p1_eval\\|science\$@$GEN"
   --group "photo=\\|img_photo\$@image+thinking+answer+end" --group "image=^pimg_eval\\|@image+thinking+answer+end" --group "context=.@ctx")
nice taskset -c 24-31 "$PY" -I "$R/dropmap_score.py" --map "$EVAL" "${D[@]}" "${E[@]}" --json "$OUT/heldout_scores5.json" 2>&1 | tee -a "$L"
say "DC5_DONE $OUT"
