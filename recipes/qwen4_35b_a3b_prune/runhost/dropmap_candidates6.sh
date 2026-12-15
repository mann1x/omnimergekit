#!/bin/bash
# bm-919: sixth batch = fine steps between Uw (agentic 0.015 / code 0.029 / multilingual 0.230 / photo 0.134) and Uw2
# (0.018 / 0.035 / 0.198 / 0.096), held-out NLL 2026-12-15: which of Uw2's four weight changes buys multilingual and photo,
# and which one costs agentic + code.
#   Uw4 ml20        Uw with multilingual 2.0 only
#   Uw5 ml20_ph175  Uw with multilingual 2.0 and photo + scene_text 1.75
#   Uw6 ml225_ph175 Uw with multilingual 2.25 and photo + scene_text 1.75
#   Uw7 ac225       Uw2 with agentic + code raised to 2.25
#   Yw  share_ac6   share greedy on gate weight, agentic + code 6, photo and scene_text own domains at 3
set -u; set -f
Q=/mnt/sdc/ml/qwen4; OUT=${1:-$Q/dropmap_v1}; HERE=$(dirname "$(readlink -f "$0")"); R=$HERE/..
PY=/mnt/sdc/envs/vllm-qwen4/bin/python; MDM=$Q/repo/recipes/qwen3_6_35b_a3b_prune/make_drop_map.py
EVAL=${EVAL:-$Q/map_v1_eval_all}; DROP=${DROP:-64}; GEN=thinking+answer+tool+end
L=$OUT/candidates6.log; : > "$L"; say() { echo "$*" | tee -a "$L"; }
[ -s "$OUT/competence_cats_ws.json" ] || { say "DC6_FAIL run dropmap_candidates4.sh first"; exit 1; }
uw() { # multilingual ifchat_v2 ifchat_v1 photo+scene_text other-images math+cp
  local ac=${7:-2.0}
  local a=(--cat-weight agentic_gen=$ac --cat-weight agentic_ctx=$ac --cat-weight p1_multilingual=$1 --cat-weight p1_ifchat_v2=$2
           --cat-weight p1_ifchat_v1=$3 --cat-weight p1_science=0.0 --cat-weight p1_math=$6 --cat-weight p1_cp=$6)
  for c in cpp csharp go java rust typescript python; do a+=(--cat-weight "code_$c=$ac"); done
  for c in photo scene_text; do a+=(--cat-weight "img_$c=$4"); done
  for c in chart document ui webpage; do a+=(--cat-weight "img_$c=$5"); done
  echo "${a[@]}"
}
mk() { python3 "$MDM" --competence-map "$OUT/competence_cats_ws.json" --drop-count "$DROP" --score tc --agg wmax --floor-count 32 --mtp-strategy global "$@" 2>&1 | tail -1 | cut -c1-200 | tee -a "$L"; }
say "DC6_START recipe $(cut -c1-40 "$HERE/COMMIT" 2>/dev/null)"
# shellcheck disable=SC2046
{ mk $(uw 2.0 1.5 0.5 1.5 1.5 0.5) -o "$OUT/Uw4_ml20_ws.json"; mk $(uw 2.0 1.5 0.5 1.75 1.5 0.5) -o "$OUT/Uw5_ml20_ph175_ws.json"
  mk $(uw 2.25 1.5 0.5 1.75 1.5 0.5) -o "$OUT/Uw6_ml225_ph175_ws.json"; mk $(uw 2.0 1.75 1.0 1.75 1.5 0.5 2.25) -o "$OUT/Uw7_ac225_ws.json"; }
nice taskset -c 24-31 "$PY" -I "$R/share_drop_map.py" --competence-map "$OUT/competence_cats.json" --drop-count "$DROP" --power 2 --score wsum \
  --domain 'agentic=6:^agentic_gen$' --domain 'code=6:^code_' --domain 'multilingual=3:^p1_multilingual$' --domain 'ifchat_v2=2.5:^p1_ifchat_v2$' \
  --domain 'photo=3:^img_photo$' --domain 'scene_text=3:^img_scene_text$' --domain 'images=2:^img_(chart|document|ui|webpage)$' \
  --domain 'tools=3:^p1_(agentic|hermes|opencode|kimi31b|swe)$' --domain 'agentic_ctx=2:^agentic_ctx$' \
  --domain 'ifchat_v1=2:^p1_ifchat_v1$' --domain 'math=1.5:^p1_math$' --domain 'cp=1.5:^p1_cp$' --domain 'other_ctx=1:^other_ctx$' \
  --domain 'science=0.25:^p1_science$' -o "$OUT/Yw_share_ac6_ws.json" 2>&1 | tail -1 | cut -c1-300 | tee -a "$L"
D=(); for f in Uw4_ml20_ws Uw5_ml20_ph175_ws Uw6_ml225_ph175_ws Uw7_ac225_ws Yw_share_ac6_ws Uw_ac20_ml175_ws Uw2_ac20_ml20_ws; do [ -s "$OUT/$f.json" ] || { say "DC6_FAIL $f"; exit 1; }; D+=(--drop "$OUT/$f.json"); done
E=(--group "agentic_gen=^p2_eval\\|@$GEN" --group "code_gen=^p3(py)?_eval\\|@$GEN" --group "tools_gen=^p1_eval\\|(agentic|hermes|opencode|kimi31b|swe)\$@$GEN"
   --group "multiling_gen=^p1_eval\\|multilingual\$@$GEN" --group "ifchat_v2_gen=^p1_eval\\|ifchat_v2\$@$GEN"
   --group "ifchat_v1_gen=^p1_eval\\|ifchat_v1\$@$GEN" --group "math_gen=^p1_eval\\|math\$@$GEN" --group "science_gen=^p1_eval\\|science\$@$GEN"
   --group "photo=\\|img_photo\$@image+thinking+answer+end" --group "image=^pimg_eval\\|@image+thinking+answer+end" --group "context=.@ctx")
nice taskset -c 24-31 "$PY" -I "$R/dropmap_score.py" --map "$EVAL" "${D[@]}" "${E[@]}" --json "$OUT/heldout_scores6.json" 2>&1 | tee -a "$L"
say "DC6_DONE $OUT"
