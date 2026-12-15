#!/bin/bash
# bm-919: third batch, on the owner's priorities (2026-12-15 19:35 CET): agentic + code first; PROTECT multilingual
# (the stock model already looped twice there) and coding-adjacent knowledge such as image description; SCIENCE is the
# part to sacrifice. Per-domain categories of batch 2 (competence_cats.json), wmax, floor 32, drop 64, MTP global.
#   N prot_ml        agentic gen+ctx 1.5, code languages 1.5, multilingual 1.5, ifchat_v2 1.25, images 1.25, science 0.5
#   O prot_ml_sci0   as N with science 0 (its routing gives no protection at all)
#   P prot_ml_w13    as N at 1.3 / 1.3 / 1.3 / 1.15 / 1.15, science 0.5
# N and O came out identical (science's experts are shared with other protected domains, so its own weight is moot) and
# N costs agentic/code routing against J. Second row: stronger agentic/code, and the general English knowledge
# categories (ifchat_v1, math, competitive programming text) de-weighted together with science:
#   R ac20           agentic/code 2.0, multilingual 1.5, ifchat_v2 1.25, images 1.25, science 0.5
#   S ac20_gen075    as R, science 0.25, general 0.75
#   T ac175_ml15     agentic/code 1.75, multilingual / ifchat_v2 / images 1.5, science 0.25, general 0.75
#   U ac20_ml175     agentic/code 2.0, multilingual 1.75, ifchat_v2 / images 1.5, science 0, general 0.5
set -u; set -f
Q=/mnt/sdc/ml/qwen4; OUT=${1:-$Q/dropmap_v1}; HERE=$(dirname "$(readlink -f "$0")"); R=$HERE/..
PY=/mnt/sdc/envs/vllm-qwen4/bin/python; MDM=$Q/repo/recipes/qwen3_6_35b_a3b_prune/make_drop_map.py
EVAL=${EVAL:-$Q/map_v1_eval_all}; DROP=${DROP:-64}; GEN=thinking+answer+tool+end
L=$OUT/candidates3.log; : > "$L"; say() { echo "$*" | tee -a "$L"; }
[ -s "$OUT/competence_cats.json" ] || { say "DC3_FAIL run dropmap_candidates2.sh first"; exit 1; }
w() { # agentic/code  multilingual  ifchat_v2  images  science  [general = ifchat_v1, math, cp; default 1.0]
  local a=(--cat-weight agentic_gen=$1 --cat-weight agentic_ctx=$1 --cat-weight p1_multilingual=$2 --cat-weight p1_ifchat_v2=$3 --cat-weight p1_science=$5)
  for c in ifchat_v1 math cp; do a+=(--cat-weight "p1_$c=${6:-1.0}"); done
  for c in cpp csharp go java rust typescript python; do a+=(--cat-weight "code_$c=$1"); done
  for c in chart document photo scene_text ui webpage; do a+=(--cat-weight "img_$c=$4"); done
  echo "${a[@]}"
}
T="--drop-count $DROP --score tc --agg wmax --floor-count 32 --mtp-strategy global"
mk() { python3 "$MDM" "$@" 2>&1 | tail -1 | cut -c1-200 | tee -a "$L"; }
say "DC3_START recipe $(cut -c1-40 "$HERE/COMMIT" 2>/dev/null)"
mk --competence-map "$OUT/competence_cats.json" $T $(w 1.5 1.5 1.25 1.25 0.5) -o "$OUT/N_prot_ml.json"
mk --competence-map "$OUT/competence_cats.json" $T $(w 1.5 1.5 1.25 1.25 0.0) -o "$OUT/O_prot_ml_sci0.json"
mk --competence-map "$OUT/competence_cats.json" $T $(w 1.3 1.3 1.15 1.15 0.5) -o "$OUT/P_prot_ml_w13.json"
mk --competence-map "$OUT/competence_cats.json" $T $(w 2.0 1.5 1.25 1.25 0.5) -o "$OUT/R_ac20.json"
mk --competence-map "$OUT/competence_cats.json" $T $(w 2.0 1.5 1.25 1.25 0.25 0.75) -o "$OUT/S_ac20_gen075.json"
mk --competence-map "$OUT/competence_cats.json" $T $(w 1.75 1.5 1.5 1.5 0.25 0.75) -o "$OUT/T_ac175_ml15.json"
mk --competence-map "$OUT/competence_cats.json" $T $(w 2.0 1.75 1.5 1.5 0.0 0.5) -o "$OUT/U_ac20_ml175.json"
D=(); for f in N_prot_ml O_prot_ml_sci0 P_prot_ml_w13 R_ac20 S_ac20_gen075 T_ac175_ml15 U_ac20_ml175 J_cats_w15 B_target_f32; do [ -s "$OUT/$f.json" ] || { say "DC3_FAIL $f"; exit 1; }; D+=(--drop "$OUT/$f.json"); done
E=(--group "agentic_gen=^p2_eval\\|@$GEN" --group "code_gen=^p3(py)?_eval\\|@$GEN" --group "science_gen=^p1_eval\\|science\$@$GEN"
   --group "multiling_gen=^p1_eval\\|multilingual\$@$GEN" --group "ifchat_v2_gen=^p1_eval\\|ifchat_v2\$@$GEN"
   --group "ifchat_v1_gen=^p1_eval\\|ifchat_v1\$@$GEN" --group "math_gen=^p1_eval\\|math\$@$GEN"
   --group "photo=\\|img_photo\$@image+thinking+answer+end" --group "image=^pimg_eval\\|@image+thinking+answer+end"
   --group "context=.@ctx" --group "agentic_ctx=^p2_eval\\|@ctx")
nice taskset -c 24-31 "$PY" -I "$R/dropmap_score.py" --map "$EVAL" "${D[@]}" "${E[@]}" --json "$OUT/heldout_scores3.json" 2>&1 | tee -a "$L"
say "DC3_DONE $OUT"
