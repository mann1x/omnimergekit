#!/bin/bash
# bm-919: fourth batch = share_drop_map.py (budgeted greedy on the routing share lost per domain) on the per-domain
# categories of batch 2 (competence_cats.json). Domain weights follow the owner's priorities (2026-12-15 19:35 CET):
# agentic + code first, multilingual / ifchat_v2 / images protected, science the sacrifice.
#   V share_p2      weights below, power 2          W share_p1   same weights, power 1 (plain weighted share)
#   Y share_ac6     agentic + code weight 6          Z share_p3   same weights as V, power 3
#   V2 share_photo  as V with photo and scene-text images as their own domains (weight 2.5 each; pooled with the
#                   other image kinds, webpage screenshots dominate and photo routing is cut 15.7 %), science 0.25
#   W2 share_photo_p1  as V2 with power 1
#   weights V: agentic_gen 4, code 4, multilingual 3, ifchat_v2 2.5, images 2.5, p1 tool-style 2.5, agentic_ctx 2,
#              ifchat_v1 2, math 1.5, cp 1.5, other_ctx 1, science 0.5
set -u; set -f
Q=/mnt/sdc/ml/qwen4; OUT=${1:-$Q/dropmap_v1}; HERE=$(dirname "$(readlink -f "$0")"); R=$HERE/..
PY=/mnt/sdc/envs/vllm-qwen4/bin/python; EVAL=${EVAL:-$Q/map_v1_eval_all}; DROP=${DROP:-64}; GEN=thinking+answer+tool+end
L=$OUT/candidates4.log; : > "$L"; say() { echo "$*" | tee -a "$L"; }
[ -s "$OUT/competence_cats.json" ] || { say "DC4_FAIL run dropmap_candidates2.sh first"; exit 1; }
dom() { # agentic+code weight  [image domains, default one pooled domain]  [science weight, default 0.5]
  echo "--domain agentic=$1:^agentic_gen\$ --domain code=$1:^code_ --domain multilingual=3:^p1_multilingual\$ --domain ifchat_v2=2.5:^p1_ifchat_v2\$
        ${2:---domain images=2.5:^img_} --domain tools=2.5:^p1_(agentic|hermes|opencode|kimi31b|swe)\$ --domain agentic_ctx=2:^agentic_ctx\$
        --domain ifchat_v1=2:^p1_ifchat_v1\$ --domain math=1.5:^p1_math\$ --domain cp=1.5:^p1_cp\$ --domain other_ctx=1:^other_ctx\$
        --domain science=${3:-0.5}:^p1_science\$"; }
IMG3="--domain photo=2.5:^img_photo\$ --domain scene_text=2.5:^img_scene_text\$ --domain images=2.5:^img_"
mk() { nice taskset -c 24-31 "$PY" -I "$R/share_drop_map.py" --competence-map "$OUT/competence_cats.json" --drop-count "$DROP" "$@" 2>&1 | tail -1 | cut -c1-400 | tee -a "$L"; }
say "DC4_START recipe $(cut -c1-40 "$HERE/COMMIT" 2>/dev/null)"
# shellcheck disable=SC2046
{ mk $(dom 4) --power 2 -o "$OUT/V_share_p2.json"; mk $(dom 4) --power 1 -o "$OUT/W_share_p1.json"
  mk $(dom 6) --power 2 -o "$OUT/Y_share_ac6.json"; mk $(dom 4) --power 3 -o "$OUT/Z_share_p3.json"
  mk $(dom 4 "$IMG3" 0.25) --power 2 -o "$OUT/V2_share_photo.json"; mk $(dom 4 "$IMG3" 0.25) --power 1 -o "$OUT/W2_share_photo_p1.json"; }
D=(); for f in V_share_p2 W_share_p1 Y_share_ac6 Z_share_p3 V2_share_photo W2_share_photo_p1 U_ac20_ml175 J_cats_w15 B_target_f32; do [ -s "$OUT/$f.json" ] || { say "DC4_FAIL $f"; exit 1; }; D+=(--drop "$OUT/$f.json"); done
E=(--group "agentic_gen=^p2_eval\\|@$GEN" --group "code_gen=^p3(py)?_eval\\|@$GEN" --group "tools_gen=^p1_eval\\|(agentic|hermes|opencode|kimi31b|swe)\$@$GEN"
   --group "multiling_gen=^p1_eval\\|multilingual\$@$GEN" --group "ifchat_v2_gen=^p1_eval\\|ifchat_v2\$@$GEN"
   --group "ifchat_v1_gen=^p1_eval\\|ifchat_v1\$@$GEN" --group "math_gen=^p1_eval\\|math\$@$GEN" --group "science_gen=^p1_eval\\|science\$@$GEN"
   --group "photo=\\|img_photo\$@image+thinking+answer+end" --group "scene_text=\\|img_scene_text\$@image+thinking+answer+end" --group "image=^pimg_eval\\|@image+thinking+answer+end"
   --group "context=.@ctx" --group "agentic_ctx=^p2_eval\\|@ctx")
nice taskset -c 24-31 "$PY" -I "$R/dropmap_score.py" --map "$EVAL" "${D[@]}" "${E[@]}" --json "$OUT/heldout_scores4.json" 2>&1 | tee -a "$L"
say "DC4_DONE $OUT"
