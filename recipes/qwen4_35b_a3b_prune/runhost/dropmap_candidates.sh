#!/bin/bash
# bm-919: candidate drop maps (64 of 256 per layer) from the merged train map, each scored on the HELD-OUT map.
# CPU only, a few minutes. Candidates are a PROPOSAL: nothing is pruned here.
#   dropmap_candidates.sh [OUT]      default OUT=/mnt/sdc/ml/qwen4/dropmap_v1
#   A freq          plain routing frequency over everything (domain-blind baseline, REAP-style)
#   B target_f32    Cyber-Tiel recipe: wmax, agentic + code generation weighted 1.5, generic floor 32
#   C target_f64    as B with floor 64
#   D target_w20    as B with weight 2.0
#   E lift_f32      as B plus an agentic-lift category (share in agentic generation / share in all generation) at 1.5
#   F parts_f32     categories = whole sequences per part (context + generation together, as the Cyber-Tiel map
#                   counted them): agentic and code weighted 1.5, generic floor 32
#   G actx_f32      as B, but the context of agentic runs is its own category weighted 1.5 (what the model READS in
#                   an agentic run: tool results, files), the other parts' context stays generic
set -u; set -f   # -f: the group regexes are passed unquoted and must not glob
Q=/mnt/sdc/ml/qwen4; OUT=${1:-$Q/dropmap_v1}; HERE=$(dirname "$(readlink -f "$0")"); R=$HERE/..
PY=/mnt/sdc/envs/vllm-qwen4/bin/python; MDM=$Q/repo/recipes/qwen3_6_35b_a3b_prune/make_drop_map.py
MAP=${MAP:-$Q/map_v1_all}; EVAL=${EVAL:-$Q/map_v1_eval_all}; DROP=${DROP:-64}
GEN=thinking+answer+tool+end
mkdir -p "$OUT"; L=$OUT/candidates.log; : > "$L"
say() { echo "$*" | tee -a "$L"; }
grp() { # split: train|eval
  echo --group "agentic_gen=^p2_$1\\|@$GEN" --group "code_gen=^p3(py)?_$1\\|@$GEN" \
       --group "p1tools_gen=^p1_$1\\|(agentic|hermes|opencode|kimi31b|swe)\$@$GEN" \
       --group "conv_gen=^p1_$1\\|(ifchat_v1|ifchat_v2|multilingual|math|science|cp)\$@$GEN" \
       --group "context=.@ctx" --group "image=^pimg_$1\\|@image+thinking+answer+end"
}
sgrp() { # scoring groups: the above plus the context split by part
  grp "$1"; echo --group "agentic_ctx=^p2_$1\\|@ctx" --group "code_ctx=^p3(py)?_$1\\|@ctx" --group "p1_ctx=^p1_$1\\|@ctx"
}
say "DC_START map $MAP eval $EVAL drop $DROP recipe $(cut -c1-40 "$HERE/COMMIT" 2>/dev/null)"
# shellcheck disable=SC2046
nice taskset -c 24-31 "$PY" -I "$R/qwen4_map_export.py" --map "$MAP" $(grp train) --group "all_gen=.@$GEN" \
  --lift "agentic_lift=agentic_gen/all_gen" -o "$OUT/competence_groups.json" 2>&1 | tee -a "$L"
nice taskset -c 24-31 "$PY" -I "$R/qwen4_map_export.py" --map "$MAP" --group "all=.@ctx+image+$GEN" \
  -o "$OUT/competence_all.json" 2>&1 | tee -a "$L"
[ -s "$OUT/competence_groups.json" ] && [ -s "$OUT/competence_all.json" ] || { say "DC_FAIL export"; exit 1; }
# the lift and all_gen categories must not enter B-D: a copy of the groups file without them
python3 - "$OUT" <<'P'
import json, sys
o = sys.argv[1]; c = json.load(open(o + "/competence_groups.json"))
b = {**c, "categories": {k: v for k, v in c["categories"].items() if k not in ("agentic_lift", "all_gen")}}
json.dump(b, open(o + "/competence_base.json", "w"))
e = {**c, "categories": {k: v for k, v in c["categories"].items() if k != "all_gen"}}
json.dump(e, open(o + "/competence_lift.json", "w"))
P
ALL=ctx+image+$GEN; P1T='(agentic|hermes|opencode|kimi31b|swe)'; P1C='(ifchat_v1|ifchat_v2|multilingual|math|science|cp)'
nice taskset -c 24-31 "$PY" -I "$R/qwen4_map_export.py" --map "$MAP" --group "agentic_all=^p2_train\\|@$ALL" \
  --group "code_all=^p3(py)?_train\\|@$ALL" --group "p1tools_all=^p1_train\\|$P1T\$@$ALL" \
  --group "conv_all=^p1_train\\|$P1C\$@$ALL" --group "image_all=^pimg_train\\|@$ALL" \
  -o "$OUT/competence_parts.json" 2>&1 | tee -a "$L"
nice taskset -c 24-31 "$PY" -I "$R/qwen4_map_export.py" --map "$MAP" --group "agentic_gen=^p2_train\\|@$GEN" \
  --group "agentic_ctx=^p2_train\\|@ctx" --group "code_gen=^p3(py)?_train\\|@$GEN" \
  --group "p1tools_gen=^p1_train\\|$P1T\$@$GEN" --group "conv_gen=^p1_train\\|$P1C\$@$GEN" \
  --group "other_ctx=^(p1|p3|p3py|pimg)_train\\|@ctx" --group "image=^pimg_train\\|@image+thinking+answer+end" \
  -o "$OUT/competence_actx.json" 2>&1 | tee -a "$L"
[ -s "$OUT/competence_parts.json" ] && [ -s "$OUT/competence_actx.json" ] || { say "DC_FAIL export 2"; exit 1; }
T="--drop-count $DROP --score tc --mtp-strategy global"
mk() { python3 "$MDM" "$@" 2>&1 | tail -2 | cut -c1-300 | tee -a "$L"; }
mk --competence-map "$OUT/competence_all.json" $T --agg sum -o "$OUT/A_freq.json"
mk --competence-map "$OUT/competence_base.json" $T --agg wmax --cat-weight agentic_gen=1.5 --cat-weight code_gen=1.5 --floor-count 32 -o "$OUT/B_target_f32.json"
mk --competence-map "$OUT/competence_base.json" $T --agg wmax --cat-weight agentic_gen=1.5 --cat-weight code_gen=1.5 --floor-count 64 -o "$OUT/C_target_f64.json"
mk --competence-map "$OUT/competence_base.json" $T --agg wmax --cat-weight agentic_gen=2.0 --cat-weight code_gen=2.0 --floor-count 32 -o "$OUT/D_target_w20.json"
mk --competence-map "$OUT/competence_lift.json" $T --agg wmax --cat-weight agentic_gen=1.5 --cat-weight code_gen=1.5 --cat-weight agentic_lift=1.5 --floor-count 32 -o "$OUT/E_lift_f32.json"
mk --competence-map "$OUT/competence_parts.json" $T --agg wmax --cat-weight agentic_all=1.5 --cat-weight code_all=1.5 --floor-count 32 -o "$OUT/F_parts_f32.json"
mk --competence-map "$OUT/competence_actx.json" $T --agg wmax --cat-weight agentic_gen=1.5 --cat-weight agentic_ctx=1.5 --cat-weight code_gen=1.5 --floor-count 32 -o "$OUT/G_actx_f32.json"
D=(); for f in A_freq B_target_f32 C_target_f64 D_target_w20 E_lift_f32 F_parts_f32 G_actx_f32; do [ -s "$OUT/$f.json" ] || { say "DC_FAIL $f"; exit 1; }; D+=(--drop "$OUT/$f.json"); done
# shellcheck disable=SC2046
nice taskset -c 24-31 "$PY" -I "$R/dropmap_score.py" --map "$EVAL" "${D[@]}" $(sgrp eval) --json "$OUT/heldout_scores.json" 2>&1 | tee -a "$L"
# shellcheck disable=SC2046
nice taskset -c 24-31 "$PY" -I "$R/dropmap_score.py" --map "$MAP" "${D[@]}" $(sgrp train) --json "$OUT/train_scores.json" > "$OUT/train_scores.txt" 2>&1
say "DC_DONE $OUT"
