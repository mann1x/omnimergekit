#!/bin/bash
# bm-919: second batch of candidate drop maps, after the first scoring showed that targeting agentic + code generation
# keeps those (held-out NLL +0.01 / +0.04 nats) but costs general knowledge (science +0.99, multilingual +0.63).
# Same output dir and scoring as dropmap_candidates.sh; CPU only.
#   H gen_freq      plain frequency over GENERATED tokens only (what the model writes, every part pooled)
#   I cats_w10      one category per domain (each conversation kind, each code language, each image kind, agentic
#                   generation, agentic context, other context), wmax, NO targeting weight: every domain's own top
#                   experts are protected alike
#   J cats_w15      as I with agentic generation, agentic context and the code languages weighted 1.5, floor 32
#   K cats_w12      as J with weight 1.2
#   M target_w12    as B (six coarse categories) with weight 1.2 instead of 1.5
set -u; set -f
Q=/mnt/sdc/ml/qwen4; OUT=${1:-$Q/dropmap_v1}; HERE=$(dirname "$(readlink -f "$0")"); R=$HERE/..
PY=/mnt/sdc/envs/vllm-qwen4/bin/python; MDM=$Q/repo/recipes/qwen3_6_35b_a3b_prune/make_drop_map.py
MAP=${MAP:-$Q/map_v1_all}; EVAL=${EVAL:-$Q/map_v1_eval_all}; DROP=${DROP:-64}; GEN=thinking+answer+tool+end
L=$OUT/candidates2.log; : > "$L"; say() { echo "$*" | tee -a "$L"; }
G=(--group "agentic_gen=^p2_train\\|@$GEN" --group "agentic_ctx=^p2_train\\|@ctx" --group "other_ctx=^(p1|p3|p3py|pimg)_train\\|@ctx")
W15=(--cat-weight agentic_gen=1.5 --cat-weight agentic_ctx=1.5); W12=(--cat-weight agentic_gen=1.2 --cat-weight agentic_ctx=1.2)
for c in agentic hermes opencode kimi31b swe ifchat_v1 ifchat_v2 multilingual math science cp; do G+=(--group "p1_$c=^p1_train\\|$c\$@$GEN"); done
for c in cpp csharp go java rust typescript python; do
  G+=(--group "code_$c=\\|code_$c\$@$GEN"); W15+=(--cat-weight "code_$c=1.5"); W12+=(--cat-weight "code_$c=1.2")
done
for c in chart document photo scene_text ui webpage; do G+=(--group "img_$c=\\|img_$c\$@image+thinking+answer+end"); done
say "DC2_START map $MAP recipe $(cut -c1-40 "$HERE/COMMIT" 2>/dev/null)"
nice taskset -c 24-31 "$PY" -I "$R/qwen4_map_export.py" --map "$MAP" "${G[@]}" -o "$OUT/competence_cats.json" 2>&1 | tail -3 | tee -a "$L"
nice taskset -c 24-31 "$PY" -I "$R/qwen4_map_export.py" --map "$MAP" --group "all_gen=.@$GEN" -o "$OUT/competence_gen.json" 2>&1 | tee -a "$L"
[ -s "$OUT/competence_cats.json" ] && [ -s "$OUT/competence_gen.json" ] || { say "DC2_FAIL export"; exit 1; }
T="--drop-count $DROP --score tc --mtp-strategy global"
mk() { python3 "$MDM" "$@" 2>&1 | tail -1 | cut -c1-200 | tee -a "$L"; }
mk --competence-map "$OUT/competence_gen.json" $T --agg sum -o "$OUT/H_gen_freq.json"
mk --competence-map "$OUT/competence_cats.json" $T --agg wmax -o "$OUT/I_cats_w10.json"
mk --competence-map "$OUT/competence_cats.json" $T --agg wmax "${W15[@]}" --floor-count 32 -o "$OUT/J_cats_w15.json"
mk --competence-map "$OUT/competence_cats.json" $T --agg wmax "${W12[@]}" --floor-count 32 -o "$OUT/K_cats_w12.json"
mk --competence-map "$OUT/competence_base.json" $T --agg wmax --cat-weight agentic_gen=1.2 --cat-weight code_gen=1.2 --floor-count 32 -o "$OUT/M_target_w12.json"
D=(); for f in H_gen_freq I_cats_w10 J_cats_w15 K_cats_w12 M_target_w12; do [ -s "$OUT/$f.json" ] || { say "DC2_FAIL $f"; exit 1; }; D+=(--drop "$OUT/$f.json"); done
E=(--group "agentic_gen=^p2_eval\\|@$GEN" --group "code_gen=^p3(py)?_eval\\|@$GEN"
   --group "conv_gen=^p1_eval\\|(ifchat_v1|ifchat_v2|multilingual|math|science|cp)\$@$GEN" --group "science_gen=^p1_eval\\|science\$@$GEN"
   --group "multiling_gen=^p1_eval\\|multilingual\$@$GEN" --group "context=.@ctx" --group "agentic_ctx=^p2_eval\\|@ctx"
   --group "image=^pimg_eval\\|@image+thinking+answer+end")
nice taskset -c 24-31 "$PY" -I "$R/dropmap_score.py" --map "$EVAL" "${D[@]}" --drop "$OUT/B_target_f32.json" --drop "$OUT/A_freq.json" "${E[@]}" --json "$OUT/heldout_scores2.json" 2>&1 | tee -a "$L"
say "DC2_DONE $OUT"
