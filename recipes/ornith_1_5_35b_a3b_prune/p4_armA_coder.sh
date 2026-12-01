#!/usr/bin/env bash
# P4 — Arm A (Ornith-1.5-27B-A3B-Coder): drop map + pure-slice build.
# RECOVERED 2026-12-01. The original Arm A commands lived only in the pod's p4p5_pipeline.sh and were never committed;
# these arguments regenerate the shipped results/drop_map_184e_coder_tc.json byte-identically from the archived
# competence map (results/drop_map_184e_coder_tc.json.provenance.json). Card wording "agg wmax (no floor)" means no
# REAP stability floor; make_drop_map's generic floor (--floor-count, top-F base-critical experts force-kept) is 32
# (31-33 reproduce, 34 does not). No router_shared_upweight: the published Coder is a pure slice.
set -euo pipefail
PY=${PY:?set PY to the python env}
REPO=${REPO:?set REPO to the omnimergekit checkout}
COMP=${COMP:?competence_ornith35b_targeted.json from p3b_competence_targeted.sh}
BASE=${BASE:?Ornith-1.5-35B-A3B bf16 dir}
OUT=${OUT:?output dir for the 184e Coder}
MAP=$REPO/recipes/ornith_1_5_35b_a3b_prune/results/drop_map_184e_coder_tc.regen.json
[ -e "$OUT" ] && { echo "refuse: $OUT exists"; exit 3; }

"$PY" "$REPO/recipes/qwen3_6_35b_a3b_prune/make_drop_map.py" --competence-map "$COMP" \
    --drop-count 72 --score tc --agg wmax \
    --cat-weight corpus_targeted_lcb=1.5 --cat-weight corpus_targeted_mpe=1.5 \
    --floor-count 32 --mtp-strategy global -o "$MAP"
cmp "$MAP" "$REPO/recipes/ornith_1_5_35b_a3b_prune/results/drop_map_184e_coder_tc.json" \
    && echo "P4_MAP_REPRODUCED" || { echo "P4_MAP_DIFFERS from the shipped map"; exit 2; }
"$PY" "$REPO/recipes/qwen3_6_35b_a3b_prune/expert_drop_qwen35b.py" --source-dir "$BASE" --drop-map "$MAP" --output-dir "$OUT"
echo "P4_ARMA_BUILD_DONE"
