#!/usr/bin/env bash
# Cyber-Tiel-Coder-27B-A3B: every step, in order, as run on bs2 2026-12-01 (runhost/ holds the bs2 copies verbatim).
# Env: PY_T=transformers>=5.5 python (bs2 omk-modelopt), PY_O=omnimergekit python, LLAMA=llama.cpp b12386 checkout.
set -euo pipefail
: "${PY_T:?}" "${PY_O:?}" "${LLAMA:?}" "${WORK:?work dir}" "${MODELS:?models dir}"
REPO=$(cd "$(dirname "$0")/../.." && pwd); RD=$REPO/recipes/cyber_tiel_coder_35b_a3b_prune
SRC=$MODELS/Huihui-Ornith-1.5-35B-A3B-abliterated; OUT=$MODELS/Cyber-Tiel-Coder-27B-A3B
TPL=$RD/templates/cybertiel_27b_sharp_v22.5.0_noappend.jinja   # sha b725155f: the GGUF template (b629ec1f) without appending the lead to a client system prompt (owner 2026-12-01)
TPL_CORPUS=$RD/templates/cybertiel_sharp_v22.5.0_from_gguf.jinja   # corpus render (no client system prompt: byte-identical output)
ORNITH_CORPUS=${ORNITH_CORPUS:?router_calib_corpus_ornith_full.jsonl (backup_models scripts/ornith_prune_results/results)}

# 1. bf16 source, pinned (runhost/get_bf16.sh): huihui-ai/Huihui-Ornith-1.5-35B-A3B-abliterated @ 7269f0953054d68b3cacbd9ad729921258732007
# 2. Sharp-rendered corpus (rowmap src_line/src_sha in every row)
"$PY_T" "$RD/build_sharp_corpus.py" --src "$ORNITH_CORPUS" --tok "$SRC" --template "$TPL_CORPUS" \
    --out "$WORK/router_calib_corpus_cybertiel_sharp_full.jsonl"
# 3. competence maps: tc-only (recipe input) + full tc/wnorm/neuron_act (runhost/maps.sh; GPU, CUDA_VISIBLE_DEVICES set)
#    expert_neuron_analysis_v5_targeted.py = gemma4/neuron_analysis/expert_neuron_analysis_v5_targeted.py
#    --model $SRC --device cuda:0 --corpus <corpus> --corpus-cat-field bench [--tc-only] --checkpoint-every 25
# 4. drop map = Ornith Coder recipe (writes its .provenance.json)
"$PY_O" "$REPO/recipes/qwen3_6_35b_a3b_prune/make_drop_map.py" --competence-map "$WORK/competence_cybertiel_tc.json" \
    --drop-count 72 --score tc --agg wmax --cat-weight corpus_targeted_lcb=1.5 --cat-weight corpus_targeted_mpe=1.5 \
    --floor-count 32 --mtp-strategy global -o "$WORK/drop_map_184e_cybertiel_coder_tc.json"
# 5. pure-slice build (writes $OUT/omk_provenance.json)
"$PY_T" "$REPO/recipes/qwen3_6_35b_a3b_prune/expert_drop_qwen35b.py" --source-dir "$SRC" \
    --drop-map "$WORK/drop_map_184e_cybertiel_coder_tc.json" --output-dir "$OUT"
# 6. Sharp template into the built model (the build copies the source's Ornith template; original kept)
cp -n "$OUT/chat_template.jinja" "$OUT/chat_template.ornith_original.jinja.txt"
cp "$TPL" "$OUT/chat_template.jinja"
"$PY_T" - "$OUT" "$TPL" <<'PY'
import json, sys
o, t = sys.argv[1], open(sys.argv[2], encoding="utf-8").read()
c = json.load(open(f"{o}/tokenizer_config.json")); c["chat_template"] = t
json.dump(c, open(f"{o}/tokenizer_config.json", "w"), ensure_ascii=False, indent=2)
PY
# 7. BF16 GGUF (template embedded; check KV tokenizer.chat_template sha == b629ec1f) + quants
"$PY_O" "$LLAMA/convert_hf_to_gguf.py" "$OUT" --outtype bf16 --outfile "$WORK/Cyber-Tiel-Coder-27B-A3B-BF16.gguf"
echo RECIPE_DONE
