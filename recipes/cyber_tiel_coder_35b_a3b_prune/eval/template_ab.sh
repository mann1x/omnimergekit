#!/usr/bin/env bash
# Template identity A/B on the pruned 27B (owner 2026-12-01): A = Cyber-Tiel GGUF template (identity lead),
# B = Sharp v22.5.0 main (same template without the identity sentence). Same Q8_0, greedy (template default),
# humanevalplus_full via omk_eval --no-server against a llama-server started here with --chat-template-file.
# Serve flags = omk_eval llama_bench_defaults for code benches (--jinja --reasoning off): with deepseek reasoning on, the
# task's stop "\n```" fires inside the thinking channel and every content comes back empty (pass@1 0.0, run 2026-12-01).
set -euo pipefail
: "${GGUF:?Q8_0 gguf}" "${TOK:?HF dir of the built model (tokenizer)}" "${LLAMA:?llama.cpp dir}" "${REPO:?omnimergekit checkout}" "${PY:?python with lm_eval}" "${OUTD:?results dir}"
RD=$REPO/recipes/cyber_tiel_coder_35b_a3b_prune
export PATH="$(dirname "$PY"):$PATH"   # omk_eval spawns the lm-eval CLI of this env
PORT=${PORT:-8297}
for arm in ${ARMS:-A_identity B_noidentity}; do
  tpl=$RD/templates/cybertiel_sharp_v22.5.0_from_gguf.jinja; [ $arm = B_noidentity ] && tpl=$RD/templates/sharp_v22.5.0_main_no_identity.jinja
  [ -e "$OUTD/$arm/DONE" ] && { echo "skip $arm"; continue; }
  mkdir -p "$OUTD/$arm"
  "$LLAMA/build/bin/llama-server" -m "$GGUF" --port $PORT -ngl 999 -c 65536 --parallel 4 --jinja \
      --chat-template-file "$tpl" --reasoning off --no-warmup > "$OUTD/$arm/server.log" 2>&1 &
  spid=$!
  for i in $(seq 1 180); do curl -sf localhost:$PORT/health >/dev/null && break; kill -0 $spid || { echo "server died"; exit 1; }; sleep 5; done
  "$PY" "$REPO/eval/omk_eval.py" --model "$GGUF" --tokenizer "$TOK" --backend llama --no-server --port $PORT --template humanevalplus_full \
      --served-name "${NAME:-cybertiel27b}-$arm" --results-dir "$OUTD/$arm" --metadata template_arm=$arm --metadata template_sha=$(sha256sum "$tpl" | cut -c1-16) \
      > "$OUTD/$arm/omk_eval.log" 2>&1 && touch "$OUTD/$arm/DONE"
  kill $spid; wait $spid 2>/dev/null || true
done
for arm in ${ARMS:-A_identity B_noidentity}; do [ -e "$OUTD/$arm/DONE" ] || { echo "TEMPLATE_AB_FAIL $arm (see $OUTD/$arm/omk_eval.log)"; exit 1; }; done
echo TEMPLATE_AB_DONE
