#!/bin/bash
# bm-926: the same on-policy corpus scripts (servers.sh, gens.sh, gen_extra.sh, ctl.sh, p2_chain.sh) with the PRUNED
# release as teacher and generator: Qwen4-27B-A3B-Coder BF16 on vLLM, ports 8340 / 8341, capture dirs onpolicy_27b and
# onpolicy_27b_p2, automaticum arm qwen4-27b-coder-bf16-vllm-onpolicy. Owner 2026-12-16: the QAD corpus text and logits
# come from Qwen4 itself; same prompt files and held-out split as the stock corpus (bm-919).
#   corpus27.sh ctl.sh resume|status|drain|stop        corpus27.sh p2_chain.sh        corpus27.sh servers.sh start
#   corpus27.sh after_corpus27.sh       waits for both parts, closes the runs, stops the servers, builds corpus + card
set -u
HERE=$(cd "$(dirname "$0")" && pwd); D=/mnt/sdc/ml/qwen4
export CO_DIR=$D/onpolicy_27b CO_P2_DIR=$D/onpolicy_27b_p2 CO_MODEL=$D/release/Qwen4-27B-A3B-Coder CO_NAME=qwen4-27b-a3b-coder-bf16
export CO_PORT_BASE=8340 CO_ARM=qwen4-27b-coder-bf16-vllm-onpolicy CO_EP=qwen4-27b-coder-bf16-vllm-g1-8341 KEY_PREFIX=bm926-p2
# CORPUS_TAG=razor (owner 2026-12-17: full on-policy regen with the Razor-map 27B, now in the release dir): its own
# capture dirs, idempotency keys and corpus dir; the agentic runs of the same arm are taken from P2_SINCE on only, so
# the v1 corpus (onpolicy_27b*, corpus_27b_v1, its runs) is neither overwritten nor mixed in.
if [ "${CORPUS_TAG:-}" = razor ]; then
  export CO_DIR=$D/onpolicy_27b_razor CO_P2_DIR=$D/onpolicy_27b_razor_p2 KEY_PREFIX=bm926r-p2
  export CORPUS_OUT=$D/corpus_27b_razor P2_SINCE=2026-12-18T02:00:00Z CORPUS_TITLE="corpus_27b_razor (Razor map)"
elif [ "${CORPUS_TAG:-}" = cpmath ]; then
  # bm-926 pass 2 (owner 2026-12-25): competitive-programming + math tier, same teacher/sampler/servers, own dirs.
  export CO_DIR=$D/onpolicy_27b_cpmath CO_P2_DIR=$D/onpolicy_27b_cpmath_p2 KEY_PREFIX=bm926cm
  export CORPUS_OUT=$D/corpus_27b_cpmath CORPUS_TITLE="corpus_27b_cpmath (cp + math tier)"
elif [ -n "${CORPUS_TAG:-}" ]; then echo "unknown CORPUS_TAG ${CORPUS_TAG}"; exit 2; fi
export CO_WRAP="corpus27.sh "
s=${1:?script}; shift
case $s in servers.sh|gens.sh|gen_extra.sh|ctl.sh|p2_chain.sh|corpus_build.sh|after_corpus27.sh|cpmath_gen.sh) exec bash "$HERE/$s" "$@";; *) echo "unknown script $s"; exit 2;; esac
