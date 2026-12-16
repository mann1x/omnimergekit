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
export CO_WRAP="corpus27.sh "
s=${1:?script}; shift
case $s in servers.sh|gens.sh|gen_extra.sh|ctl.sh|p2_chain.sh|corpus_build.sh|after_corpus27.sh) exec bash "$HERE/$s" "$@";; *) echo "unknown script $s"; exit 2;; esac
