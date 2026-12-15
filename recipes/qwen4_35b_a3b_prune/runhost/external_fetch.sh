#!/bin/bash
# bm-919: the published keep lists and benchmark files of other Qwen4-35B-A3B prunes (public Hub files, no token).
#   external_fetch.sh OUT_DIR
set -u
O=${1:?out dir}; mkdir -p "$O"; cd "$O" || exit 1
get() { curl -s -f -L -m 120 -A curl -o "$3" "https://huggingface.co/$1/resolve/main/$2" || echo "FETCH_FAIL $1 $2"; }
get yanauto/Qwen4-27B-A3B-Heretic-REAP-GGUF reap_pruning_manifest.json yanauto.reap_pruning_manifest.json
get yanauto/Qwen4-27B-A3B-Heretic-REAP-GGUF reap_sweep_report.json yanauto.reap_sweep_report.json
get yanauto/Qwen4-27B-A3B-Heretic-REAP-GGUF reap_ppl_screen.json yanauto.reap_ppl_screen.json
get mchen04/Qwen4-35B-A3B-REAP192-8bit-MLX reap_manifest.json mchen04.reap_manifest.json
get mchen04/Qwen4-35B-A3B-REAP192-8bit-MLX eval_receipt.json mchen04.eval_receipt.json
get barozp/Qwen4-29B-A3B-Pruned-GGUF keep_l205.json barozp.keep_l205.json
get swarmagents/Qwen4-35B-A3B-Bonsai-GGUF reap192_keep_set.json swarmagents.reap192_keep_set.json
get ivanessalingren/Qwen4-35B-A3B-REAP192-MTP-GGUF benchmarks_a100.json ivanessalingren.benchmarks_a100.json
sha256sum ./*.json > SHA256SUMS; wc -c ./*.json | tail -1
