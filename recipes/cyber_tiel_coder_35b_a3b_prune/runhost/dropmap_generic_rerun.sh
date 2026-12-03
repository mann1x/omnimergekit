#!/bin/bash
# Rerun of the GENERIC step of dropmap_candidates_eval.sh (2026-12-03). The first run served -c 65536 --parallel 8 = 8192/slot and
#   omk_eval's slot gate REFUSED all 12 generic cells (gpqa_diamond_full needs thinking 12288 + headroom 4096 = 16384 per slot).
#   Fix: same -c 65536, --parallel 4 -> 16384/slot; templates untouched (max_gen_toks 4096 as before). New dir generic_p4/ (the
#   refused attempt's logs under generic/ are kept). Basis otherwise identical: Q8_0, --jinja --reasoning off, greedy. Markers: DG_*.
set -uo pipefail
D=/mnt/sdc/ml/cybertiel; REPO=/srv/ml/repos/omnimergekit
PYO=/srv/ml/envs/envs/omnimergekit/bin/python; LLAMA=/mnt/sdc/ml/llama.cpp-b12386; G=$D/gguf; PORT=8298; ts(){ date -u +%FT%TZ; }
export CUDA_VISIBLE_DEVICES=1 PATH="$(dirname $PYO):$PATH"
TOK=/mnt/sdc/ml/models/Cyber-Tiel-Coder-27B-A3B; E=$D/dropmap_candidates/generic_p4; mkdir -p $E
echo "[$(ts)] DG_START repo $(git -C $REPO rev-parse --short HEAD)"
serve() {  # gguf outdir
  $LLAMA/build/bin/llama-server -m "$1" --port $PORT -ngl 999 -c 65536 --parallel 4 --jinja --reasoning off --no-warmup > $2/server.log 2>&1 &
  spid=$!
  for i in $(seq 1 180); do curl -sf localhost:$PORT/health >/dev/null && return 0; kill -0 $spid || break; sleep 5; done
  kill $spid 2>/dev/null; return 1
}
stop() { kill $spid 2>/dev/null; wait $spid 2>/dev/null; }
score() { python3 -c "import json,glob,sys;f=sorted(glob.glob(sys.argv[1]+'/**/summary.json',recursive=True));print(json.load(open(f[-1])).get('score') if f else 'no-summary')" "$1" 2>/dev/null; }
for nm in rwA:Cyber-Tiel-Coder-27B-A3B-rwA-Q8_0 rwB:Cyber-Tiel-Coder-27B-A3B-rwB-Q8_0 coder:Cyber-Tiel-Coder-27B-A3B-Q8_0 35b:Cyber-Tiel-Coder-35B-A3B-Q8_0; do
  n=cybertiel-${nm%%:*}; [ "${nm%%:*}" = 35b ] || n=cybertiel-27b-${nm%%:*}; g=$G/${nm#*:}.gguf
  O=$E/$n; mkdir -p $O
  serve "$g" $O || { echo "[$(ts)] DG_SERVER_FAIL $n"; continue; }
  for t in gpqa_diamond_full ifeval_full gsm8k_100_qwen; do
    ( cd $REPO/eval && taskset -c 0-15 $PYO omk_eval.py --model "$g" --tokenizer $TOK --served-name $n --template $t --backend llama --no-server \
        --port $PORT --results-dir $O/$t --metadata generation.max_gen_toks=4096 ) > $O/$t.log 2>&1 \
      && echo "[$(ts)] DG_OK $n $t $(score $O/$t)" || echo "[$(ts)] DG_FAIL $n $t"
  done
  stop
done
echo "[$(ts)] DG_DONE"
