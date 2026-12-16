#!/bin/bash
# bm-928: imatrix worker of Qwen4-27B-A3B-Coder. Several run at once (3 per bs2 GPU on the Q8_0 base); each takes the
# next unclaimed part of the corpus, so GPUs that join late just take what is left. Resume = start workers again
# (finished parts are skipped, a part left by a dead worker is retaken after its lock is removed by gguf27_imatrix_unlock).
#   gguf27_imatrix_worker.sh GPU SLOT [WAIT_FILE WAIT_PATTERN]     stop all workers: touch $O/STOP
# Corpus: AtomicChat/calib-corpora builds/ornith-1.5-moe/calib_train.txt (sha256 7bdcf12b...), --parse-special, 512-token
# chunks, parts of 400 chunks, no perplexity pass. llama-imatrix spends its time in one CPU thread (the collector),
# which is why the work is split by process. The n-gram table stays on the host.
set -uo pipefail
GPU=${1:?gpu}; SLOT=${2:?slot}; WAITF=${3:-}; WAITP=${4:-}
Q=/mnt/sdc/ml/qwen4; G=$Q/gguf_27b; L=/mnt/sdc/ml/llama.cpp-b12386/build/bin
M=$G/Qwen4-27B-A3B-Coder-Q8_0.gguf; C=$Q/ac_corpus_ornith-1.5-moe/calib_train.txt; O=$G/imatrix_q8; mkdir -p $O
STEP=400; LAST=9200   # parts [0,400) ... [8800,9200) and [9200,end): 9,412 chunks expected
say() { echo "[$(date -u +%FT%TZ)] w$GPU.$SLOT $*"; }
if [ -n "$WAITF" ]; then n=0; until grep -a -q "$WAITP" "$WAITF" 2>/dev/null || [ -e $O/STOP ] || [ $n -ge 720 ]; do sleep 20; n=$((n+1)); done; fi
[ -s $M ] || { say "IMATW_FAIL no Q8_0 base"; exit 1; }
[ "$(sha256sum $C | cut -d' ' -f1)" = 7bdcf12b8bb3ea09dced71e78aa7ebd8da16f67a3ee032a02198d940fe929408 ] || { say "IMATW_FAIL corpus sha"; exit 1; }
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU TMPDIR=/mnt/sdc/envs/tmp XDG_CACHE_HOME=/mnt/sdc/envs/xdg_cache
sleep $((SLOT * 25))   # stagger the model loads of one GPU
for from in $(seq 0 $STEP $LAST); do
  [ -e $O/STOP ] && { say "IMATW_STOPPED"; exit 0; }
  p=$(printf 'part_%05d' $from)
  [ -e $O/$p.gguf ] && continue
  mkdir $O/$p.lock 2>/dev/null || continue
  n=$STEP; [ $from -eq $LAST ] && n=-1
  free=$(nvidia-smi -i $GPU --query-gpu=memory.total,memory.used --format=csv,noheader,nounits | awk -F, '{print $1-$2}')
  [ "${free:-0}" -ge 30000 ] || { say "IMATW_FAIL GPU$GPU has only ${free} MiB free"; rmdir $O/$p.lock; exit 1; }
  say "PART_START $p from $from chunks $n"
  $L/llama-imatrix -m $M -f $C --parse-special --no-ppl -c 512 -b 2048 -ngl 99 -t 2 -ot "per_layer_token_embd=CPU" \
    --from-chunk $from --chunks $n --output-format gguf -ofreq 400 -o $O/$p.part.gguf > $O/$p.log 2>&1; rc=$?
  if [ $rc -eq 0 ] && [ -s $O/$p.part.gguf ]; then mv $O/$p.part.gguf $O/$p.gguf; rmdir $O/$p.lock; say "PART_DONE $p"
  else say "PART_FAIL $p rc $rc: $(tail -n 2 $O/$p.log | tr '\n' ' ' | cut -c1-200)"; rmdir $O/$p.lock; exit 1; fi
done
say "IMATW_IDLE no part left"
