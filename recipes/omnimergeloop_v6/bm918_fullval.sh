#!/bin/bash
# bm918_fullval.sh -- after bm918_train_ab.sh TAB_DONE: full 154-window held-out validation (no training, --steps 0) of
# phase-B ckpt_best and final vs the ckpt_200 baseline (torch_baseline_ckpt200). Log FV_* lines in bm918_fullval.log.
set -uo pipefail
D=/mnt/sdc/ml/bm918_loop; C=/mnt/sdc/omk-model-optimizer/code/omk-loop; M=/mnt/sdc/ml/models/Qwen3.8-27B-Omnimerge-v6
E=/mnt/sdc/omk-model-optimizer/runs/v6_onpolicy/corpus_v1; PY=/srv/ml/envs/envs/omk-modelopt/bin/python
log(){ echo "[fv $(date -u +%FT%TZ)] $*"; }
export CUDA_VISIBLE_DEVICES=1 PYTHONPATH=$C PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
log "FV_WAIT"
until grep -aqE "TAB_DONE|TAB_FAIL|TAB_STOP|TAB_DRAINED" $D/bm918_train_ab.log && ! ps -eo args | awk '/bm918_train_ab.sh/ && !/awk/' | grep -q .; do sleep 60; done
grep -aq TAB_DONE $D/bm918_train_ab.log || { log "FV_SKIP chain ended without TAB_DONE: $(tail -1 $D/bm918_train_ab.log)"; exit 1; }
for tag in best final; do
  ck=$D/runs/v6loop_b/ckpt_best.safetensors; [ $tag = final ] && ck=$D/runs/v6loop_b/final.safetensors
  O=$D/fullval_b_$tag
  [ -s $O/val.jsonl ] || ( cd $C && taskset -c 0-15 $PY -u -m omk_qad.loop.train --model $M --data $E/train.roles.jsonl \
      --train-limit 4 --eval $E/eval.roles.jsonl --val-n 154 --val-every 1 --steps 0 --seq-len 16384 --init-from $ck \
      --out $O ) > $O.log 2>&1
  log "FV_$tag $(python3 -c "import json; m=json.load(open('${ck%.safetensors}.json')); print('ckpt step', m.get('step'))") $(head -1 $O/val.jsonl 2>/dev/null | cut -c1-1200)"
done
log "FV_DONE"
