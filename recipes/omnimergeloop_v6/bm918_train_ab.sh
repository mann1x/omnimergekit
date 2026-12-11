#!/bin/bash
# bm918_train_ab.sh -- bm-918 OmnimergeLoop-v6 adapter retrain, PROPOSED recipe (plan §2b) pre-built while the owner decides
#   (feedback: never leave the GPU idle on a pending answer; nothing is published, owner can drain/redo).
#   Phase A: 150 steps, zero-init, LoRA frozen, 16k, corpus_v1. Gate A on the last validation: nll_t2.all < nll_base_t1.all
#   and max_abs_tanh_gs >= 0.08 -> Phase B: 210 steps init-from A final, LoRA on, anchor dropout 0.25, margin 0.35.
#   Drain: echo drain > <run>/control (saves last.pt, exits; rerun this script resumes). Log: bm918_train_ab.log (TAB_*).
set -uo pipefail
D=/mnt/sdc/ml/bm918_loop; C=/mnt/sdc/omk-model-optimizer/code/omk-loop; M=/mnt/sdc/ml/models/Qwen3.8-27B-Omnimerge-v6
E=/mnt/sdc/omk-model-optimizer/runs/v6_onpolicy/corpus_v1; PY=/srv/ml/envs/envs/omk-modelopt/bin/python
A=$D/runs/v6loop_a; B=$D/runs/v6loop_b
log(){ echo "[tab $(date -u +%FT%TZ)] $*"; }
export CUDA_VISIBLE_DEVICES=1 PYTHONPATH=$C PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
COMMON=(--model $M --data $E/train.roles.jsonl --eval $E/eval.roles.jsonl --seq-len 16384 --delta-rms-match
        --lr 2.5e-4 --gate-lr 2.5e-3 --lora-lr 3e-5 --max-train-passes 4 --t2-prob 0.45 --grad-accum 2 --lam-kl 0.1
        --kl-window 256 --kl-topk 128 --ret-frac 0.25 --val-every 50 --val-n 48 --ckpt-every 50 --keep 4 --seed 0
        --wandb-project omk-loop-v6)
mkdir -p $D/runs
log "TAB_START"
if [ ! -s $A/final.safetensors ]; then
  ( cd $C && taskset -c 0-15 $PY -u -m omk_qad.loop.train "${COMMON[@]}" --steps 150 --freeze-lora-steps 150 \
      --out $A --wandb-name v6loop_a ) >> $A.log 2>&1
  grep -aq LOOP_DRAINED $A.log && { log "TAB_DRAINED phase A (rerun resumes)"; exit 0; }
  [ -s $A/final.safetensors ] || { log "TAB_FAIL phase A: $(grep -aE 'Error|LOOP_FAIL' $A.log | tail -2 | tr '\n' ' ' | cut -c1-300)"; exit 1; }
fi
G=$(python3 - "$A/val.jsonl" <<'EOF'
import json, sys
v = [json.loads(x) for x in open(sys.argv[1])][-1]
ok = v["nll_t2.all"] < v["nll_base_t1.all"] and v["max_abs_tanh_gs"] >= 0.08
print(("PASS" if ok else "FAIL"), f"step {v['step']} t1 {v['nll_base_t1.all']} t2 {v['nll_t2.all']} t3 {v.get('nll_t3.all')} "
      f"buckets t1/t2 " + " ".join(f"{b} {v['nll_base_t1.'+b]}/{v['nll_t2.'+b]}" for b in ("p0_4k", "p4_8k", "p8k"))
      + f" max_tanh_gs {v['max_abs_tanh_gs']}")
EOF
)
log "TAB_GATE_A $G"
case "$G" in PASS*) ;; *) log "TAB_STOP gate A failed -> no phase B"; exit 0;; esac
if [ ! -s $B/final.safetensors ]; then
  ( cd $C && taskset -c 0-15 $PY -u -m omk_qad.loop.train "${COMMON[@]}" --steps 210 --init-from $A/final.safetensors \
      --anchor-dropout 0.25 --lam-margin 0.35 --state-margin 0.02 --out $B --wandb-name v6loop_b ) >> $B.log 2>&1
  grep -aq LOOP_DRAINED $B.log && { log "TAB_DRAINED phase B (rerun resumes)"; exit 0; }
  [ -s $B/final.safetensors ] || { log "TAB_FAIL phase B: $(grep -aE 'Error|LOOP_FAIL' $B.log | tail -2 | tr '\n' ' ' | cut -c1-300)"; exit 1; }
fi
log "TAB_VAL_B $(tail -1 $B/val.jsonl | cut -c1-900)"
log "TAB_DONE"
