#!/bin/bash
# bm918_loop_chain.sh -- bm-918 PyTorch port, GPU stages on bs2 GPU1 (claim 27749bb0d9b1), after the step-0 NLL probe.
#   Owner 2026-12-10 19:08 "yes start the port". Code = omk-model-optimizer 90cb84321 deployed to code/omk-loop.
#   0. wait for the NLL probe's OWN end marker (NLLP_DONE / Traceback in nllp_v31_e3.log) and its process gone
#   1. parity MLX side  : upstream LoopedQwen38 + ckpt_200 on v6 BF16, 6 held-out scored windows at 4k, T=1/2/3 -> parity_mlx.npz
#   2. parity torch side: omk_qad.loop.LoopedModel, same inputs -> parity.json (bug-1090 gate: scored positions of the
#      first 6 windows WITH scored targets; T=1 = plain v6 floor; T>1 kl <= max(1e-3, 2*floor), top1 >= floor - 0.005)
#   3. trainer memory smoke at 16k (3 steps, T forced 4, grad-accum 1) -> s/step + peak; on OOM retry at 8k
# Log: bm918_loop_chain.log (LCH_* lines). Rerun-safe: finished stages (their output files) are skipped.
set -uo pipefail
D=/mnt/sdc/ml/bm918_loop; C=/mnt/sdc/omk-model-optimizer/code/omk-loop; M=/mnt/sdc/ml/models/Qwen3.8-27B-Omnimerge-v6
A=/mnt/sdc/ml/looped_v6/publish/ckpt_200.safetensors; E=/mnt/sdc/omk-model-optimizer/runs/v6_onpolicy/corpus_v1
log(){ echo "[lch $(date -u +%FT%TZ)] $*"; }
export CUDA_VISIBLE_DEVICES=1
log "LCH_START"
while :; do
  if grep -aqE "NLLP_DONE|Traceback" $D/nllp_v31_e3.log 2>/dev/null && ! ps -eo args | awk '/bm918_nll_probe/ && !/awk/' | grep -q .; then break; fi
  sleep 60
done
log "LCH_PROBE_END $(grep -aE 'NLLP_DONE|Error' $D/nllp_v31_e3.log | tail -1 | cut -c1-160)"
if [ ! -s $D/parity_mlx.npz ]; then
  log "LCH_PARITY_MLX start"
  ( export CUDA_HOME=/usr/local/cuda-12.8 MLX_USE_CUDA_GRAPHS=0 MLX_PTX_CACHE_DIR=$D/ptx_cache032  # file run: no torch import
    cd $D/src && taskset -c 0-15 /srv/ml/envs/mlx032/bin/python -u $C/omk_qad/loop/parity.py mlx --src $D/src --model $M \
      --adapter $A --data $E/eval.roles.jsonl --rows 6 --len 4096 --out $D/parity_mlx.npz ) > $D/parity_mlx.log 2>&1
  grep -aq PAR_MLX_DONE $D/parity_mlx.log || { log "LCH_FAIL parity mlx: $(tail -2 $D/parity_mlx.log | tr '\n' ' ' | cut -c1-300)"; exit 1; }
fi
log "LCH_PARITY_MLX $(grep -a PAR_MLX $D/parity_mlx.log | tr '\n' ' ' | cut -c1-400)"
if [ ! -s $D/parity.json ]; then
  ( cd $C && PYTHONPATH=$C taskset -c 0-15 /srv/ml/envs/envs/omk-modelopt/bin/python -u -m omk_qad.loop.parity torch \
      --model $M --adapter $A --data $E/eval.roles.jsonl --rows 6 --len 4096 --ref $D/parity_mlx.npz --out $D/parity.json ) \
      > $D/parity_torch.log 2>&1
fi
log "LCH_PARITY $(grep -aE 'PAR_ROW |PAR_PASS|PAR_FAIL|Error' $D/parity_torch.log | tr '\n' ' ' | cut -c1-1500)"
grep -aq PAR_PASS $D/parity_torch.log || { log "LCH_FAIL parity gate not passed (see parity.json / parity_torch.log); no trainer smoke"; exit 1; }
for L in 16384 8192; do
  O=$D/torch_smoke_$L
  ( cd $C && PYTHONPATH=$C PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True taskset -c 0-15 \
      /srv/ml/envs/envs/omk-modelopt/bin/python -u -m omk_qad.loop.train --model $M --data $E/train.roles.jsonl \
      --out $O --seq-len $L --steps 3 --grad-accum 1 --force-passes 4 --val-every 0 --ckpt-every 1000 \
      --delta-rms-match --lr 2.5e-4 --gate-lr 2.5e-3 --train-limit 8 ) > $O.log 2>&1
  log "LCH_SMOKE L=$L $(grep -aE '^\[loop .*\] step |LOOP_DONE|Error|OutOfMemory' $O.log | tr '\n' ' ' | cut -c1-900)"
  grep -aq LOOP_DONE $O.log && break
done
log "LCH_DONE"
