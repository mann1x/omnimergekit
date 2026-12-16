#!/bin/bash
# bm-919: the two vLLM servers of the Qwen4-35B-A3B on-policy corpus (stock BF16, one per GPU: GPU0 :8330, GPU1 :8331).
#   servers.sh start [0] [1]   start the listed GPUs' servers that are not up (default both), wait until they serve
#   servers.sh stop  [0] [1]   stop them (TERM, then wait)
# Their lifetime is separate from the generators (gens.sh) and from P2 (p2_chain.sh): P2 keeps using :8331 after the
# replay parts are done. Server shape: see docs/plans/plan_bm919_qwen4_onpolicy_corpus.md (plain BF16 teacher: no MTP
# speculation, default KV dtype, tokenizer mode qwen4, card thinking sampler). Pid files $O/server_gpuN.pid; lines CO_SERVER_*.
# CO_* env (set by corpus27.sh) point the same script at another teacher: CO_DIR, CO_P2_DIR, CO_MODEL, CO_NAME, CO_PORT_BASE, CO_ARM, CO_EP.
set -u
D=/mnt/sdc/ml/qwen4; O=${CO_DIR:-$D/onpolicy}; mkdir -p $O; L=$O/p1p3.log; PB=${CO_PORT_BASE:-8330}
M=${CO_MODEL:-/mnt/sdc/ml/models/Qwen4-35B-A3B}; NAME=${CO_NAME:-qwen4-35b-a3b-bf16}; VLLM=${VLLM:-/mnt/sdc/envs/vllm-qwen4/bin/vllm}
SAMPLER='{"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 0.0, "repetition_penalty": 1.0}'
export XDG_CACHE_HOME=/mnt/sdc/envs/.cache TMPDIR=/mnt/sdc/envs/.tmp HF_HUB_OFFLINE=1 VLLM_ENGINE_READY_TIMEOUT_S=3600
export CUDA_DEVICE_ORDER=PCI_BUS_ID FLASHINFER_WORKSPACE_BASE=/mnt/sdc/envs/flashinfer_home
say(){ echo "[$(date -u +%FT%TZ)] $*" >> $L; }
up(){ curl -sf -m 10 http://127.0.0.1:$((PB + $1))/v1/models >/dev/null; }
act=${1:-}; shift || true; gpus=${*:-0 1}
case "$act" in
  start)
    for g in $gpus; do
      up $g && continue
      f=$(nvidia-smi --id=$g --query-gpu=memory.used --format=csv,noheader,nounits)
      [ "$f" -lt 2000 ] || { say "CO_SERVER_ABORT gpu$g busy ${f}MiB"; echo "GPU$g busy"; exit 3; }
      c0=$((g * 8)); c1=$((g * 8 + 7))
      ( CUDA_VISIBLE_DEVICES=$g setsid nohup taskset -c $c0-$c1 $VLLM serve $M --served-model-name $NAME --host 127.0.0.1 \
          --port $((PB + g)) --dtype bfloat16 --trust-remote-code --max-model-len 65536 --max-num-seqs 20 \
          --enable-prefix-caching --gpu-memory-utilization 0.92 --disable-flashinfer-autotune \
          --reasoning-parser qwen4 --enable-auto-tool-choice --tool-call-parser qwen4 \
          --override-generation-config "$SAMPLER" >> $O/vllm_gpu$g.log 2>&1 < /dev/null & echo $! > $O/server_gpu$g.pid ) > /dev/null 2>&1
    done
    for g in $gpus; do
      for i in $(seq 1 360); do up $g && break
        kill -0 "$(cat $O/server_gpu$g.pid)" 2>/dev/null || { say "CO_SERVER_FAIL gpu$g died: $(grep -a -iE 'error|exception|Traceback' $O/vllm_gpu$g.log | tail -1 | cut -c1-300)"; echo "gpu$g died"; exit 1; }
        sleep 10; done
      up $g || { say "CO_SERVER_FAIL gpu$g not ready after 60 min"; exit 1; }
      say "CO_SERVER_UP gpu$g $(nvidia-smi --id=$g --query-gpu=memory.used --format=csv,noheader) pid $(cat $O/server_gpu$g.pid)"
    done;;
  stop)
    for g in $gpus; do
      p=$(cat $O/server_gpu$g.pid 2>/dev/null); [ -n "$p" ] && kill -0 "$p" 2>/dev/null || { echo "gpu$g server not running"; continue; }
      case "$(ps -o args= -p "$p")" in *"vllm serve"*"--port $((PB + g))"*) ;; *) echo "pid $p is not the gpu$g vLLM: not killing"; continue;; esac
      kill -TERM "$p"; for i in $(seq 1 60); do kill -0 "$p" 2>/dev/null || break; sleep 2; done
      kill -0 "$p" 2>/dev/null && { echo "gpu$g server pid $p did not exit"; exit 1; }
      say "CO_SERVER_STOPPED gpu$g"
    done;;
  *) echo "usage: servers.sh start|stop [0] [1]"; exit 2;;
esac
