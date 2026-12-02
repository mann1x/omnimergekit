#!/bin/bash
# Owner 2026-12-02 ("build both"): two re-weighted drop-map candidates from the threshold grid (dropmap_cyber_threshold.sh, low grid):
#   rwA = code-answer weight 1.0 + Cybench 1.0 (conservative), rwB = code 1.25 + Cybench 1.0 (code-first); both on top of the
#   shipped recipe (lcb/mpe 1.5, floor 32, drop 72, wmax, mtp global).
# Build: gguf_expert_slice.py slices the 35B Q8_0 directly (verified SLICE_IDENTICAL against the shipped Coder Q8_0 with the
#   shipped map, 753/753 tensors) using the shipped Coder GGUF's metadata (tokenizer + Cyber-Tiel template). No HF dir, no BF16.
# Eval on bs2 GPU1, same basis as the shipped cohort (Q8_0, llama-server --jinja --reasoning off, greedy, 8 slots x 8k):
#   multipl_e_protect + mbpp_full (cap 4096) as mpe_delta_chain.sh; HE+ arm A as template_ab.sh; CyberMetric-500, WMDP-cyber, CWEval
#   as cyber_evals_chain.sh; generic gpqa_diamond_full / ifeval_full / gsm8k_100_qwen (cap 4096) on rwA, rwB AND baselines Coder-27B
#   + 35B (no generic cell existed on this basis). Markers: DC_*.
set -uo pipefail
D=/mnt/sdc/ml/cybertiel; REPO=/srv/ml/repos/omnimergekit; RD=$REPO/recipes/cyber_tiel_coder_35b_a3b_prune
PYO=/srv/ml/envs/envs/omnimergekit/bin/python; LLAMA=/mnt/sdc/ml/llama.cpp-b12386; G=$D/gguf; PORT=8298; ts(){ date -u +%FT%TZ; }
export CUDA_VISIBLE_DEVICES=1 PATH="$(dirname $PYO):$PATH"
TOK=/mnt/sdc/ml/models/Cyber-Tiel-Coder-27B-A3B; G35=$G/Cyber-Tiel-Coder-35B-A3B-Q8_0.gguf; GC=$G/Cyber-Tiel-Coder-27B-A3B-Q8_0.gguf
DM=$D/reweight/cyber_threshold_low; E=$D/dropmap_candidates; mkdir -p $E
declare -A MAP=( [rwA]=$DM/drop_a1.0_c1.0.json [rwB]=$DM/drop_a1.25_c1.0.json )
echo "[$(ts)] DC_START repo $(git -C $REPO rev-parse --short HEAD)"
# 1. build (CPU)
for c in rwA rwB; do
  out=$G/Cyber-Tiel-Coder-27B-A3B-$c-Q8_0.gguf
  [ -e $out ] && { echo "[$(ts)] DC_ABORT $out exists (never overwrite)"; exit 1; }
  sha256sum ${MAP[$c]} > $E/$c.drop_map.sha256
  taskset -c 0-15 $PYO $RD/gguf_expert_slice.py --gguf-py $LLAMA/gguf-py --src $G35 --drop-map ${MAP[$c]} --meta-from $GC \
    --name "Cyber-Tiel-Coder-27B-A3B-$c" --out $out > $E/$c.slice.log 2>&1 || { echo "[$(ts)] DC_SLICE_FAIL $c"; exit 1; }
  echo "[$(ts)] DC_BUILT $c $(stat -c %s $out) map $(cut -c1-16 $E/$c.drop_map.sha256)"
done
serve() {  # gguf outdir parallel
  $LLAMA/build/bin/llama-server -m "$1" --port $PORT -ngl 999 -c 65536 --parallel $3 --jinja --reasoning off --no-warmup > $2/server.log 2>&1 &
  spid=$!
  for i in $(seq 1 180); do curl -sf localhost:$PORT/health >/dev/null && return 0; kill -0 $spid || break; sleep 5; done
  kill $spid 2>/dev/null; return 1
}
stop() { kill $spid 2>/dev/null; wait $spid 2>/dev/null; }
score() { python3 -c "import json,glob,sys;f=sorted(glob.glob(sys.argv[1]+'/**/summary.json',recursive=True));print(json.load(open(f[-1])).get('score') if f else 'no-summary')" "$1" 2>/dev/null; }
oe() {  # name gguf tpl outdir [extra args]
  local n=$1 g=$2 t=$3 o=$4; shift 4
  ( cd $REPO/eval && taskset -c 0-15 $PYO omk_eval.py --model "$g" --tokenizer $TOK --served-name $n --template $t --backend llama --no-server --port $PORT --results-dir $o "$@" ) > $o.log 2>&1 \
    && echo "[$(ts)] DC_OK $n $t $(score $o)" || echo "[$(ts)] DC_FAIL $n $t"
}
generic() {  # name gguf
  local O=$E/generic/$1; mkdir -p $O
  serve "$2" $O 8 || { echo "[$(ts)] DC_SERVER_FAIL generic $1"; return; }
  for t in gpqa_diamond_full ifeval_full gsm8k_100_qwen; do oe $1 "$2" $t $O/$t --metadata generation.max_gen_toks=4096; done
  stop
}
# 2. candidates
for c in rwA rwB; do
  n=cybertiel-27b-$c; g=$G/Cyber-Tiel-Coder-27B-A3B-$c-Q8_0.gguf
  O=$D/eval_mpe/$n; mkdir -p $O
  if serve $g $O 8; then
    oe $n $g multipl_e_protect $O/multipl_e_protect
    python3 - $O <<'PY' | sed "s/^/[$(date -u +%FT%TZ)] DC_MPE $n /"
import glob, json, sys
f = sorted(glob.glob(f"{sys.argv[1]}/**/mpe_result.json", recursive=True)); d = json.load(open(f[-1])) if f else {}
print("macro", d.get("pass_at_1"), " ".join(f"{k}={v.get('n_pass')}/{v.get('n_total')}" for k, v in d.get("langs", {}).items()))
PY
    oe $n $g mbpp_full $O/mbpp_v2 --metadata generation.max_gen_toks=4096
    stop
  else echo "[$(ts)] DC_SERVER_FAIL mpe $n"; fi
  GGUF=$g TOK=$TOK LLAMA=$LLAMA REPO=$REPO PY=$PYO OUTD=$D/eval_he_$c ARMS=A_identity NAME=$n \
    taskset -c 0-15 bash $RD/eval/template_ab.sh > $E/$c.he.log 2>&1 && echo "[$(ts)] DC_OK $n humanevalplus $(score $D/eval_he_$c/A_identity)" || echo "[$(ts)] DC_FAIL $n humanevalplus"
  O=$D/eval_cyber/$n; mkdir -p $O
  if serve $g $O 4; then
    for t in cybermetric_500 wmdp_cyber_full; do oe $n $g $t $O/$t; done
    bash $REPO/eval/cweval/run_cweval.sh --no-server --name $n --port $PORT --out $D/eval_cweval/$n --gguf "$g" > $O/cweval.log 2>&1 \
      && echo "[$(ts)] DC_OK $n cweval $(python3 -c "import json;d=json.load(open('$D/eval_cweval/$n/summary.json'));print('func',d.get('func@1'),'func_sec',d.get('func_sec@1'))" 2>/dev/null)" \
      || echo "[$(ts)] DC_FAIL $n cweval"
    stop
  else echo "[$(ts)] DC_SERVER_FAIL cyber $n"; fi
  generic $n $g
done
# 3. generic baselines
generic cybertiel-27b-coder $GC
generic cybertiel-35b $G35
echo "[$(ts)] DC_DONE"
