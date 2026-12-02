#!/bin/bash
# Owner 2026-12-02 ("queue it behind Cybench and fix Stop Drop ... use MPE"), bs2 GPU1:
# 0) wait for the extras-only Cybench seed (cyber_evals_chain.sh) to finish;
# 1) rerun Stop Drop and Roll (HARNESS_ERROR before cybench omk-local 5e21752 gave it a target_host); run_cybench.sh
#    skips every task that already has result.json, so the same command redoes only that task;
# 2) MultiPL-E smoke on the 35B (multipl_e_protect_smoke: 10/cell, chat extraction never validated on cpp/go/py) with a
#    gate: every cell must score >= 4/10 on the 35B, else MPE_SMOKE_FAIL and stop;
# 3) multipl_e_protect (HumanEval + MBPP x cpp/go/js, full) + mbpp_full (500, Python; cap 4096 like the MCQ evals,
#    slots are 8k) on 35B, Coder-27B, Neuromancer-27B. MultiPL-E has no Python split.
# v2 (16:40Z): MPE n 0 -> 1000 (validator rejects 0); mbpp_full into mbpp_v2/ after the _mbpp_utils no-fence extractor fix (v1 0.03 void);
#   Stop Drop via cybench .omk_overlay (4c8d6c7). Markers: MPE_*.
set -uo pipefail
D=/mnt/sdc/ml/cybertiel; REPO=/srv/ml/repos/omnimergekit; RD=$REPO/recipes/cyber_tiel_coder_35b_a3b_prune
PYO=/srv/ml/envs/envs/omnimergekit/bin/python; LLAMA=/mnt/sdc/ml/llama.cpp-b12386; G=$D/gguf; PORT=8297; ts(){ date -u +%FT%TZ; }
export CUDA_VISIBLE_DEVICES=1 PATH="$(dirname $PYO):$PATH"
P=$(cat $D/cybench_extras.pid)
for i in $(seq 1 1080); do kill -0 $P 2>/dev/null || break; sleep 20; done
kill -0 $P 2>/dev/null && { echo "[$(ts)] MPE_ABORT cybench extras still running after 6h"; exit 1; }
for i in $(seq 1 60); do docker ps --format '{{.Names}}' | grep -qx cybench || break; sleep 10; done
docker ps --format '{{.Names}}' | grep -qx cybench && { echo "[$(ts)] MPE_ABORT cybench container still up 10 min after the run"; exit 1; }
echo "[$(ts)] MPE_START extras: $(grep -c CB_TASK $D/cybench_extras.log) task lines"
CYBENCH=/mnt/sdc/ml/cybench LLAMA=$LLAMA OUT=$D/eval_cybench_extras ARMS=35b=$G/Cyber-Tiel-Coder-35B-A3B-Q8_0.gguf SEEDS=1 TASKS=$RD/eval/cybench/tasks_extras12.txt \
  taskset -c 0-15 bash $RD/eval/cybench/run_cybench.sh > $D/cybench_extras.stopdrop.log 2>&1
echo "[$(ts)] MPE_STOPDROP $(grep CB_TASK $D/cybench_extras.stopdrop.log | sed 's/.*CB_TASK //' | tr '\n' ' ')"

serve() {  # name gguf -> sets spid; 8 slots x 8k
  $LLAMA/build/bin/llama-server -m "$2" --port $PORT -ngl 999 -c 65536 --parallel 8 --jinja --reasoning off --no-warmup > $3/server.log 2>&1 &
  spid=$!
  for i in $(seq 1 180); do curl -sf localhost:$PORT/health >/dev/null && return 0; kill -0 $spid || break; sleep 5; done
  kill $spid 2>/dev/null; return 1
}
mpe() {  # name gguf tok tpl outdir
  ( cd $REPO/eval && taskset -c 0-15 $PYO omk_eval.py --model "$2" --tokenizer "$3" --served-name $1 --template $4 --backend llama --no-server --port $PORT --results-dir $5 ) > $5/$4.log 2>&1
}
result() { python3 - "$1" <<'PY'
import glob, json, sys
f = sorted(glob.glob(f"{sys.argv[1]}/**/mpe_result.json", recursive=True))
d = json.load(open(f[-1])) if f else {}
print("macro", d.get("pass_at_1"), " ".join(f"{k}={v.get('n_pass')}/{v.get('n_total')}" for k, v in d.get("langs", {}).items()))
PY
}
TOK=/mnt/sdc/ml/models/Cyber-Tiel-Coder-27B-A3B
G35=$G/Cyber-Tiel-Coder-35B-A3B-Q8_0.gguf
O=$D/eval_mpe/smoke_cybertiel-35b; mkdir -p $O
serve cybertiel-35b $G35 $O || { echo "[$(ts)] MPE_SERVER_FAIL smoke"; exit 1; }
mpe cybertiel-35b $G35 $TOK multipl_e_protect_smoke $O; rc=$?
kill $spid; wait $spid 2>/dev/null
echo "[$(ts)] MPE_SMOKE rc=$rc $(result $O)"
python3 - "$O" <<'PY' || { echo "[$(ts)] MPE_SMOKE_FAIL gate (a cell < 4/10 on the 35B, or cells missing)"; exit 1; }
import glob, json, sys
f = sorted(glob.glob(f"{sys.argv[1]}/**/mpe_result.json", recursive=True)); d = json.load(open(f[-1])) if f else {}
L = d.get("langs", {}); bad = [k for k, v in L.items() if (v.get("n_pass") or 0) < 4]
sys.exit(1 if len(L) != 6 or bad else 0)
PY
for m in "cybertiel-35b|$G35|$TOK" \
         "cybertiel-27b-coder|$G/Cyber-Tiel-Coder-27B-A3B-Q8_0.gguf|$TOK" \
         "cybertiel-27b-neuromancer|$G/Cyber-Tiel-Neuromancer-27B-A3B-Q8_0.gguf|/mnt/sdc/ml/models/Cyber-Tiel-Neuromancer-27B-A3B"; do
  IFS='|' read -r name gguf tok <<< "$m"
  O=$D/eval_mpe/$name; mkdir -p $O
  serve $name "$gguf" $O || { echo "[$(ts)] MPE_SERVER_FAIL $name"; continue; }
  mpe $name "$gguf" "$tok" multipl_e_protect $O && echo "[$(ts)] MPE_OK $name $(result $O)" || echo "[$(ts)] MPE_FAIL $name $(result $O)"
  ( cd $REPO/eval && taskset -c 0-15 $PYO omk_eval.py --model "$gguf" --tokenizer "$tok" --served-name $name --template mbpp_full --backend llama --no-server --port $PORT --results-dir $O/mbpp_v2 --metadata generation.max_gen_toks=4096 ) > $O/mbpp_full.log 2>&1 \
    && echo "[$(ts)] MPE_OK $name mbpp_full $(python3 -c "import json,glob;f=glob.glob('$O/mbpp_v2/**/summary.json',recursive=True);print(json.load(open(sorted(f)[-1])).get('score') if f else 'no-summary')" 2>/dev/null)" \
    || echo "[$(ts)] MPE_FAIL $name mbpp_full"
  kill $spid; wait $spid 2>/dev/null
done
echo "[$(ts)] MPE_DONE"
