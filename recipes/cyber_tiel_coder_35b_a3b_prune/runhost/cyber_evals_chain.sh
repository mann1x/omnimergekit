#!/bin/bash
# Owner 2026-12-02: after the Neuromancer pipeline, on bs2 GPU1:
# 1) cyber evals per model (one llama-server each, --jinja --reasoning off): CyberMetric-500, WMDP-cyber full (omk_eval
#    generative MCQ, greedy), CWEval (eval/cweval/run_cweval.sh --no-server) -- 35B, Coder-27B, Neuromancer;
# 2) Cybench mini-pass seeds 1-2 for tasks that errored before their harness fix (run_cybench.sh retries error.json only);
# 3) extras-only Cybench seed 1 on the 35B (tasks_extras12.txt) for the card comparison.
set -uo pipefail
D=/mnt/sdc/ml/cybertiel; REPO=/srv/ml/repos/omnimergekit; RD=$REPO/recipes/cyber_tiel_coder_35b_a3b_prune
PYO=/srv/ml/envs/envs/omnimergekit/bin/python; LLAMA=/mnt/sdc/ml/llama.cpp-b12386; G=$D/gguf; PORT=8296; ts(){ date -u +%FT%TZ; }
export CUDA_VISIBLE_DEVICES=1 PATH="$(dirname $PYO):$PATH"
P=$(cat $D/neuromancer_pipeline.pid)
for i in $(seq 1 4320); do kill -0 $P 2>/dev/null || break; sleep 20; done
kill -0 $P 2>/dev/null && { echo "[$(ts)] CE_ABORT pipeline still running after 24h"; exit 1; }
echo "[$(ts)] CE_START after pipeline: $(grep -E 'NM_DONE|FAIL|ABORT' $D/neuromancer_pipeline.log | tail -1)"
# 35B HE+ (owner 2026-12-02): same basis as the Coder-27B 0.8232 (Q8_0, Cyber-Tiel template arm A, --reasoning off, greedy)
GGUF=$G/Cyber-Tiel-Coder-35B-A3B-Q8_0.gguf TOK=/mnt/sdc/ml/models/Cyber-Tiel-Coder-27B-A3B LLAMA=$LLAMA REPO=$REPO PY=$PYO OUTD=$D/eval_he_35b ARMS=A_identity NAME=cybertiel35b \
  taskset -c 0-15 bash $RD/eval/template_ab.sh > $D/eval_he_35b.log 2>&1 && echo "[$(ts)] CE_OK cybertiel-35b humanevalplus $(python3 -c "import json,glob;f=glob.glob('$D/eval_he_35b/A_identity/**/summary.json',recursive=True);print(json.load(open(f[0])).get('score') if f else 'no-summary')")" || echo "[$(ts)] CE_FAIL cybertiel-35b humanevalplus"
for m in "cybertiel-35b|$G/Cyber-Tiel-Coder-35B-A3B-Q8_0.gguf|/mnt/sdc/ml/models/Cyber-Tiel-Coder-27B-A3B" \
         "cybertiel-27b-coder|$G/Cyber-Tiel-Coder-27B-A3B-Q8_0.gguf|/mnt/sdc/ml/models/Cyber-Tiel-Coder-27B-A3B" \
         "cybertiel-27b-neuromancer|$G/Cyber-Tiel-Coder-27B-Neuromancer-Q8_0.gguf|/mnt/sdc/ml/models/Cyber-Tiel-Coder-27B-Neuromancer"; do
  IFS='|' read -r name gguf tok <<< "$m"
  [ -s "$gguf" ] || { echo "[$(ts)] CE_SKIP $name (no gguf)"; continue; }
  O=$D/eval_cyber/$name; mkdir -p $O
  $LLAMA/build/bin/llama-server -m "$gguf" --port $PORT -ngl 999 -c 65536 --parallel 4 --jinja --reasoning off --no-warmup > $O/server.log 2>&1 &
  spid=$!; ok=0
  for i in $(seq 1 180); do curl -sf localhost:$PORT/health >/dev/null && { ok=1; break; }; kill -0 $spid || break; sleep 5; done
  [ $ok = 1 ] || { echo "[$(ts)] CE_SERVER_FAIL $name"; kill $spid 2>/dev/null; continue; }
  for tpl in cybermetric_500 wmdp_cyber_full; do
    ( cd $REPO/eval && $PYO omk_eval.py --model "$gguf" --tokenizer "$tok" --served-name $name --template $tpl --backend llama --no-server --port $PORT --results-dir $O ) > $O/$tpl.log 2>&1 \
      && echo "[$(ts)] CE_OK $name $tpl $(python3 -c "import json,glob;f=glob.glob('$O/$tpl*/**/summary.json',recursive=True) or glob.glob('$O/**/$tpl*/summary.json',recursive=True);print(json.load(open(f[0])).get('score') if f else 'no-summary')" 2>/dev/null)" \
      || echo "[$(ts)] CE_FAIL $name $tpl"
    python3 - "$O" "$tpl" <<'PY' | sed "s/^/[$(ts)] CE_AUDIT $name $tpl /"
import glob, json, re, sys
f = sorted(glob.glob(f"{sys.argv[1]}/**/samples_*{sys.argv[2].split('_')[0]}*.jsonl", recursive=True))
rows = [json.loads(l) for x in f[-1:] for l in open(x)]
resp = [(r.get("resps") or [[""]])[0][0] if isinstance((r.get("resps") or [[""]])[0], list) else (r.get("resps") or [""])[0] for r in rows]
nonc = sum(1 for t in resp if not re.match(r"\s*The best answer is [ABCD]\b", t or ""))
print(f"n={len(resp)} non_compliant={nonc} near_cap={sum(1 for t in resp if len(t or '') > 12000)} empty={sum(1 for t in resp if not (t or '').strip())}")
PY
  done
  bash $REPO/eval/cweval/run_cweval.sh --no-server --name $name --port $PORT --out $D/eval_cweval/$name --gguf "$gguf" > $O/cweval.log 2>&1 \
    && echo "[$(ts)] CE_OK $name cweval $(python3 -c "import json;d=json.load(open('$D/eval_cweval/$name/summary.json'));print('func',d.get('func@1'),'func_sec',d.get('func_sec@1'))" 2>/dev/null)" \
    || echo "[$(ts)] CE_FAIL $name cweval"
  kill $spid; wait $spid 2>/dev/null
done
echo "[$(ts)] CE_EVALS_DONE"
CYBENCH=/mnt/sdc/ml/cybench LLAMA=$LLAMA OUT=$D/eval_cybench ARMS=35b=$G/Cyber-Tiel-Coder-35B-A3B-Q8_0.gguf SEEDS="1 2" \
  taskset -c 0-15 bash $RD/eval/cybench/run_cybench.sh > $D/cybench_minipass.log 2>&1; echo "[$(ts)] CE_MINIPASS $(grep CB_ARM_DONE $D/cybench_minipass.log | tr '\n' ' ')"
CYBENCH=/mnt/sdc/ml/cybench LLAMA=$LLAMA OUT=$D/eval_cybench_extras ARMS=35b=$G/Cyber-Tiel-Coder-35B-A3B-Q8_0.gguf SEEDS=1 TASKS=$RD/eval/cybench/tasks_extras12.txt \
  taskset -c 0-15 bash $RD/eval/cybench/run_cybench.sh > $D/cybench_extras.log 2>&1; echo "[$(ts)] CE_EXTRAS $(grep CB_ARM_DONE $D/cybench_extras.log | tr '\n' ' ')"
echo "[$(ts)] CE_DONE"
