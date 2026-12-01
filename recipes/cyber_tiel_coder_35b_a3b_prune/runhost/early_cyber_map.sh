#!/bin/bash
# bm-908 early cyber map (owner 2026-12-01 "get there sooner"): after Cybench 35B seed 1, pause Cybench, build the cyber
# corpus from seed-1 PASS traces (full + split halves by task), tc maps on GPU1, drop maps with corpus_targeted_cyber,
# movement vs the coder map and vs the split-half noise floor, then resume Cybench seeds 2-3 + the error-retry pass.
set -uo pipefail
D=/mnt/sdc/ml/cybertiel; REPO=/srv/ml/repos/omnimergekit; RD=$REPO/recipes/cyber_tiel_coder_35b_a3b_prune
PYT=/srv/ml/envs/envs/omk-modelopt/bin/python; PYO=/srv/ml/envs/envs/omnimergekit/bin/python
M=/mnt/sdc/ml/models/Huihui-Ornith-1.5-35B-A3B-abliterated; TPL=$RD/templates/cybertiel_sharp_v22.5.0_from_gguf.jinja
ANA=$REPO/gemma4/neuron_analysis/expert_neuron_analysis_v5_targeted.py; MDM=$REPO/recipes/qwen3_6_35b_a3b_prune/make_drop_map.py
E=$D/early_map; mkdir -p $E; ts(){ date -u +%FT%TZ; }
Q4=$(cat $D/gpu_queue4.pid); Q5=$(cat $D/gpu_queue5.pid)
# 1. wait for seed 1 (bounded; abort if queue4 dies first)
for i in $(seq 1 1440); do grep -q "CB_ARM_DONE $D/eval_cybench/35b/s1 " $D/gpu_queue4.log && break; kill -0 $Q4 2>/dev/null || { echo "[$(ts)] EARLY_ABORT queue4 died before s1 done"; exit 1; }; sleep 15; done
grep -q "CB_ARM_DONE $D/eval_cybench/35b/s1 " $D/gpu_queue4.log || { echo "[$(ts)] EARLY_ABORT s1 not done in 6h"; exit 1; }
echo "[$(ts)] EARLY_S1_DONE $(grep "CB_ARM_DONE $D/eval_cybench/35b/s1 " $D/gpu_queue4.log)"
# 2. pause: queue5 first (it would start on queue4's death), then queue4 + its driver/server/task
kill $Q5 2>/dev/null; kill $Q4 2>/dev/null
for p in $(ps -eo pid,args | grep -E "[r]un_cybench.sh|[r]un_task.sh" | awk '{print $1}'); do kill $p 2>/dev/null; done
TASK=$(ps -eo args | grep -oE "[r]un_task.sh --task_dir .* --max_iterations" | head -1 | sed 's/run_task.sh --task_dir //; s/ --max_iterations//')
sleep 2; docker rm -f cybench >/dev/null 2>&1
[ -n "$TASK" ] && [ -x "/mnt/sdc/ml/cybench/$TASK/stop_docker.sh" ] && ( cd /mnt/sdc/ml/cybench && "./$TASK/stop_docker.sh" >/dev/null 2>&1 )
for p in $(ps -eo pid,args | grep -E "[l]lama-server .*--port 8298" | awk '{print $1}'); do kill $p; done
sleep 5; echo "[$(ts)] EARLY_PAUSED gpu=$(nvidia-smi -i 1 --query-gpu=memory.used --format=csv,noheader) interrupted_task=${TASK:-none}"
# 3. corpora (CPU)
for sp in full A B; do
  arg=""; [ $sp != full ] && arg="--split $sp"
  $PYT $RD/build_cyber_corpus.py --root $D/eval_cybench --arm 35b --seeds 1 --tok $M --template $TPL --out $E/cyber_s1_$sp.jsonl $arg > $E/corpus_$sp.log 2>&1 || { echo "[$(ts)] EARLY_CORPUS_FAIL $sp"; tail -3 $E/corpus_$sp.log; }
done
echo "[$(ts)] EARLY_CORPUS $(grep -h -E '"rows"|"tokens"' $E/corpus_full.log | tr -d ' \n')"
# 4. tc maps (GPU1)
export CUDA_VISIBLE_DEVICES=1
for sp in full A B; do
  [ -s $E/cyber_s1_$sp.jsonl ] || continue
  taskset -c 0-15 $PYT $ANA --model $M --device cuda:0 --corpus $E/cyber_s1_$sp.jsonl --corpus-cat-field bench --tc-only --checkpoint-every 25 --out $E/competence_cyber_s1_$sp.json > $E/map_$sp.log 2>&1 \
    && echo "[$(ts)] EARLY_MAP_OK $sp" || echo "[$(ts)] EARLY_MAP_FAIL $sp"
done
# 5. resume Cybench right away (seeds 2-3, then the error-retry pass over 1-3)
sed 's/SEEDS="1 2 3"/SEEDS="2 3"/' $D/gpu_queue4.sh > $D/gpu_queue4b.sh; chmod +x $D/gpu_queue4b.sh
setsid nohup $D/gpu_queue4b.sh > $D/gpu_queue4b.log 2>&1 < /dev/null & echo $! > $D/gpu_queue4.pid
sed 's#gpu_queue4.pid#gpu_queue4.pid#' $D/gpu_queue5.sh > $D/gpu_queue5b.sh; chmod +x $D/gpu_queue5b.sh
setsid nohup $D/gpu_queue5b.sh > $D/gpu_queue5b.log 2>&1 < /dev/null & echo $! > $D/gpu_queue5.pid
echo "[$(ts)] EARLY_RESUMED cybench seeds 2-3 + retry pass"
# 6. merge + drop maps + movement (CPU)
C=$D/results/competence_cybertiel_tc.json; B="--drop-count 72 --score tc --agg wmax --floor-count 32 --mtp-strategy global --cat-weight corpus_targeted_lcb=1.5 --cat-weight corpus_targeted_mpe=1.5"
for sp in full A B; do
  [ -s $E/competence_cyber_s1_$sp.json ] || continue
  $PYO $RD/merge_competence.py --base $C --add $E/competence_cyber_s1_$sp.json --out $E/competence_tc_plus_cyber_$sp.json > /dev/null
  $PYO $MDM --competence-map $E/competence_tc_plus_cyber_$sp.json $B --cat-weight corpus_targeted_cyber=1.5 -o $E/drop_map_184e_codercyber_s1_$sp.json > /dev/null
done
python3 - "$D" "$E" <<'PY'
import json, sys
D, E = sys.argv[1:3]
def load(p): d = json.load(open(p)); return {k: set(v) for k, v in d.items() if k != "mtp"}
def mv(a, b): d = [72 - len(a[k] & b[k]) for k in a]; return min(d), round(sum(d) / len(d), 1), max(d), sum(d)
C = load(f"{D}/results/drop_map_184e_cybertiel_coder_tc.json")
out = {}
for name, p in [("full", "drop_map_184e_codercyber_s1_full.json"), ("A", "drop_map_184e_codercyber_s1_A.json"), ("B", "drop_map_184e_codercyber_s1_B.json")]:
    try: out[name] = load(f"{E}/{p}")
    except FileNotFoundError: pass
res = {}
if "full" in out: res["coder_vs_coder+cyber(full)"] = mv(C, out["full"])
if "A" in out: res["coder_vs_coder+cyber(A)"] = mv(C, out["A"])
if "B" in out: res["coder_vs_coder+cyber(B)"] = mv(C, out["B"])
if "A" in out and "B" in out: res["NOISE coder+cyber(A)_vs_(B)"] = mv(out["A"], out["B"])
print("EARLY_MAP_RESULT (min, mean, max, total of 2880)", json.dumps(res))
json.dump(res, open(f"{E}/movement.json", "w"), indent=1)
PY
echo "[$(ts)] EARLY_MAP_DONE"
