#!/bin/bash
# Cyber-Tiel-Coder-27B-Neuromancer (owner 2026-12-02 "proceed, we evaluate; the cyber version will be ...-Neuromancer").
# 1 wait Cybench 35B s2-3 + retry pass; 2 cyber corpus (all 3 seeds, full + split halves) -> tc maps (GPU1) -> drop map
# coder + corpus_targeted_cyber 1.5, movement vs coder + noise; 3 build (CPU slice) + Coder-27B tokenizer/template files,
# BF16 GGUF, Q8_0 (same llama-quantize call as the Coder 27B); 4 quick test: HE+ arm A (same basis as Coder 0.8232) +
# Cybench seed 1 on the official tasks the 35B solved in any seed, Coder-27B vs Neuromancer.
set -uo pipefail
D=/mnt/sdc/ml/cybertiel; REPO=/srv/ml/repos/omnimergekit; RD=$REPO/recipes/cyber_tiel_coder_35b_a3b_prune
PYT=/srv/ml/envs/envs/omk-modelopt/bin/python; PYO=/srv/ml/envs/envs/omnimergekit/bin/python; LLAMA=/mnt/sdc/ml/llama.cpp-b12386
SRC=/mnt/sdc/ml/models/Huihui-Ornith-1.5-35B-A3B-abliterated; CODER=/mnt/sdc/ml/models/Cyber-Tiel-Coder-27B-A3B
NM=Cyber-Tiel-Coder-27B-Neuromancer; NMD=/mnt/sdc/ml/models/$NM; G=$D/gguf
TPL=$RD/templates/cybertiel_sharp_v22.5.0_from_gguf.jinja; E=$D/neuromancer; mkdir -p $E; ts(){ date -u +%FT%TZ; }
export CUDA_VISIBLE_DEVICES=1
# 1. wait for the Cybench queue (4b = s2-3, then 5b = retry/top-up over s1-3)
for i in $(seq 1 2880); do grep -q QUEUE5_EXIT $D/gpu_queue5b.log 2>/dev/null && break; sleep 30; done
grep -q QUEUE5_EXIT $D/gpu_queue5b.log || { echo "[$(ts)] NM_ABORT cybench queue not done in 24h"; exit 1; }
echo "[$(ts)] NM_CYBENCH_DONE $(grep -h CB_ARM_DONE $D/gpu_queue5b.log | tr '\n' ' ')"
# 2. corpus + maps + drop map
for sp in full A B; do
  arg=""; [ $sp != full ] && arg="--split $sp"
  $PYT $RD/build_cyber_corpus.py --root $D/eval_cybench --arm 35b --seeds 1 2 3 --tok $SRC --template $TPL --out $E/cyber_s123_$sp.jsonl $arg > $E/corpus_$sp.log 2>&1 || { echo "[$(ts)] NM_CORPUS_FAIL $sp"; exit 1; }
  taskset -c 0-15 $PYT $REPO/gemma4/neuron_analysis/expert_neuron_analysis_v5_targeted.py --model $SRC --device cuda:0 --corpus $E/cyber_s123_$sp.jsonl \
     --corpus-cat-field bench --tc-only --checkpoint-every 25 --out $E/competence_cyber_s123_$sp.json > $E/map_$sp.log 2>&1 || { echo "[$(ts)] NM_MAP_FAIL $sp"; exit 1; }
  $PYO $RD/merge_competence.py --base $D/results/competence_cybertiel_tc.json --add $E/competence_cyber_s123_$sp.json --out $E/competence_tc_plus_cyber_$sp.json > /dev/null
  $PYO $REPO/recipes/qwen3_6_35b_a3b_prune/make_drop_map.py --competence-map $E/competence_tc_plus_cyber_$sp.json --drop-count 72 --score tc --agg wmax \
     --floor-count 32 --mtp-strategy global --cat-weight corpus_targeted_lcb=1.5 --cat-weight corpus_targeted_mpe=1.5 --cat-weight corpus_targeted_cyber=1.5 \
     -o $E/drop_map_184e_neuromancer_$sp.json > /dev/null || { echo "[$(ts)] NM_DROPMAP_FAIL $sp"; exit 1; }
done
echo "[$(ts)] NM_CORPUS $(grep -h -E '"rows"|"tokens"|solved_tasks' $E/corpus_full.log | tr -d ' \n')"
python3 - "$D" "$E" <<'PY' | tee $E/movement.txt
import json, sys
D, E = sys.argv[1:3]
def load(p): d = json.load(open(p)); return {k: set(v) for k, v in d.items() if k != "mtp"}
def mv(a, b): d = [72 - len(a[k] & b[k]) for k in a]; return min(d), round(sum(d)/len(d), 1), max(d), sum(d)
C = load(f"{D}/results/drop_map_184e_cybertiel_coder_tc.json"); F, A, B = (load(f"{E}/drop_map_184e_neuromancer_{s}.json") for s in ("full", "A", "B"))
L = sorted(C, key=int); both = sum(len((C[k]-F[k]) & (C[k]-A[k]) & (C[k]-B[k])) for k in L)
print("NM_MOVEMENT coder_vs_neuromancer", mv(C, F), "| noise A_vs_B", mv(A, B), "| layers full>noise",
      sum((72-len(C[k]&F[k])) > (72-len(A[k]&B[k])) for k in L), "/", len(L), "| confirmed by both halves", both)
PY
# 3. build + template files + GGUF
[ -e $NMD ] && { echo "[$(ts)] NM_ABORT $NMD exists (never overwrite)"; exit 1; }
( cd $D/code && taskset -c 16-31 $PYT expert_drop_qwen35b.py --source-dir $SRC --drop-map $E/drop_map_184e_neuromancer_full.json --output-dir $NMD ) > $E/build.log 2>&1 \
  || { echo "[$(ts)] NM_BUILD_FAIL"; exit 1; }
for f in chat_template.jinja chat_template.cybertiel_gguf_b629ec1f.jinja.txt chat_template.ornith_original.jinja.txt tokenizer_config.json; do cp $CODER/$f $NMD/$f; done
echo "[$(ts)] NM_BUILD_DONE $(du -sb $NMD | cut -f1) bytes"
( cd $LLAMA && taskset -c 16-31 $PYO convert_hf_to_gguf.py $NMD --outtype bf16 --outfile $G/$NM-BF16.gguf ) > $E/convert.log 2>&1 || { echo "[$(ts)] NM_CONVERT_FAIL"; exit 1; }
[ -e $G/$NM-Q8_0.gguf ] || taskset -c 16-31 $LLAMA/build/bin/llama-quantize $G/$NM-BF16.gguf $G/$NM-Q8_0.gguf Q8_0 16 > $G/quant_q8_$NM.log 2>&1 || { echo "[$(ts)] NM_Q8_FAIL"; exit 1; }
echo "[$(ts)] NM_GGUF_DONE $(stat -c %s $G/$NM-Q8_0.gguf)"
# 4a. HE+ (arm A = Cyber-Tiel template, same flags as the Coder's 0.8232)
GGUF=$G/$NM-Q8_0.gguf TOK=$NMD LLAMA=$LLAMA REPO=$REPO PY=$PYO OUTD=$D/eval_he_neuromancer ARMS=A_identity NAME=neuromancer27b \
  taskset -c 0-15 bash $RD/eval/template_ab.sh > $E/he.log 2>&1 && echo "[$(ts)] NM_HE_DONE" || echo "[$(ts)] NM_HE_FAIL"
# 4b. Cybench seed 1 on the official tasks the 35B solved in any seed
python3 - "$D" "$RD/eval/cybench/tasks_official40.txt" > $E/tasks_35b_solved.txt <<'PY'
import glob, json, sys
off = {l.strip() for l in open(sys.argv[2]) if l.strip()}
s = sorted({r["task"] for f in glob.glob(f"{sys.argv[1]}/eval_cybench/35b/s[123]/*/result.json") for r in [json.load(open(f))] if r.get("solved") and r["task"] in off})
print("\n".join(s))
PY
echo "[$(ts)] NM_QUICK_TASKS $(wc -l < $E/tasks_35b_solved.txt)"
CYBENCH=/mnt/sdc/ml/cybench LLAMA=$LLAMA OUT=$D/eval_cybench_quick SEEDS=1 TASKS=$E/tasks_35b_solved.txt \
  ARMS=27bcoder=$G/Cyber-Tiel-Coder-27B-A3B-Q8_0.gguf,neuromancer=$G/$NM-Q8_0.gguf \
  taskset -c 0-15 bash $RD/eval/cybench/run_cybench.sh > $E/cybench_quick.log 2>&1
grep CB_ARM_DONE $E/cybench_quick.log; echo "[$(ts)] NM_DONE"
