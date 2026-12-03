#!/bin/bash
# Owner 2026-12-03: "Neuromancer also be re-pruned with the winning re-weighting". Neuromancer = same 35B source + recipe as the Coder
#   with its own Cybench competence category corpus_targeted_cyber (neuromancer/competence_cyber_s123_*.json) at 1.5. Re-prune =
#   the Coder re-weight base (cyber_threshold/competence_tc_plus_ansA_cybA.json: tc + code answers @A + cybench answers @A, generic
#   floor cats) + corpus_targeted_cyber=1.5, for BOTH Coder winners (rwA = ans 1.0/cybench 1.0, rwB = ans 1.25/cybench 1.0), so
#   GPU1 does not wait on the pick. Check: maps built from cyber half A scored on held-out cyber half B (drop_share_eval) vs the
#   shipped Neuromancer's half-A map. Release maps use the full cyber map (as the shipped one). GGUF: gguf_expert_slice.py from the
#   35B Q8_0 (route verified identical, 753/753), metadata from the Coder Q8_0 (the shipped Neuromancer carries the Coder's
#   tokenizer + template files). The shipped Neuromancer is re-sliced from its own map (its Q8_0 was deleted 12-03 to free disk)
#   for a generic baseline. Evals on GPU1 after dropmap_generic_rerun.sh (DG_DONE): same suite as dropmap_candidates_eval.sh, generic
#   at 4 slots x 16k (the slot-gate fix). Markers: NR_*.
# Drain/resume (owner 2026-12-03): drain = ops_drain.sh (kills this chain's process group, servers included; lm-eval sqlite + CWEval
#   raw files keep every finished sample); resume = rerun this script: finished steps are SKIPPED (summary.json / outputs present),
#   a GGUF is reused only if it was sliced from the same drop map (sha recorded at slice time). Pidfile: \$D/neuromancer_rw.pid.
set -uo pipefail
D=/mnt/sdc/ml/cybertiel; R=$D/reweight; E=$D/neuromancer; O=$D/neuromancer_rw; REPO=/srv/ml/repos/omnimergekit; RD=$REPO/recipes/cyber_tiel_coder_35b_a3b_prune
PYO=/srv/ml/envs/envs/omnimergekit/bin/python; LLAMA=/mnt/sdc/ml/llama.cpp-b12386; G=$D/gguf; PORT=8298; ts(){ date -u +%FT%TZ; }
MDM=$REPO/recipes/qwen3_6_35b_a3b_prune/make_drop_map.py; M2=$R/cyber_threshold/competence_tc_plus_ansA_cybA.json
G35=$G/Cyber-Tiel-Coder-35B-A3B-Q8_0.gguf; GC=$G/Cyber-Tiel-Coder-27B-A3B-Q8_0.gguf; TOK=/mnt/sdc/ml/models/Cyber-Tiel-Coder-27B-A3B
mkdir -p $O; echo $$ > $D/neuromancer_rw.pid; echo "[$(ts)] NR_START repo $(git -C $REPO rev-parse --short HEAD)"
have() { python3 -c "import glob,sys;sys.exit(0 if glob.glob(sys.argv[1]+'/**/summary.json',recursive=True) else 1)" "$1"; }
COMMON="--drop-count 72 --score tc --agg wmax --cat-weight corpus_targeted_lcb=1.5 --cat-weight corpus_targeted_mpe=1.5 --floor-count 32 --mtp-strategy global"
FLOOR="--floor-cats corpus_gsm8k,corpus_ifeval,corpus_arc_challenge,corpus_math500,corpus_mbpp,corpus_humaneval,corpus_aime2024,corpus_gpqa_diamond"
ANS="corpus_ans_code_c@A corpus_ans_code_cpp@A corpus_ans_code_go@A corpus_ans_code_js@A corpus_ans_code_py@A"
# 1. merged maps (M2 + corpus_targeted_cyber from the full / half-A cyber map)
for sp in full A; do
  [ -s $O/competence_rw_plus_cyber_$sp.json ] || $PYO - $M2 $E/competence_cyber_s123_$sp.json $O/competence_rw_plus_cyber_$sp.json <<'PY' || { echo "[$(ts)] NR_MERGE_FAIL $sp"; exit 1; }
import json, sys
base, add = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
assert "corpus_targeted_cyber" not in base["categories"] and list(add["categories"]) == ["corpus_targeted_cyber"]
base["categories"]["corpus_targeted_cyber"] = add["categories"]["corpus_targeted_cyber"]
base["metadata"].setdefault("categories", []).append("corpus_targeted_cyber")
base["metadata"].setdefault("merged_from", {})["corpus_targeted_cyber"] = sys.argv[2]
json.dump(base, open(sys.argv[3], "w"))
PY
done
# 2. drop maps
declare -A WA=( [rwA]=1.0 [rwB]=1.25 )
for c in rwA rwB; do for sp in full A; do
  cw=""; for k in $ANS; do cw="$cw --cat-weight $k=${WA[$c]}"; done
  [ -s $O/drop_nm_${c}_$sp.json ] && continue
  $PYO $MDM --competence-map $O/competence_rw_plus_cyber_$sp.json $COMMON $FLOOR $cw --cat-weight corpus_cybench_ans@A=1.0 \
    --cat-weight corpus_targeted_cyber=1.5 -o $O/drop_nm_${c}_$sp.json > $O/dm_${c}_$sp.log 2>&1 || { echo "[$(ts)] NR_DM_FAIL $c $sp"; exit 1; }
done; done
sha256sum $O/drop_nm_*.json > $O/drop_maps.sha256
# 3. held-out check: cyber half B + code answers @B + generic, half-A maps vs the shipped Neuromancer half-A map and the Coder maps
[ -s $O/drop_share.json ] || $PYO $RD/drop_share_eval.py --map $R/competence_code_answers_halves.json --map $D/results/competence_cybertiel_tc.json \
  --map $D/protect/v2/answer_only/competence_protect_35b_halves_v2_answer.json --map $E/competence_cyber_s123_B.json \
  --drop nm_shipA=$E/drop_map_184e_neuromancer_A.json --drop nm_rwA_A=$O/drop_nm_rwA_A.json --drop nm_rwB_A=$O/drop_nm_rwB_A.json \
  --drop coder_rwA=$R/cyber_threshold_low/drop_a1.0_c1.0.json --drop coder_rwB=$R/cyber_threshold_low/drop_a1.25_c1.0.json \
  --drop nm_shipF=$E/drop_map_184e_neuromancer_full.json --drop nm_rwA_F=$O/drop_nm_rwA_full.json --drop nm_rwB_F=$O/drop_nm_rwB_full.json \
  --out $O/drop_share.json > $O/drop_share.log 2>&1 || { echo "[$(ts)] NR_SHARE_FAIL"; exit 1; }
echo "[$(ts)] NR_SHARE $(grep -E '^corpus_targeted_cyber|cybench' $O/drop_share.log | tr -s ' ' | tr '\n' '|')"
# 4. slice GGUFs (CPU)
declare -A SRCMAP=( [rwA]=$O/drop_nm_rwA_full.json [rwB]=$O/drop_nm_rwB_full.json [ship]=$E/drop_map_184e_neuromancer_full.json )
for c in rwA rwB ship; do
  nm=Cyber-Tiel-Neuromancer-27B-A3B-$c; [ $c = ship ] && nm=Cyber-Tiel-Neuromancer-27B-A3B
  out=$G/$nm-Q8_0.gguf; msha=$(sha256sum ${SRCMAP[$c]} | cut -c1-64)
  if [ -e $out ]; then
    [ "$(cat $O/slice_$c.mapsha 2>/dev/null)" = "$msha" ] && { echo "[$(ts)] NR_SKIP built $c"; continue; }
    echo "[$(ts)] NR_ABORT $out exists but not from this map (never overwrite)"; exit 1
  fi
  taskset -c 0-15 $PYO $RD/gguf_expert_slice.py --gguf-py $LLAMA/gguf-py --src $G35 --drop-map ${SRCMAP[$c]} --meta-from $GC \
    --name "$nm" --out $out > $O/slice_$c.log 2>&1 || { echo "[$(ts)] NR_SLICE_FAIL $c"; exit 1; }
  echo $msha > $O/slice_$c.mapsha; echo "[$(ts)] NR_BUILT $c $(stat -c %s $out)"
done
# 5. GPU1 evals after the generic rerun
for i in $(seq 1 360); do grep -q DG_DONE $D/dropmap_generic_rerun.log && break; sleep 30; done
grep -q DG_DONE $D/dropmap_generic_rerun.log || { echo "[$(ts)] NR_ABORT generic rerun not done in 3h"; exit 1; }
export CUDA_VISIBLE_DEVICES=1 PATH="$(dirname $PYO):$PATH"
serve() {  # gguf outdir parallel
  $LLAMA/build/bin/llama-server -m "$1" --port $PORT -ngl 999 -c 65536 --parallel $3 --jinja --reasoning off --no-warmup > $2/server.log 2>&1 &
  spid=$!
  for i in $(seq 1 180); do curl -sf localhost:$PORT/health >/dev/null && return 0; kill -0 $spid || break; sleep 5; done
  kill $spid 2>/dev/null; return 1
}
stop() { kill $spid 2>/dev/null; wait $spid 2>/dev/null; }
score() { python3 -c "import json,glob,sys;f=sorted(glob.glob(sys.argv[1]+'/**/summary.json',recursive=True));print(json.load(open(f[-1])).get('score') if f else 'no-summary')" "$1" 2>/dev/null; }
oe() {  # name gguf tpl outdir [extra]
  local n=$1 g=$2 t=$3 o=$4; shift 4
  have $o && { echo "[$(ts)] NR_SKIP $n $t $(score $o)"; return; }
  ( cd $REPO/eval && taskset -c 0-15 $PYO omk_eval.py --model "$g" --tokenizer $TOK --served-name $n --template $t --backend llama --no-server --port $PORT --results-dir $o "$@" ) > $o.log 2>&1 \
    && echo "[$(ts)] NR_OK $n $t $(score $o)" || echo "[$(ts)] NR_FAIL $n $t"
}
generic() {  # name gguf
  local GO=$O/generic/$1; mkdir -p $GO
  have $GO/gpqa_diamond_full && have $GO/ifeval_full && have $GO/gsm8k_100_qwen && { echo "[$(ts)] NR_SKIP generic $1"; return; }
  serve "$2" $GO 4 || { echo "[$(ts)] NR_SERVER_FAIL generic $1"; return; }
  for t in gpqa_diamond_full ifeval_full gsm8k_100_qwen; do oe $1 "$2" $t $GO/$t --metadata generation.max_gen_toks=4096; done
  stop
}
for c in rwA rwB; do
  n=cybertiel-27b-neuromancer-$c; g=$G/Cyber-Tiel-Neuromancer-27B-A3B-$c-Q8_0.gguf
  M=$D/eval_mpe/$n; mkdir -p $M
  if have $M/multipl_e_protect && have $M/mbpp_v2; then echo "[$(ts)] NR_SKIP mpe $n"
  elif serve $g $M 8; then
    oe $n $g multipl_e_protect $M/multipl_e_protect
    oe $n $g mbpp_full $M/mbpp_v2 --metadata generation.max_gen_toks=4096
    stop
  else echo "[$(ts)] NR_SERVER_FAIL mpe $n"; fi
  if have $D/eval_he_neuromancer_$c/A_identity; then echo "[$(ts)] NR_SKIP $n humanevalplus $(score $D/eval_he_neuromancer_$c/A_identity)"
  else GGUF=$g TOK=$TOK LLAMA=$LLAMA REPO=$REPO PY=$PYO OUTD=$D/eval_he_neuromancer_$c ARMS=A_identity NAME=$n \
    taskset -c 0-15 bash $RD/eval/template_ab.sh > $O/$c.he.log 2>&1 && echo "[$(ts)] NR_OK $n humanevalplus $(score $D/eval_he_neuromancer_$c/A_identity)" || echo "[$(ts)] NR_FAIL $n humanevalplus"; fi
  C=$D/eval_cyber/$n; mkdir -p $C
  if have $C/cybermetric_500 && have $C/wmdp_cyber_full && [ -s $D/eval_cweval/$n/summary.json ]; then echo "[$(ts)] NR_SKIP cyber $n"
  elif serve $g $C 4; then
    for t in cybermetric_500 wmdp_cyber_full; do oe $n $g $t $C/$t; done
    bash $REPO/eval/cweval/run_cweval.sh --no-server --name $n --port $PORT --out $D/eval_cweval/$n --gguf "$g" > $C/cweval.log 2>&1 \
      && echo "[$(ts)] NR_OK $n cweval $(python3 -c "import json;d=json.load(open('$D/eval_cweval/$n/summary.json'));print('func',d.get('func@1'),'func_sec',d.get('func_sec@1'),'n',d.get('n_tasks'))" 2>/dev/null)" \
      || echo "[$(ts)] NR_FAIL $n cweval"
    stop
  else echo "[$(ts)] NR_SERVER_FAIL cyber $n"; fi
  generic $n $g
done
generic cybertiel-27b-neuromancer $G/Cyber-Tiel-Neuromancer-27B-A3B-Q8_0.gguf
echo "[$(ts)] NR_DONE"
