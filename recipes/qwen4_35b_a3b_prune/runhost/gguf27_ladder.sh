#!/bin/bash
# bm-928: the whole ladder of the pruned Qwen4-27B-A3B-Coder on bs2 CPUs: build the four tiers without upload (the
# canonical sanity check runs on each), termination-probe each one, and publish only when every tier passed both.
#   OMK=<omnimergekit tree> gguf27_ladder.sh
# Markers: LADDER_START | LADDER_BUILT rc | LADDER_PROBE <tier> <result> | LADDER_HOLD <why> (nothing uploaded) | LADDER_PUBLISHED rc
set -uo pipefail
OMK=${OMK:?path of the omnimergekit tree}; G=/mnt/sdc/ml/qwen4/gguf_27b; RH=$OMK/recipes/qwen4_35b_a3b_prune/runhost
TIERS=${TIERS:-IQ1_M,IQ2_M,IQ3_M,IQ4_XS}; export TIERS
say() { echo "[$(date -u +%FT%TZ)] $*"; }
say "LADDER_START tiers $TIERS omk $(cat $OMK/COMMIT 2> /dev/null)"
PYTHONPATH=/mnt/sdc/ml/llama.cpp-b12386/gguf-py /mnt/sdc/envs/omk-modelopt-q4/bin/python $OMK/scripts/imatrix_expert_coverage.py $G/imatrix.gguf > $G/imatrix.coverage.txt 2>&1; crc=$?
say "coverage gate rc $crc: $(tail -n 1 $G/imatrix.coverage.txt | cut -c1-160)"
bash $RH/gguf27_quant_publish.sh --no-upload > $G/ladder_build.log 2>&1; rc=$?
say "LADDER_BUILT rc $rc $(grep -a 'sanity \(PASS\|FAIL\)\|FAILED' $G/ladder_build.log | tr '\n' ';' | cut -c1-400)"
[ $rc -eq 0 ] || { say "LADDER_HOLD build failed (see ladder_build.log); nothing uploaded"; exit 1; }
bad=""; port=18300
for t in ${TIERS//,/ }; do
  f=$G/Qwen4-27B-A3B-Coder-$t.gguf; port=$((port+1))
  [ -s $f ] || { bad="$bad $t:missing"; continue; }
  grep -a -q "$t: sanity PASS" $G/ladder_build.log || bad="$bad $t:sanity"
  THREADS=12 taskset -c 8-31 bash $RH/gguf27_termination_probe.sh $f $port cpu 1024 > $G/ladder_probe_$t.log 2>&1 || bad="$bad $t:termination"
  say "LADDER_PROBE $t $(grep -a 'RESULT' $G/ladder_probe_$t.log | cut -c1-80) size $(stat -c %s $f)"
done
[ -z "$bad" ] || { say "LADDER_HOLD$bad; nothing uploaded"; exit 1; }
bash $RH/gguf27_quant_publish.sh > $G/ladder_publish.log 2>&1; rc=$?
say "LADDER_PUBLISHED rc $rc $(grep -a 'sanity \(PASS\|FAIL\)\|FAILED\|uploaded' $G/ladder_publish.log | tr '\n' ';' | cut -c1-500)"
exit $rc
