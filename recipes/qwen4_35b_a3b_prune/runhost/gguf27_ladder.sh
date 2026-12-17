#!/bin/bash
# bm-928 / bm-933: the whole ladder of the pruned Qwen4-27B-A3B-Coder on bs2 CPUs: build the tiers without upload (the
# canonical sanity check runs on each), termination-probe each one, and publish only when every tier passed both.
#   OMK=<omnimergekit tree> [TIERS=..] [PROTECT=1|0] [PUBLISH=1|0] [APPEND=1] gguf27_ladder.sh
# APPEND=1 adds a tier to a ladder that is already built: the build log is appended to (the card reads every tier's
# sanity line from it) instead of started anew, e.g. TIERS=IQ2_XXS APPEND=1 PUBLISH=0 (owner 2026-12-17, fourth tier).
# PUBLISH=0 stops after the probes (LADDER_READY): the files stay in $G for KL / HumanEval+ scoring, and a second call
# with PUBLISH=1 finds them built ("already exists, skipping") and uploads.
# Markers: LADDER_START | LADDER_BUILT rc | LADDER_PROBE <tier> <result> | LADDER_HOLD <why> (nothing uploaded) |
#          LADDER_READY (PUBLISH=0) | LADDER_PUBLISHED rc
set -uo pipefail
OMK=${OMK:?path of the omnimergekit tree}; G=/mnt/sdc/ml/qwen4/gguf_27b; RH=$OMK/recipes/qwen4_35b_a3b_prune/runhost
TIERS=${TIERS:-IQ2_M,IQ3_M,IQ4_XS}; export TIERS; PUBLISH=${PUBLISH:-1}
say() { echo "[$(date -u +%FT%TZ)] $*"; }
say "LADDER_START tiers $TIERS protect ${PROTECT:-1} publish $PUBLISH omk $(cat $OMK/COMMIT 2> /dev/null)"
PYTHONPATH=/mnt/sdc/ml/llama.cpp-b12386/gguf-py /mnt/sdc/envs/omk-modelopt-q4/bin/python $OMK/scripts/imatrix_expert_coverage.py $G/imatrix.gguf > $G/imatrix.coverage.txt 2>&1; crc=$?
say "coverage gate rc $crc: $(tail -n 1 $G/imatrix.coverage.txt | cut -c1-160)"
[ "${APPEND:-0}" = 1 ] || : > $G/ladder_build.log
bash $RH/gguf27_quant_publish.sh --no-upload >> $G/ladder_build.log 2>&1; rc=$?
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
[ "$PUBLISH" = 1 ] || { say "LADDER_READY $TIERS built and probed; nothing uploaded (PUBLISH=0)"; exit 0; }
bash $RH/gguf27_quant_publish.sh > $G/ladder_publish.log 2>&1; rc=$?
say "LADDER_PUBLISHED rc $rc $(grep -a 'sanity \(PASS\|FAIL\)\|FAILED\|uploaded' $G/ladder_publish.log | tr '\n' ';' | cut -c1-500)"
exit $rc
