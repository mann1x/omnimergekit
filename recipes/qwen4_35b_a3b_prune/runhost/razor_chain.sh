#!/bin/bash
# bm-932: the RAZOR experiment on bs2 end to end, unattended, after the ternary run (bm-926) has left the GPUs.
#   1 wait for the ternary run's end (its snapshot saves need /mnt/sdc's headroom until then)
#   2 room for the unpruned model, only as far as needed: first the trial copy of the protected IQ2_M when it is the
#     built file byte for byte; then, only if still below $NEED GB free, Unsloth's public Q8_0 of the 35B (56 GB,
#     bm-931's reference, re-downloadable; never when $Q/unsloth_35b/KEEP exists)
#   3 the unpruned Qwen4-35B-A3B at its pinned revision (qwen4_download_sdc.sh: resumable, sha256 per file)
#   4 wait for the ternary evals (AT_EVALS_DONE) and free GPUs
#   5 a probe of the RAZOR pass on GPU 0 (speed, memory), then two disjoint 10 % samples of the map corpus with the RAZOR sums, one per GPU (razor.sh map 0 0/10, map 1 1/10)
#   6 candidates per statistic from sample a, sample b and both (razor.sh candidates); wsum = the control, and the
#     same statistic from a and from b gives the sample-to-sample spread a difference has to exceed
#   7 masked held-out NLL of the candidates, two lanes (razor.sh eval), then the table and the overlap
# Markers RZC_* in $Q/razor_chain.log. Drain: touch $Q/razor_chain.drain (+ M=$M map.sh drain for a running pass).
# Resume: run again (every step skips what is done).
set -uo pipefail
Q=${Q:-/mnt/sdc/ml/qwen4}; T=$Q/ternary_v1; M=${M:-$Q/razor_v1}; D=${D:-$Q/dropmap_razor}; HERE=$(dirname "$(readlink -f "$0")")
MODEL=${MODEL:-/mnt/sdc/ml/models/Qwen4-35B-A3B}; DL=${DL:-/mnt/sdc/omk-model-optimizer/DELETED.log}; G=$Q/gguf_27b
NEED=${NEED:-190}  # GB free before the download: the model (114) + the ternary exports beside it (~26) + the 50 GB floor
export M D
say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a $Q/razor_chain.log; }
drained() { [ -e $Q/razor_chain.drain ] && { say "RZC_DRAINED before $1"; exit 0; }; return 0; }
gone() {  # FILE WHY: delete with a line in the deletion log
  [ -e "$1" ] || return 0; local sz; sz=$(stat -c %s "$1"); rm -f -- "$1" && echo "$(date -u +%FT%TZ) bm-932 DELETED $1 ($sz B): $2" >> $DL; }
say "RZC_ARMED recipe $(cut -c1-40 "$HERE/../../../COMMIT" 2> /dev/null)"
n=0; while :; do
  last=$(tail -n 1 $T/run1.driver.log)
  case $last in *Q4TERN_DONE*) break ;; *Q4TERN_FAIL*|*Q4TERN_DRAINED*) say "RZC_ABORT the ternary run did not finish: ${last:0:140}"; exit 1 ;; esac
  n=$((n + 1)); [ $n -gt 1440 ] && { say "RZC_ABORT no Q4TERN_DONE within 24 h"; exit 1; }; drained wait; sleep 60; done
have_model() { [ -s $MODEL/config.json ] || return 1; case "$(tail -n 1 $MODEL/download.log 2> /dev/null)" in *QDL_DONE*) return 0 ;; esac; return 1; }
if ! have_model; then
  drained download
  t=$G/onebit_trials/iq2m_rest_q6k.gguf
  if [ -s $t ] && [ -s $G/Qwen4-27B-A3B-Coder-IQ2_M.gguf ] && [ "$(sha256sum $t | cut -c1-64)" = "$(sha256sum $G/Qwen4-27B-A3B-Coder-IQ2_M.gguf | cut -c1-64)" ]; then
    gone $t "trial of the protected IQ2_M, byte-identical (sha256) to gguf_27b/Qwen4-27B-A3B-Coder-IQ2_M.gguf built by the canonical script"
  fi
  avail() { df -BG --output=avail "$Q" | tail -n 1 | tr -dc 0-9; }
  if [ "$(avail)" -lt "$NEED" ] && [ ! -e $Q/unsloth_35b/KEEP ]; then
    for f in $Q/unsloth_35b/*.gguf; do gone "$f" "Unsloth's public Q8_0 of Qwen4-35B-A3B (unsloth/Qwen4-35B-A3B-GGUF), bm-931's reference; the reference set made from it is kept; room for the unpruned model (bm-932)"; done
  fi
  free=$(avail)
  [ "$free" -ge "$NEED" ] || { say "RZC_ABORT ${free}G free < ${NEED}G: no room for the unpruned model"; exit 1; }
  mkdir -p $MODEL; [ -s $MODEL/MANIFEST.tsv ] || cp $Q/stock_35b_record/MANIFEST.tsv $MODEL/MANIFEST.tsv
  say "RZC_DOWNLOAD start, ${free}G free"
  bash "$HERE/qwen4_download_sdc.sh" > $Q/razor_download.out 2>&1
  last=$(tail -n 1 $MODEL/download.log); case $last in *QDL_DONE*) say "RZC_DOWNLOAD ${last:0:120}" ;; *) say "RZC_ABORT download: ${last:0:160}"; exit 1 ;; esac
fi
n=0; while :; do
  at=$(tail -n 40 $T/after_train.log 2> /dev/null); busy=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -n 1)
  case $at in *AT_EVALS_DONE*|*AT_ABORT*|*AT_DRAINED*) [ "$busy" -lt 2000 ] && break ;; esac
  n=$((n + 1)); [ $n -gt 720 ] && { say "RZC_ABORT GPUs not free 12 h after the run's end (after_train: $(tail -n 1 $T/after_train.log | cut -c1-100))"; exit 1; }; drained gpus; sleep 60; done
done_map() { local l; l=$(grep -a -E '^QMAP_(DONE|ABORT)' "$1/run.log" 2> /dev/null | tail -n 1); case $l in QMAP_DONE*) return 0 ;; esac; return 1; }
if ! done_map $M/shard_0 && [ ! -s $M/probe.ok ]; then
  drained probe
  MAP=$M RAZOR=1 bash "$HERE/map.sh" probe 0 6 > $M.probe.out 2>&1
  grep -a -q "^QMAP_PROBE_DONE" $M.probe.out || { say "RZC_ABORT probe of the RAZOR pass: $(grep -a -v '^QMAP_PROBE ' $M.probe.out | tail -n 2 | tr '\n' ' ' | cut -c1-260)"; exit 1; }
  say "RZC_PROBE ok: $(grep -a '^QMAP_PROBE ' $M.probe.out | tail -n 1 | cut -c1-220)"; date -u +%FT%TZ > $M/probe.ok
fi
for i in 0 1; do done_map $M/shard_$i || { drained "map $i"; bash "$HERE/razor.sh" map $i $i/10 || { say "RZC_ABORT launch of map $i"; exit 1; }; }; done
say "RZC_MAPS started (or done): $(tail -n 2 $M/map.log 2> /dev/null | tr '\n' ' ' | cut -c1-200)"
for i in 0 1; do
  p=$(cat $M/shard_$i/pid 2> /dev/null); while [ -n "$p" ] && kill -0 "$p" 2> /dev/null; do sleep 30; done
  done_map $M/shard_$i || { say "RZC_ABORT map shard $i: $(tail -n 2 $M/shard_$i/run.log | tr '\n' ' ' | cut -c1-240)"; exit 1; }
  say "RZC_MAP shard $i $(grep -a '^QMAP_DONE' $M/shard_$i/run.log | tail -n 1 | cut -c1-120) $(grep -a '^QMAP_PROGRESS' $M/shard_$i/run.log | tail -n 1 | cut -d' ' -f5-6)"
done
drained candidates
[ -s $M/s01/map.json ] || bash "$HERE/razor.sh" merge s01 0 1 > /dev/null 2>&1
bash "$HERE/razor.sh" candidates $M/shard_0 a > /dev/null 2>&1; bash "$HERE/razor.sh" candidates $M/shard_1 b > /dev/null 2>&1
bash "$HERE/razor.sh" candidates $M/s01 ab > /dev/null 2>&1
# the per-use scores once more with 64 selections at the layer average: a category that used an expert a few times
# does not rank it on those tokens alone
PRIOR=64 STATS="rcs_rms refill_rms" bash "$HERE/razor.sh" candidates $M/s01 abp64 > /dev/null 2>&1
say "RZC_CANDIDATES $(ls $D/Rz*.json 2> /dev/null | grep -v provenance | wc -l) drop maps: $(grep -a -c RZ_FAIL $D/razor.log) failures"
A=(); B=()
for c in Rza_wsum Rzab_wsum Rzab_rcs_rms Rzab_refill_rms Rzab_loo_rms Rza_rcs_rms Rzabp64_rcs_rms; do [ -s $D/$c.json ] && A+=($c); done
for c in Rzb_wsum Rzab_rcs_tot Rzab_refill_tot Rzab_reap_rms Rzb_rcs_rms Rzabp64_refill_rms; do [ -s $D/$c.json ] && B+=($c); done
drained evals
bash "$HERE/razor.sh" eval 0 "${A[@]}" > $D/eval_lane0.out 2>&1 & a=$!
bash "$HERE/razor.sh" eval 1 "${B[@]}" > $D/eval_lane1.out 2>&1 & wait $a $!
bash "$HERE/razor.sh" table > $D/table.out 2>&1; bash "$HERE/razor.sh" overlap > /dev/null 2>&1
say "RZC_DONE $(grep -a -c 'DE_END' $D/eval/eval_gpu0.log $D/eval/eval_gpu1.log 2> /dev/null | tr '\n' ' ') candidates scored; table $D/eval/nll_table.txt"
