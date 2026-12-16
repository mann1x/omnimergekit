#!/bin/bash
# bm-928: what can stand in the 1-bit slot of the pruned Qwen4-27B ladder. The plain IQ1_M (with hc_=q8_0 and the draft block
# at Q4_K) passes the 3-question sanity check but fails the termination probe 2/5 ("Par lais-le-ouest", three answers run
# to the cap). Each trial = one llama-quantize call + the termination probe on CPU; files are throwaway unless a trial is adopted.
#   gguf27_onebit_trials.sh <trial> [<trial> ...]      markers: TRIAL_BUILT / TRIAL_RESULT <trial> <size> <n/5> / TRIAL_FAIL
set -uo pipefail
G=/mnt/sdc/ml/qwen4/gguf_27b; L=/mnt/sdc/ml/llama.cpp-b12386/build/bin; X=$G/onebit_trials; mkdir -p $X
RH=$(cd "$(dirname "$0")" && pwd); THREADS=${THREADS:-16}; CORES=${CORES:-8-23}
PIN=(--tensor-type hc_=q8_0 --tensor-type 'blk.40.=q4_k')
# everything that is not a routed-expert matrix: attention, shared expert, SSM mixer, n-gram projections, token embedding
# (not --token-embedding-type: llama-quantize applies it to the n-gram table too, whose 128 columns cannot take a K type -> abort)
REST=(--tensor-type attn_=q4_k --tensor-type shexp=q4_k --tensor-type ssm_=q4_k --tensor-type ple_=q4_k --tensor-type '^token_embd=q4_k')
# bm-931 (2026-12-17): the pattern of Unsloth's UD low-bit files of the unpruned 35B, which score klk 0.15-0.20 against OUR
# 27B teacher where our plain IQ2_M scores 0.31: routed experts low, every always-on tensor high (theirs: attention and
# SSM output Q6_K, shared experts Q8_0). llama-quantize's own IQ2 mix puts those at IQ2_S / IQ3_S.
HIGH=(--tensor-type attn_=q6_k --tensor-type shexp=q8_0 --tensor-type ssm_=q6_k --tensor-type ple_=q6_k --tensor-type '^token_embd=q6_k')
say() { echo "[$(date -u +%FT%TZ)] $*"; }
port=18320
for trial in "$@"; do
  port=$((port+1)); out=$X/$trial.gguf
  case $trial in
    iq1m_rest_q4k)        args=("${PIN[@]}" "${REST[@]}"); type=IQ1_M ;;                                   # routed experts 1.75 bpw, the rest 4-bit
    iq1m_down_iq2xxs)     args=("${PIN[@]}" "${REST[@]}" --tensor-type ffn_down_exps=iq2_xxs); type=IQ1_M ;; # + expert output matrices at 2.06 bpw
    iq1m_down_iq2s)       args=("${PIN[@]}" "${REST[@]}" --tensor-type ffn_down_exps=iq2_s); type=IQ1_M ;;   # + expert output matrices at 2.5 bpw
    iq2xxs)               args=("${PIN[@]}"); type=IQ2_XXS ;;                                              # plain IQ2_XXS (2.06 bpw experts)
    iq2xxs_rest_q4k)      args=("${PIN[@]}" "${REST[@]}"); type=IQ2_XXS ;;
    iq2xs)                args=("${PIN[@]}"); type=IQ2_XS ;;
    iq2xxs_rest_q6k)      args=("${PIN[@]}" "${HIGH[@]}"); type=IQ2_XXS ;;                                 # experts 2.06 bpw, always-on tensors high
    iq2m_rest_q6k)        args=("${PIN[@]}" "${HIGH[@]}"); type=IQ2_M ;;                                   # the published IQ2_M's experts, always-on tensors high
    *) say "TRIAL_FAIL $trial unknown"; continue ;;
  esac
  if [ ! -s $out ]; then
    CUDA_VISIBLE_DEVICES= nice -n 5 taskset -c $CORES $L/llama-quantize --imatrix $G/imatrix.dat "${args[@]}" $G/Qwen4-27B-A3B-Coder-BF16.gguf $out.part $type $THREADS > $X/$trial.quant.log 2>&1 \
      && mv $out.part $out || { say "TRIAL_FAIL $trial quantize: $(tail -n 2 $X/$trial.quant.log | tr '\n' ' ' | cut -c1-200)"; rm -f $out.part; continue; }
  fi
  say "TRIAL_BUILT $trial $(stat -c %s $out) B: ${args[*]} $type"
  THREADS=12 taskset -c $CORES bash $RH/gguf27_termination_probe.sh $out $port cpu 1024 > $X/$trial.probe.log 2>&1
  say "TRIAL_RESULT $trial $(stat -c %s $out) $(grep -a -o 'RESULT: [0-9]/5 STOP' $X/$trial.probe.log) | $(grep -a 'STOP-ok\|RUMINATE\|ERR' $X/$trial.probe.log | sed 's/ *len=.*head=/ /' | tr '\n' ';' | cut -c1-330)"
done
say "TRIALS_DONE $*"
