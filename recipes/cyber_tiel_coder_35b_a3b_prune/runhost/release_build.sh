#!/bin/bash
# Owner 2026-12-03: rwA is the Coder pick; nm-rwA confirmed as Neuromancer (NR_DONE 09:39Z); old weights wiped.
# Release build, CPU only (taskset 0-15; v6 cache holds 16-31): per model
#   1 expert_drop_qwen35b.py 35B HF + rwA drop map -> BF16 HF folder; template/tokenizer files copied from the old folder
#     (same as neuromancer_pipeline.sh line 44)
#   2 convert_hf_to_gguf BF16 -> llama-quantize Q8_0 (same call as the evaluated builds)
#   3 gguf_tensor_identity.py: rebuilt Q8_0 vs the EVALUATED sliced Q8_0 -> must be identical; then the rebuilt Q8_0 is
#     removed (duplicate of the evaluated file), the BF16 GGUF is kept for the quant ladder (recipe pending owner).
# Drainable: pidfile + ops_chains.txt registry; rerun skips finished steps (RB_* markers / files present).
set -u
D=/mnt/sdc/ml/cybertiel; L=$D/release_build.log; G=$D/gguf; M=/mnt/sdc/ml/models
RD=/srv/ml/repos/omnimergekit/recipes/cyber_tiel_coder_35b_a3b_prune
SRC=$M/Huihui-Ornith-1.5-35B-A3B-abliterated
LLAMA=/mnt/sdc/ml/llama.cpp-b12386
PYT=/srv/ml/envs/envs/omk-modelopt/bin/python; PYO=/srv/ml/envs/envs/omnimergekit/bin/python
ts(){ date -u +%FT%TZ; }
echo $$ > $D/release_build.pid
grep -q "^$D/release_build.pid|" $D/ops_chains.txt || echo "$D/release_build.pid|bash $RD/runhost/release_build.sh|$L" >> $D/ops_chains.txt
echo "[$(ts)] RB_START repo $(git -C /srv/ml/repos/omnimergekit rev-parse --short HEAD)" >> $L
declare -A MAP=( [Coder]=$D/reweight/cyber_threshold_low/drop_a1.0_c1.0.json [Neuromancer]=$D/neuromancer_rw/drop_nm_rwA_full.json )
declare -A SHA=( [Coder]=36eadfcb6ed658e4 [Neuromancer]=$(cut -c1-16 $D/neuromancer_rw/slice_rwA.mapsha) )
for k in Coder Neuromancer; do
  N=Cyber-Tiel-$k-27B-A3B; OUT=$M/$N-rwA; OLD=$M/$N; EV=$G/$N-rwA-Q8_0.gguf
  s=$(sha256sum ${MAP[$k]} | cut -c1-16)
  [ "$s" = "${SHA[$k]}" ] || { echo "[$(ts)] RB_ABORT $k map sha $s != evaluated ${SHA[$k]}" >> $L; exit 1; }
  [ -s $EV ] || { echo "[$(ts)] RB_ABORT $k evaluated GGUF missing $EV" >> $L; exit 1; }
  if [ -f $OUT/.rb_built ]; then echo "[$(ts)] RB_SKIP built $k" >> $L; else
    ( cd $D/code && taskset -c 0-15 $PYT expert_drop_qwen35b.py --source-dir $SRC --drop-map ${MAP[$k]} --output-dir $OUT ) > $D/release_build_$k.build.log 2>&1 \
      || { echo "[$(ts)] RB_FAIL build $k" >> $L; exit 1; }
    for f in chat_template.jinja chat_template.cybertiel_gguf_b629ec1f.jinja.txt chat_template.ornith_original.jinja.txt tokenizer_config.json; do cp $OLD/$f $OUT/$f; done
    echo "${MAP[$k]} $s" > $OUT/.rb_built; echo "[$(ts)] RB_BUILT $k $(ls $OUT/*.safetensors | wc -l) shards" >> $L
  fi
  BF=$G/$N-rwA-BF16.gguf; RQ=$G/$N-rwA-rebuilt-Q8_0.gguf
  if [ -f $BF.ok ]; then echo "[$(ts)] RB_SKIP bf16 $k" >> $L; else
    rm -f $BF   # only a partial from an interrupted convert of THIS chain can be here (.ok absent)
    ( cd $LLAMA && taskset -c 0-15 $PYO convert_hf_to_gguf.py $OUT --outtype bf16 --outfile $BF ) > $D/release_build_$k.convert.log 2>&1 \
      || { echo "[$(ts)] RB_FAIL convert $k" >> $L; exit 1; }
    touch $BF.ok; echo "[$(ts)] RB_BF16 $k $(stat -c %s $BF)" >> $L
  fi
  if [ -f $OUT/.rb_identical ]; then echo "[$(ts)] RB_SKIP identity $k" >> $L; continue; fi
  rm -f $RQ
  taskset -c 0-15 $LLAMA/build/bin/llama-quantize $BF $RQ Q8_0 16 > $D/release_build_$k.q8.log 2>&1 || { echo "[$(ts)] RB_FAIL q8 $k" >> $L; exit 1; }
  if PYTHONPATH=$LLAMA/gguf-py taskset -c 0-15 $PYO $RD/gguf_tensor_identity.py $RQ $EV > $D/release_build_$k.identity.log 2>&1; then
    cp $D/release_build_$k.identity.log $OUT/.rb_identical; rm -f $RQ
    echo "[$(ts)] RB_IDENTICAL $k $(head -1 $OUT/.rb_identical)" >> $L
  else echo "[$(ts)] RB_ABORT $k NOT identical: $(head -1 $D/release_build_$k.identity.log) (rebuilt Q8_0 kept for inspection)" >> $L; exit 1; fi
done
echo "[$(ts)] RB_DONE" >> $L
