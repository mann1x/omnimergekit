#!/bin/bash
# Owner 2026-12-03: release tiers = Q8_0 + Q4_K_M only. imatrix per model = owner DECISION 2026-12-02 (bm-909):
#   Coder        -> AtomicChat calib-corpora builds/ornith-1.5-moe calib_train.txt (sha 7bdcf12b, tokenizer 5f9e4d49 = ours),
#                   llama-imatrix --parse-special, all chunks, on the rwA BF16 GGUF (GPU1)
#   Neuromancer  -> Cyber-Tiel imatrix (35B, 256 experts) sliced to nm-rwA's kept experts (imatrix_expert_slice.py,
#                   per-tensor shape check)
# Quants: canonical scripts/quantize_gguf.py (pre-staged imatrix.dat, --only Q8_0,Q4_K_M, no upload, KLD vs BF16;
#   --no-sanity-check per feedback_quantize_gguf_sanity_breaks_qwen36). Every imatrix kept next to its quants.
# Folders: release_build.sh output models/<Name>-rwA becomes models/<Name>; the old metadata-only folder -> <Name>.v1_meta.
# Drainable: pidfile + ops_chains.txt; imatrix resumes from its newest --save-frequency copy (--in-file + --chunk);
#   the engine skips an existing base/quant on rerun.
set -u
export CUDA_VISIBLE_DEVICES=1   # NOTE nvidia-smi ignores this: gpu_ok queries physical --id=1
D=/mnt/sdc/ml/cybertiel; L=$D/release_quant.log; M=/mnt/sdc/ml/models; G=$D/gguf
RD=/srv/ml/repos/omnimergekit/recipes/cyber_tiel_coder_35b_a3b_prune; OMK=/srv/ml/repos/omnimergekit
export LLAMA_CPP_HOME=/mnt/sdc/ml/llama.cpp-b12386
PYO=/srv/ml/envs/envs/omnimergekit/bin/python
TPL_SHA=b725155f2fce78b339a6f0ce7ef6e9a8c34240b39f8548e51e7b53eb583dda33
AC_SHA=7bdcf12b8bb3ea09dced71e78aa7ebd8da16f67a3ee032a02198d940fe929408
AC_URL=https://huggingface.co/datasets/AtomicChat/calib-corpora/resolve/main/builds/ornith-1.5-moe
ts(){ date -u +%FT%TZ; }
echo $$ > $D/release_quant.pid
grep -q "^$D/release_quant.pid|" $D/ops_chains.txt || echo "$D/release_quant.pid|bash $RD/runhost/release_quant.sh|$L" >> $D/ops_chains.txt
echo "[$(ts)] RQ_START repo $(git -C $OMK rev-parse --short HEAD)" >> $L
gpu_ok(){ local f; f=$(nvidia-smi --id=1 --query-gpu=memory.free --format=csv,noheader,nounits); [ "$f" -ge 80000 ] || { echo "[$(ts)] RQ_ABORT GPU1 free ${f}MiB < 80000" >> $L; exit 3; }; }

# 1 folder rename (release names)
for k in Coder Neuromancer; do
  N=Cyber-Tiel-$k-27B-A3B
  if [ -d $M/$N-rwA ]; then
    [ -f $M/$N-rwA/.rb_identical ] || { echo "[$(ts)] RQ_ABORT $N-rwA not identity-checked" >> $L; exit 1; }
    if ls $M/$N/*.safetensors >/dev/null 2>&1; then echo "[$(ts)] RQ_ABORT $M/$N still has weights" >> $L; exit 1; fi
    [ -e $M/$N.v1_meta ] && { echo "[$(ts)] RQ_ABORT $M/$N.v1_meta exists" >> $L; exit 1; }
    mv $M/$N $M/$N.v1_meta && mv $M/$N-rwA $M/$N && echo "[$(ts)] RQ_RENAMED $N-rwA -> $N (old meta -> $N.v1_meta)" >> $L
  fi
  [ -f $M/$N/.rb_identical ] || { echo "[$(ts)] RQ_ABORT $M/$N is not the rwA build" >> $L; exit 1; }
done

# 2 Neuromancer imatrix: slice
RN=$D/release/Cyber-Tiel-Neuromancer-27B-A3B; mkdir -p $RN
if [ -s $RN/imatrix.dat ]; then echo "[$(ts)] RQ_SKIP nm imatrix" >> $L; else
  taskset -c 0-15 $PYO $RD/imatrix_expert_slice.py --src $D/imatrix/Cyber-Tiel-Coder-35B-A3B.imatrix.gguf \
    --drop-map $D/neuromancer_rw/drop_nm_rwA_full.json --check-model $G/Cyber-Tiel-Neuromancer-27B-A3B-rwA-Q8_0.gguf \
    --gguf-py $LLAMA_CPP_HOME/gguf-py --out $RN/imatrix.cybertiel_sliced_nm_rwA.gguf > $RN/imatrix_slice.log 2>&1 \
    || { echo "[$(ts)] RQ_FAIL nm imatrix slice: $(tail -1 $RN/imatrix_slice.log)" >> $L; exit 1; }
  cp $RN/imatrix.cybertiel_sliced_nm_rwA.gguf $RN/imatrix.dat
  echo "[$(ts)] RQ_NM_IMATRIX $(head -1 $RN/imatrix_slice.log) sha $(sha256sum $RN/imatrix.dat | cut -c1-16)" >> $L
fi

engine(){  # $1 Name $2 outdir
  gpu_ok
  ( cd $OMK/scripts && taskset -c 0-15 $PYO quantize_gguf.py --model $M/$1 --output-dir $2 --only Q8_0,Q4_K_M \
      --no-upload --no-sanity-check --base-model-id ManniX-ITA/$1 --chat-template-sha256 $TPL_SHA --ngl 99 --threads 16 ) > $2/quantize_gguf.log 2>&1 \
    || { echo "[$(ts)] RQ_FAIL engine $1: $(grep -a -iE 'error|fail' $2/quantize_gguf.log | tail -1 | cut -c1-200)" >> $L; exit 1; }
  for q in Q8_0 Q4_K_M; do [ -s $2/$1-$q.gguf ] || { echo "[$(ts)] RQ_FAIL $1-$q.gguf missing" >> $L; exit 1; }; done
  echo "[$(ts)] RQ_QUANTS $1 $(cd $2 && ls -l $1-*.gguf | awk '{printf "%s=%.1fG ", $9, $5/2^30}')" >> $L
}
# 3 Neuromancer quants
if [ -s $RN/Cyber-Tiel-Neuromancer-27B-A3B-Q4_K_M.gguf ] && [ -s $RN/Cyber-Tiel-Neuromancer-27B-A3B-Q8_0.gguf ]; then
  echo "[$(ts)] RQ_SKIP nm quants" >> $L; else engine Cyber-Tiel-Neuromancer-27B-A3B $RN; fi

# 4 Coder imatrix: AtomicChat corpus, resumable
RC=$D/release/Cyber-Tiel-Coder-27B-A3B; mkdir -p $RC; AC=$D/imatrix/ac_ornith-1.5-moe; mkdir -p $AC
if [ "$(sha256sum $AC/calib_train.txt 2>/dev/null | cut -d' ' -f1)" != "$AC_SHA" ]; then
  curl -sfL -o $AC/calib_train.txt.part $AC_URL/calib_train.txt && curl -sfL -o $AC/manifest.json $AC_URL/manifest.json \
    && mv $AC/calib_train.txt.part $AC/calib_train.txt || { echo "[$(ts)] RQ_FAIL AC download" >> $L; exit 1; }
  [ "$(sha256sum $AC/calib_train.txt | cut -d' ' -f1)" = "$AC_SHA" ] || { echo "[$(ts)] RQ_ABORT AC calib sha mismatch" >> $L; exit 1; }
  echo "[$(ts)] RQ_AC_CORPUS ok sha ${AC_SHA:0:16}" >> $L
fi
IM=$RC/imatrix.ac_ornith-1.5-moe.gguf
if [ -s $RC/imatrix.dat ]; then echo "[$(ts)] RQ_SKIP coder imatrix" >> $L; else
  gpu_ok
  BF=$G/Cyber-Tiel-Coder-27B-A3B-rwA-BF16.gguf; [ -f $BF.ok ] || { echo "[$(ts)] RQ_ABORT $BF not verified" >> $L; exit 1; }
  last=$(ls $IM.at_* 2>/dev/null | sed 's/.*\.at_//' | sort -n | tail -1)
  RES=(); [ -n "$last" ] && RES=(--in-file $IM.at_$last --chunk $last) && echo "[$(ts)] RQ_IMATRIX_RESUME from chunk $last" >> $L
  echo "[$(ts)] RQ_IMATRIX_START coder" >> $L
  taskset -c 0-15 $LLAMA_CPP_HOME/build/bin/llama-imatrix -m $BF -f $AC/calib_train.txt -o $IM -ngl 99 --chunks -1 \
    --parse-special --save-frequency 500 "${RES[@]}" > $RC/imatrix.log 2>&1 \
    || { echo "[$(ts)] RQ_FAIL coder imatrix rc=$? (resume = rerun)" >> $L; exit 1; }
  [ -s $IM ] || { echo "[$(ts)] RQ_FAIL coder imatrix empty" >> $L; exit 1; }
  cp $IM $RC/imatrix.dat; echo "[$(ts)] RQ_CODER_IMATRIX sha $(sha256sum $IM | cut -c1-16)" >> $L
fi
# 5 Coder quants
if [ -s $RC/Cyber-Tiel-Coder-27B-A3B-Q4_K_M.gguf ] && [ -s $RC/Cyber-Tiel-Coder-27B-A3B-Q8_0.gguf ]; then
  echo "[$(ts)] RQ_SKIP coder quants" >> $L; else engine Cyber-Tiel-Coder-27B-A3B $RC; fi
echo "[$(ts)] RQ_DONE" >> $L
