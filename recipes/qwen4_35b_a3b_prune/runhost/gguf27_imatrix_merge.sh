#!/bin/bash
# bm-928: merge the imatrix parts of gguf27_imatrix_worker.sh into the imatrix of Qwen4-27B-A3B-Coder.
#   gguf27_imatrix_merge.sh        writes $G/imatrix.gguf (statistics with per-expert counts) and $G/imatrix.dat
#                                  (legacy format of the same statistics; the name quantize_gguf.py picks up)
# Refuses while a part is still claimed (a .lock dir) or when the 24 parts are not all there. Never overwrites.
set -uo pipefail
Q=/mnt/sdc/ml/qwen4; G=$Q/gguf_27b; O=$G/imatrix_q8; L=/mnt/sdc/ml/llama.cpp-b12386/build/bin
PY=/mnt/sdc/envs/omk-modelopt-q4/bin/python; GP=/mnt/sdc/ml/llama.cpp-b12386/gguf-py
say() { echo "[$(date -u +%FT%TZ)] $*"; }
[ -e $G/imatrix.gguf ] || [ -e $G/imatrix.dat ] && { say "IMERGE_FAIL imatrix.gguf or imatrix.dat exists (never overwritten)"; exit 1; }
ls -d $O/*.lock > /dev/null 2>&1 && { say "IMERGE_FAIL parts still running: $(ls -d $O/*.lock | wc -l)"; exit 1; }
n=$(ls $O/part_?????.gguf 2> /dev/null | wc -l); [ "$n" -eq 24 ] || { say "IMERGE_FAIL $n of 24 parts"; exit 1; }
list=$(ls $O/part_?????.gguf | sort | tr '\n' ','); list=${list%,}
export CUDA_VISIBLE_DEVICES=
$L/llama-imatrix -m $G/Qwen4-27B-A3B-Coder-Q8_0.gguf --in-file "$list" --output-format gguf -o $G/imatrix.gguf.part > $G/imatrix_merge.log 2>&1 \
  && mv $G/imatrix.gguf.part $G/imatrix.gguf || { say "IMERGE_FAIL merge: $(tail -n 2 $G/imatrix_merge.log | tr '\n' ' ' | cut -c1-200)"; exit 1; }
$L/llama-imatrix -m $G/Qwen4-27B-A3B-Coder-Q8_0.gguf --in-file $G/imatrix.gguf --output-format dat -o $G/imatrix.dat.part >> $G/imatrix_merge.log 2>&1 \
  && mv $G/imatrix.dat.part $G/imatrix.dat || { say "IMERGE_FAIL legacy format: $(tail -n 2 $G/imatrix_merge.log | tr '\n' ' ' | cut -c1-200)"; exit 1; }
PYTHONPATH=$GP $PY - $G/imatrix.gguf $O <<'PY' || { say "IMERGE_FAIL chunk check"; exit 1; }
import glob, sys
import gguf
def chunks(p):
    f = gguf.GGUFReader(p).fields["imatrix.chunk_count"]
    return int(f.parts[f.data[0]][0])
parts = sorted(glob.glob(sys.argv[2] + "/part_?????.gguf"))
per = [chunks(p) for p in parts]
total = chunks(sys.argv[1])
print("   parts", len(parts), "chunks per part", sorted(set(per)), "sum", sum(per), "merged file", total)
assert total == sum(per), "merged chunk count differs from the sum of the parts"
PY
( cd $G && sha256sum imatrix.gguf imatrix.dat > imatrix.sha256 )
say "IMERGE_DONE $(ls -la $G/imatrix.gguf $G/imatrix.dat | awk '{print $5}' | tr '\n' ' ') $(cut -c1-16 $G/imatrix.sha256 | tr '\n' ' ')"
