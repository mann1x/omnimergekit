#!/bin/bash
# qwen4_download_sdc.sh -- bm-919 step 1 (redo 2026-12-15): stock Qwen/Qwen4-35B-A3B BF16 (113.7 GB, 55 files) at the PINNED revision onto
# bs2 /mnt/sdc/ml/models (the 12-11 copy on the root fs was deleted on the owner's order to recover disk; root is at its 200 G floor
# now, /mnt/sdc has ~495 G). Single-stream curl -4 -L per file (hf_xet wedges on
# big files on bs2, see feedback_bs2_hf_download_ipv6_bbr_xet), resumable (-C -), every LFS file sha256-checked against the Hub
# metadata. Never overwrites a verified file. Lines QDL_* in $OUT/download.log.
set -uo pipefail
REPO=Qwen/Qwen4-35B-A3B; REV=${REV:-c93e56b88723044caa5fb44d752795e41f7a0cc8}
OUT=/mnt/sdc/ml/models/Qwen4-35B-A3B; mkdir -p $OUT; L=$OUT/download.log; PY=/srv/ml/envs/envs/omnimergekit/bin/python
say(){ echo "[qdl $(date -u +%FT%TZ)] $*" | tee -a $L; }
free=$(df -BG --output=avail /mnt/sdc | tail -1 | tr -dc 0-9); [ "$free" -gt 300 ] || [ -s $OUT/MANIFEST.tsv ] || { say "QDL_FAIL /mnt/sdc only ${free} G free"; exit 1; }
$PY - "$REPO" "$REV" > $OUT/MANIFEST.tsv.new <<'PY' || { say "QDL_FAIL manifest"; exit 1; }
import sys
from huggingface_hub import HfApi
i = HfApi().model_info(sys.argv[1], revision=sys.argv[2], files_metadata=True)
for s in i.siblings:
    print(s.rfilename, s.size or 0, s.lfs.sha256 if s.lfs else "-", sep="\t")
PY
mv $OUT/MANIFEST.tsv.new $OUT/MANIFEST.tsv
say "QDL_START $REPO@$REV $(wc -l < $OUT/MANIFEST.tsv) files $(awk '{s+=$2} END {printf "%.1f", s/1e9}' $OUT/MANIFEST.tsv) GB -> $OUT"
bad=0
while IFS=$'\t' read -r f sz sha; do
  [ -e "$OUT/.ok/$f" ] && continue
  mkdir -p "$(dirname "$OUT/$f")" "$(dirname "$OUT/.ok/$f")"
  ok=0
  for try in 1 2 3 4 5; do
    curl -4 -sSL --fail --retry 5 --retry-delay 10 --speed-limit 1000000 --speed-time 120 -C - \
      -o "$OUT/$f.part" "https://huggingface.co/$REPO/resolve/$REV/$f" < /dev/null && { ok=1; break; }
    say "QDL_RETRY $f try $try"; sleep 20
  done
  [ $ok = 1 ] || { say "QDL_FAIL download $f"; bad=1; continue; }
  got=$(stat -c %s "$OUT/$f.part")
  [ "$got" = "$sz" ] || { say "QDL_FAIL size $f $got != $sz"; rm -f "$OUT/$f.part"; bad=1; continue; }
  if [ "$sha" != "-" ]; then
    s=$(sha256sum "$OUT/$f.part" | cut -d' ' -f1); [ "$s" = "$sha" ] || { say "QDL_FAIL sha $f"; rm -f "$OUT/$f.part"; bad=1; continue; }
  fi
  mv "$OUT/$f.part" "$OUT/$f" && touch "$OUT/.ok/$f"
  say "QDL_FILE $f $sz"
done < $OUT/MANIFEST.tsv
[ $bad = 0 ] && say "QDL_DONE $(du -sh $OUT | cut -f1)" || say "QDL_FAIL some files failed; rerun to resume"
