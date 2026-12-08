#!/bin/bash
# publish_repair.sh Coder -- bm-910 (owner 2026-12-06/07): the repaired weights REPLACE the files in both existing public repos;
# the old pre-repair K-FAC IQ2_XS is deleted from the GGUF repo (owner 12-07). Fresh staging dirs (publish/repair_r5s50/), so no
# stale upload-large-folder cache from the first upload. Otherwise publish.sh: verify sizes, full-history gitleaks, public.
# Usage: publish_repair.sh Coder|Neuromancer (Coder = r5 step50, bm-910; Neuromancer = r5 step25, bm-911, owner 2026-12-08). Two repos per model: ManniX-ITA/<Name> (BF16 safetensors) and ManniX-ITA/<Name>-GGUF
# (BF16 base GGUF per the bf16-checkpoint rule, Q8_0, Q4_K_M imatrix, imatrix.gguf). Created PRIVATE, uploaded with
# `hf upload-large-folder` (resumable: rerun continues), remote file list + sizes verified, full-history gitleaks
# (blob-less clone, GIT_ASKPASS, no token in URL/config) + email grep, then switched public. Drainable via ops_chains.txt.
set -u
k=${1:?Coder|Neuromancer}; N=Cyber-Tiel-$k-27B-A3B; NS=ManniX-ITA
D=/mnt/sdc/ml/cybertiel; L=$D/publish_repair_$k.log; M=/mnt/sdc/ml/models; R=$D/release/$N; MARK=$([ $k = Coder ] && echo repair_r5s50 || echo repair_r5s25); P=$D/publish/$MARK
RD=/srv/ml/repos/omnimergekit/recipes/cyber_tiel_coder_35b_a3b_prune; HF=/srv/ml/envs/envs/omnimergekit/bin/hf
PY=/srv/ml/envs/envs/omnimergekit/bin/python
ts(){ date -u +%FT%TZ; }
echo $$ > $D/publish_repair_$k.pid
grep -q "^$D/publish_repair_$k.pid|" $D/ops_chains.txt || echo "$D/publish_repair_$k.pid|bash $RD/runhost/publish_repair.sh $k|$L" >> $D/ops_chains.txt
eval "$(grep -m1 '^export HF_TOKEN=' ~/.bashrc)"; export HF_TOKEN="${HF_TOKEN:?HF_TOKEN must be exported}"
echo "[$(ts)] PUB_START $k repo $(git -C /srv/ml/repos/omnimergekit rev-parse --short HEAD)" >> $L
for f in $N-BF16.gguf $N-Q8_0.gguf $N-Q4_K_M.gguf imatrix.dat; do [ -s $R/$f ] || { echo "[$(ts)] PUB_ABORT missing $R/$f" >> $L; exit 1; }; done
[ -f $M/$N/.$MARK ] && [ -f $R/.$MARK ] || { echo "[$(ts)] PUB_ABORT $M/$N or $R is not the repaired build" >> $L; exit 1; }
for c in $N $N-GGUF; do
  grep -q "@@" $RD/cards/$c.README.md && { echo "[$(ts)] PUB_ABORT card $c has unfilled @@ fields" >> $L; exit 1; }
done
# stage (hard links, same filesystem; nothing copied)
S1=$P/$N; S2=$P/$N-GGUF; mkdir -p $S1 $S2
for f in $M/$N/*; do b=$(basename $f); case $b in chat_template.*.txt) continue;; esac; ln -f $f $S1/$b; done
cp $RD/cards/$N.README.md $S1/README.md
ln -f $R/$N-BF16.gguf $S2/; ln -f $R/$N-Q8_0.gguf $S2/; ln -f $R/$N-Q4_K_M.gguf $S2/; ln -f $R/imatrix.dat $S2/imatrix.gguf
cp $RD/cards/$N-GGUF.README.md $S2/README.md
echo "[$(ts)] PUB_STAGED $(ls $S1 | wc -l) + $(ls $S2 | wc -l) files" >> $L
for r in $N $N-GGUF; do
  $HF repo create $NS/$r --repo-type model --private --exist-ok >> $L 2>&1 || { echo "[$(ts)] PUB_FAIL create $r" >> $L; exit 1; }
  taskset -c 0-15 $HF upload-large-folder $NS/$r $P/$r --repo-type model --num-workers 8 > $D/publish_${k}_$r.upload.log 2>&1 \
    || { echo "[$(ts)] PUB_FAIL upload $r (rerun resumes)" >> $L; exit 1; }
  # verify: every staged file present remotely with the same size
  $PY - "$NS/$r" "$P/$r" >> $L 2>&1 <<'PYV' || { echo "[$(ts)] PUB_FAIL verify $r" >> $L; exit 1; }
import os, sys
from huggingface_hub import HfApi
repo, d = sys.argv[1], sys.argv[2]
info = HfApi().model_info(repo, files_metadata=True)
remote = {s.rfilename: s.size for s in info.siblings}
bad = [f for f in os.listdir(d) if not f.startswith(".") and remote.get(f) != os.path.getsize(os.path.join(d, f))]
print(f"verify {repo}: {len(remote)} remote files, mismatches {bad}")
sys.exit(1 if bad else 0)
PYV
  echo "[$(ts)] PUB_UPLOADED $r" >> $L
  if [ $r = $N-GGUF ] && [ $k = Coder ]; then $PY -c "from huggingface_hub import HfApi; HfApi().delete_file('$N-IQ2_XS.gguf', '$NS/$r', commit_message='remove the pre-repair K-FAC IQ2_XS (has the read_files loop bug); re-published from the repaired weights by the K-FAC ladder')" >> $L 2>&1 \
    && echo "[$(ts)] PUB_REMOVED $N-IQ2_XS.gguf" >> $L || echo "[$(ts)] PUB_WARN IQ2_XS delete failed (already gone?)" >> $L; fi
  # full-history gitleaks before going public
  G=$P/.scan_$r; rm -rf $G; A=$P/.askpass_$k; printf '#!/bin/sh\ncase "$1" in Username*) echo %s;; *) echo "$HF_TOKEN";; esac\n' $NS > $A; chmod 700 $A
  GIT_ASKPASS=$A GIT_TERMINAL_PROMPT=0 GIT_LFS_SKIP_SMUDGE=1 git -c credential.helper= clone -q https://huggingface.co/$NS/$r $G >> $L 2>&1 || { echo "[$(ts)] PUB_FAIL clone $r" >> $L; rm -f $A; exit 1; }
  rm -f $A
  gitleaks git $G --no-banner > $D/publish_${k}_$r.gitleaks.log 2>&1; gl=$?
  em=$(git -C $G log --all -p -- . ':!tokenizer.json' ':!vocab.json' ':!merges.txt' | grep -aEo '[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[a-z]{2,}' | grep -v 'users.noreply\|noreply@\|@huggingface.co' | sort -u | head -5)
  [ $gl -eq 0 ] && [ -z "$em" ] || { echo "[$(ts)] PUB_ABORT scan $r gitleaks rc=$gl emails=[$em] (stays private)" >> $L; exit 1; }
  rm -rf $G
  $PY -c "from huggingface_hub import HfApi; HfApi().update_repo_settings('$NS/$r', private=False)" >> $L 2>&1 || { echo "[$(ts)] PUB_FAIL public $r" >> $L; exit 1; }
  echo "[$(ts)] PUB_PUBLIC https://huggingface.co/$NS/$r (gitleaks clean)" >> $L
done
echo "[$(ts)] PUB_DONE $k" >> $L
