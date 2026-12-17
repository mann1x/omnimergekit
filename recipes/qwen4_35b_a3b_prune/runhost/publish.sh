#!/bin/bash
# bm-919: publish the pruned BF16 checkpoint as ManniX-ITA/Qwen4-27B-A3B-Coder (owner 2026-12-16: weights + recipe + maps
# + card with the evaluations and the comparison against the other prunes; no GGUF ladder from us).
#   publish.sh upload    stage (hard links), create the repo PRIVATE, `hf upload-large-folder` (resumable: a rerun
#                        continues), verify every staged file against the remote sizes. Lines PUB_*.
#   publish.sh public    refuse while the card holds a PLACEHOLDER; upload the final card + maps, verify, full-history
#                        gitleaks (blob-less clone, GIT_ASKPASS, no token in URL or config) + e-mail check, then public.
# Launch detached; drain: kill the pid in $Q/publish/publish.pid (the upload resumes on rerun).
set -u
ph=${1:?upload|verify|public}; N=Qwen4-27B-A3B-Coder; NS=ManniX-ITA; Q=/mnt/sdc/ml/qwen4; R=$Q/release/$N; P=$Q/publish; S=$P/$N
HERE=$(dirname "$(readlink -f "$0")"); RD=$HERE/..; D=$Q/dropmap_v1; L=$P/publish.log
# The release dir holds the Razor selection since 2026-12-17 (bm-932): its maps go to maps/razor/, the first round's stay
# in maps/; the canary of the released weights is the candidate's own run (CN), copied under the repo name.
RZ=$Q/dropmap_razor; RZN=${RZN:-Rzab_refill_tot}; CN=${CN:-$RZN}
HF=/srv/ml/envs/envs/omnimergekit/bin/hf; PY=/srv/ml/envs/envs/omnimergekit/bin/python
mkdir -p "$P"; say() { echo "[$(date -u +%FT%TZ)] $*" >> "$L"; }
echo $$ > $P/publish.pid
eval "$(grep -m1 '^export HF_TOKEN=' ~/.bashrc)"; export HF_TOKEN="${HF_TOKEN:?HF_TOKEN must be exported}"
[ -f "$R/BUILD_DONE" ] && grep -q "REL_VERIFY ok" "$Q/release/$N.build.log" || { say "PUB_ABORT $R is not a verified release build"; exit 1; }
[ -s "$RD/release/README.md" ] || { say "PUB_ABORT no card at $RD/release/README.md"; exit 1; }
stage_small() {   # card, maps and evaluation records: copied (small), refreshed on every call
  mkdir -p "$S/maps/drop_maps" "$S/maps/canary"
  cp "$RD/release/README.md" "$S/README.md"
  cp "$D/competence_cats_ws.json" "$D/eval/nll_table.json" "$D/eval/nll_table.txt" "$S/maps/"
  for d in "$D"/eval/*/shard_0; do n=$(basename "$(dirname "$d")"); case $n in X_*) continue;; esac   # the scored candidates of ours
    cp "$D/$n.json" "$S/maps/drop_maps/"; cp "$D/$n.json.provenance.json" "$S/maps/drop_maps/" 2>/dev/null; done
  cmp -s "$R/drop_map.json" "$RZ/$RZN.json" || { say "PUB_ABORT $R/drop_map.json is not $RZ/$RZN.json"; return 1; }
  mkdir -p "$S/maps/razor/drop_maps"
  cp "$RZ/competence_ab_${RZN#Rzab_}.json" "$RZ/eval/nll_table.json" "$RZ/eval/nll_table.txt" "$RZ/overlap.txt" "$S/maps/razor/"
  for d in "$RZ"/eval/*/shard_0; do n=$(basename "$(dirname "$d")")
    cp "$RZ/$n.json" "$S/maps/razor/drop_maps/"; cp "$RZ/$n.json.provenance.json" "$S/maps/razor/drop_maps/" 2>/dev/null; done
  python3 -I "$RD/canary_check.py" "$Q/canary" stock35b "$CN" Qwen4-27B-A3B-Coder X_swarm_reap192 X_mchen04_reap192_m X_yanauto_rsum192_m > "$S/maps/canary/summary.txt" 2>&1
  for t in humanevalplus_full_think multipl_e_100; do   # released model = $CN's run; first_selection = the 12-16 release
    for nn in "stock35b:stock35b" "$CN:$N" "Qwen4-27B-A3B-Coder:first_selection"; do
      f=$(ls "$Q/canary/${nn%%:*}/$t"/*/*/summary.json 2>/dev/null | head -1); [ -n "$f" ] && cp "$f" "$S/maps/canary/${nn#*:}.$t.summary.json"; done; done
  [ -s "$Q/canary/$CN/vision_eval.json" ] || { say "PUB_ABORT no vision check for $CN"; return 1; }
  cp "$Q/canary/$CN/vision_eval.json" "$S/maps/canary/$N.vision_eval.json"
  cp "$Q/canary/Qwen4-27B-A3B-Coder/vision_eval.json" "$S/maps/canary/first_selection.vision_eval.json" 2>/dev/null
  cp "$Q/vision_check/base35b_eval.json" "$S/maps/canary/stock35b.vision_eval.json" 2>/dev/null
}
verify() {
  "$PY" -I - "$NS/$N" "$S" >> "$L" 2>&1 <<'PYV'
import os, sys
from huggingface_hub import HfApi
repo, d = sys.argv[1], sys.argv[2]
info = HfApi().model_info(repo, files_metadata=True)
remote = {s.rfilename: s.size for s in info.siblings}
local = {}
for root, dirs, files in os.walk(d):
    dirs[:] = [x for x in dirs if not x.startswith(".")]
    for f in files:
        if not f.startswith("."):
            p = os.path.join(root, f); local[os.path.relpath(p, d)] = os.path.getsize(p)
bad = sorted(k for k, v in local.items() if remote.get(k) != v)
# content: the Hub's sha256 of every large file against the release build's SHA256SUMS
sums = dict(reversed(l.split(None, 1)) for l in open(os.path.join(d, "SHA256SUMS")).read().splitlines() if l.strip())
sums = {k.strip().lstrip("*"): v for k, v in sums.items()}
hub = {s.rfilename: s.lfs.sha256 for s in info.siblings if getattr(s, "lfs", None)}
wrong = sorted(k for k, v in hub.items() if k in sums and sums[k] != v)
checked = sum(1 for k in hub if k in sums)
missing = sorted(k for k in sums if k.endswith(".safetensors") and k not in hub)
print(f"verify {repo}: {len(local)} staged, {len(remote)} remote, size mismatches {bad[:10]}; sha256 checked {checked}, wrong {wrong[:5]}, weight files without a Hub sha256 {missing[:5]}")
sys.exit(1 if bad or wrong or missing else 0)
PYV
}
case $ph in
verify) verify && say "PUB_VERIFIED $NS/$N" || { say "PUB_FAIL verify"; exit 1; };;
upload)
  say "PUB_START upload recipe $(cut -c1-40 "$HERE/COMMIT" 2>/dev/null)"
  mkdir -p "$S"
  ( cd "$R" && find . -type f ! -name BUILD_DONE -print0 | while IFS= read -r -d '' f; do mkdir -p "$S/$(dirname "$f")"; ln -f "$f" "$S/$f"; done )
  stage_small || exit 1
  say "PUB_STAGED $(find "$S" -type f -not -path '*/.cache/*' | wc -l) files $(du -sh --apparent-size "$S" | cut -f1)"
  "$HF" repo create "$NS/$N" --repo-type model --private --exist-ok >> "$L" 2>&1 || { say "PUB_FAIL create"; exit 1; }
  taskset -c 24-31 "$HF" upload-large-folder "$NS/$N" "$S" --repo-type model --num-workers 6 > "$P/upload.log" 2>&1 || { say "PUB_FAIL upload (rerun resumes)"; exit 1; }
  verify || { say "PUB_FAIL verify"; exit 1; }
  say "PUB_UPLOADED $NS/$N (private)";;
public)
  say "PUB_START public recipe $(cut -c1-40 "$HERE/COMMIT" 2>/dev/null)"
  grep -q "PLACEHOLDER" "$RD/release/README.md" && { say "PUB_ABORT the card still holds a PLACEHOLDER"; exit 1; }
  stage_small || exit 1
  "$HF" upload "$NS/$N" "$S/README.md" README.md --repo-type model --commit-message "Model card" >> "$P/upload_small.log" 2>&1 \
    && "$HF" upload "$NS/$N" "$S/maps" maps --repo-type model --commit-message "Expert maps, drop maps, evaluation records" >> "$P/upload_small.log" 2>&1 \
    || { say "PUB_FAIL card/maps upload"; exit 1; }
  verify || { say "PUB_FAIL verify"; exit 1; }
  G=$P/.scan; rm -rf "$G"; A=$P/.askpass; printf '#!/bin/sh\ncase "$1" in Username*) echo %s;; *) echo "$HF_TOKEN";; esac\n' "$NS" > "$A"; chmod 700 "$A"
  GIT_ASKPASS=$A GIT_TERMINAL_PROMPT=0 GIT_LFS_SKIP_SMUDGE=1 git -c credential.helper= clone -q "https://huggingface.co/$NS/$N" "$G" >> "$L" 2>&1 || { say "PUB_FAIL clone"; rm -f "$A"; exit 1; }
  rm -f "$A"
  gitleaks git "$G" --no-banner > "$P/gitleaks.log" 2>&1; gl=$?
  # e-mail addresses in what WE wrote (card, maps, provenance, sums) and in the commit metadata; upstream files carried unchanged are not ours
  em=$( { git -C "$G" log --all -p -- README.md drop_map.json maps omk_provenance.json SHA256SUMS; git -C "$G" log --all --format='%ae %ce'; } \
        | grep -aEo '[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[a-z]{2,}' | grep -v 'users.noreply\|noreply@\|@huggingface.co' | sort -u | head -5)
  [ $gl -eq 0 ] && [ -z "$em" ] || { say "PUB_ABORT scan gitleaks rc=$gl emails=[$em] (stays private)"; exit 1; }
  rm -rf "$G"
  "$PY" -I -c "from huggingface_hub import HfApi; HfApi().update_repo_settings('$NS/$N', private=False)" >> "$L" 2>&1 || { say "PUB_FAIL public"; exit 1; }
  say "PUB_PUBLIC https://huggingface.co/$NS/$N (gitleaks clean)";;
*) echo "usage: publish.sh upload|verify|public"; exit 2;;
esac
