#!/bin/bash
# bm-932 (owner 2026-12-17): publish the Razor-map 27B GGUFs on ManniX-ITA/Qwen4-27B-A3B-Coder-GGUF, replacing the
# first-map files under the same names. Upload only (nice + ionice idle, beside opencoti's perf-sensitive GPU claims):
# the tiers were built, sanity-checked (ladder_build.log) and termination-probed by gguf27_ladder.sh PUBLISH=0, and
# scored by razor_canary_lanes.sh, so nothing is re-run here. Steps: render the card (gguf27_card.py --canary), upload
# the 4 tiers and their .sha256 sidecars + imatrix.gguf / imatrix.dat / imatrix.coverage.txt + README.md, then check every Hub LFS sha256 against
# the local one and every Hub .sha256 sidecar against the LFS sha256 of its file. Lines RGP_*.   OMK=<omnimergekit tree> gguf27_razor_publish.sh
set -uo pipefail
OMK=${OMK:?tree}; Q=/mnt/sdc/ml/qwen4; G=$Q/gguf_27b; R=ManniX-ITA/Qwen4-27B-A3B-Coder-GGUF; L=$Q/razor_release.log
PY=/srv/ml/envs/envs/omnimergekit/bin/python; PYQ=/mnt/sdc/envs/omk-modelopt-q4/bin/python; TIERS=IQ2_XXS,IQ2_M,IQ3_M,IQ4_XS
say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$L"; }
grep -a -q "LADDER_READY" $G/ladder.log || { say "RGP_ABORT the ladder is not ready"; exit 1; }
NOTE="**2026-12-17: rebuilt from a new expert selection.** The BF16 model was republished the same day with a better drop map (the Razor score, see its card); the imatrix, the four files and every number on this card are new. The files first uploaded here, from the earlier selection, were replaced under the same names (they stay in the repository history)."
$PYQ $OMK/recipes/qwen4_35b_a3b_prune/gguf27_card.py --dir $G --gguf-py /mnt/sdc/ml/llama.cpp-b12386/gguf-py --out $G/README.md \
  --tiers $TIERS --canary $Q/canary_gguf_razor --note "$NOTE" > $G/card.json 2> $G/card.err || { say "RGP_ABORT card: $(tail -n 1 $G/card.err)"; exit 1; }
say "RGP_CARD $(wc -l < $G/README.md) lines"
( cd $G && sha256sum imatrix.coverage.txt > imatrix.coverage.sha256 )
nice -n 19 ionice -c 3 $PY - "$G" "$R" "$TIERS" <<'PY' 2>&1 | tee -a $L
import hashlib, sys
from pathlib import Path
from huggingface_hub import HfApi
g, repo, tiers = Path(sys.argv[1]), sys.argv[2], sys.argv[3].split(",")
api = HfApi()
# each GGUF with its .sha256 sidecar: a republish under the same names must replace the sidecars too (2026-12-18: the
# first Razor run uploaded only the GGUFs, and the Hub kept the first map's four sidecars, a false mismatch for anyone
# checking a download)
files = [f for t in tiers for f in (f"Qwen4-27B-A3B-Coder-{t}.gguf", f"Qwen4-27B-A3B-Coder-{t}.gguf.sha256")]
files += ["imatrix.gguf", "imatrix.dat", "imatrix.coverage.txt", "README.md"]
def local_sha(name):
    side = {"imatrix.gguf": "imatrix.sha256", "imatrix.dat": "imatrix.dat.sha256", "imatrix.coverage.txt": "imatrix.coverage.sha256"}
    s = g / side.get(name, name + ".sha256")
    if s.exists():
        return s.read_text().split()[0]
    return hashlib.sha256((g / name).read_bytes()).hexdigest()
for name in files:  # the card last, so the page never describes files that are not there yet
    api.upload_file(path_or_fileobj=str(g / name), path_in_repo=name, repo_id=repo,
                    commit_message=f"Razor-map rebuild (2026-12-17): {name}")
    print(f"RGP_UPLOADED {name}", flush=True)
bad = []
info = {x.path: x for x in api.list_repo_tree(repo, expand=True)}
for name in files:
    x = info.get(name)
    if x is None:
        hub = None
    elif x.lfs is not None:
        hub = x.lfs.sha256
    else:  # a small file kept in git (the card): hash the downloaded copy
        hub = hashlib.sha256(Path(api.hf_hub_download(repo, name, force_download=True)).read_bytes()).hexdigest()
    ok = hub == local_sha(name)
    print(f"RGP_VERIFY {name} hub {str(hub)[:16]} local {local_sha(name)[:16]} {'OK' if ok else 'MISMATCH'}", flush=True)
    bad += [] if ok else [name]
# every sidecar on the Hub (ours or left from an earlier upload) must name the LFS sha256 of the file it describes
for p, x in sorted(info.items()):
    if p.endswith(".sha256") and p[:-7] in info and info[p[:-7]].lfs is not None:
        said = Path(api.hf_hub_download(repo, p, force_download=True)).read_text().split()[0]
        ok = said == info[p[:-7]].lfs.sha256
        print(f"RGP_SIDECAR {p} says {said[:16]} file {info[p[:-7]].lfs.sha256[:16]} {'OK' if ok else 'STALE'}", flush=True)
        bad += [] if ok else [p]
print("RGP_DONE all files match" if not bad else f"RGP_FAIL mismatch {bad}", flush=True)
PY
