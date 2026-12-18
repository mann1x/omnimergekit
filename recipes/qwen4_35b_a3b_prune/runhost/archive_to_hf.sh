#!/usr/bin/env bash
# archive_to_hf.sh DIR REPO — archive a run directory to a PRIVATE HF model repo, then verify every file against the Hub.
#   Upload is `hf upload-large-folder` (resumable: rerun continues). Verify: every local file must exist on the Hub with
#   the same size, and LFS files with the same sha256. Deletes NOTHING: the local copy is removed by hand (owner-approved,
#   DELETED.log) only after AR_VERIFIED. Lines: AR_START / AR_UPLOADED / AR_VERIFIED n files / AR_FAIL reason.
#   Token: the hf CLI's cached login (~/.cache/huggingface/token) or HF_TOKEN; never printed.
set -uo pipefail
D=${1:?DIR}; R=${2:?REPO e.g. ManniX-ITA/name}; D=$(readlink -f "$D")
L=${AR_LOG:-$D.archive_to_hf.log}; HF=${HF:-hf}
PY=${AR_PY:-$(head -n 1 "$(command -v "$HF")" | sed "s/^#!//")}   # the python that has huggingface_hub
EXCL=${AR_EXCLUDE:-"*.lock *.pid control .cache/**"}
say(){ echo "[$(date -u +%FT%TZ)] $*" | tee -a "$L"; }
say "AR_START $D -> $R (private)"
$HF repo create "$R" --repo-type model --private --exist-ok >> "$L" 2>&1 || { say "AR_FAIL repo create"; exit 1; }
"$PY" - "$R" <<'EOF' || { say "AR_FAIL repo is not private"; exit 1; }
import sys; from huggingface_hub import HfApi
sys.exit(0 if HfApi().repo_info(sys.argv[1]).private else 1)
EOF
set -f; ex=(); for p in $EXCL; do ex+=(--exclude "$p"); done; set +f   # patterns, never expanded here
if [ "${AR_MODE:-large}" = folder ]; then
  # AR_MODE=folder: ONE commit for the whole tree (upload_folder). upload-large-folder commits a few files at a time and
  # a tree of >1,000 files hits the Hub's 256 commits/hour limit (2026-12-18: ternary_v1, 1,608 files, stuck at 795 after
  # 4 h of retries). Blobs already on the Hub are not sent again. On a rate-limit error it waits 10 min and retries (6 h).
  "$PY" - "$D" "$R" "$EXCL" >> "$L" 2>&1 <<'PYEOF' || { say "AR_FAIL upload_folder (rerun resumes)"; exit 1; }
import sys, time
from huggingface_hub import HfApi
from huggingface_hub.utils import HfHubHTTPError
d, repo, excl = sys.argv[1], sys.argv[2], sys.argv[3].split()
ign = excl + [f"**/{p}" for p in excl if "/" not in p]
for attempt in range(36):
    try:
        c = HfApi().upload_folder(repo_id=repo, repo_type="model", folder_path=d, ignore_patterns=ign,
                                  commit_message=f"archive {d}")
        print("AR_COMMIT", getattr(c, "oid", c))
        sys.exit(0)
    except HfHubHTTPError as e:
        if getattr(e.response, "status_code", 0) != 429 and "rate limit" not in str(e).lower():
            raise
        print("AR_RATE_LIMITED, waiting 600 s (attempt", attempt + 1, "of 36)", flush=True)
        time.sleep(600)
sys.exit("rate limit did not clear in 6 h")
PYEOF
else
  nice -n 10 $HF upload-large-folder "$R" "$D" --repo-type model --num-workers 6 "${ex[@]}" >> "$L" 2>&1 \
    || { say "AR_FAIL upload (rerun resumes)"; exit 1; }
fi
say "AR_UPLOADED"
"$PY" - "$D" "$R" "$EXCL" >> "$L" 2>&1 <<'EOF' && say "AR_VERIFIED $(tail -n 1 "$L" | cut -d' ' -f2) files" || { say "AR_FAIL verify"; exit 1; }
import fnmatch, hashlib, os, sys
from huggingface_hub import HfApi
d, repo, excl = sys.argv[1], sys.argv[2], sys.argv[3].split()
hub = {f.path: f for f in HfApi().list_repo_tree(repo, recursive=True, expand=True) if hasattr(f, "size")}
bad = n = 0
for root, dirs, files in os.walk(d):
    for fn in files:
        rel = os.path.relpath(os.path.join(root, fn), d)
        if any(fnmatch.fnmatch(rel, p) or fnmatch.fnmatch(fn, p) for p in excl): continue
        n += 1; p = os.path.join(d, rel); h = hub.get(rel)
        if h is None: print("MISSING", rel); bad += 1; continue
        if h.size != os.path.getsize(p): print("SIZE", rel, h.size, os.path.getsize(p)); bad += 1; continue
        if h.lfs:
            s = hashlib.sha256()
            with open(p, "rb") as f:
                for b in iter(lambda: f.read(1 << 24), b""): s.update(b)
            if s.hexdigest() != h.lfs.sha256: print("SHA", rel); bad += 1
print("checked", n, "bad", bad)
print("OK", n)
sys.exit(1 if bad else 0)
EOF
