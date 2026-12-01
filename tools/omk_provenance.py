# SPDX-License-Identifier: Apache-2.0
"""Provenance sidecars: every producer records the exact command that made its artifact.

A recipe is reproducible only if the command, the script version and the input hashes travel with the artifact.
`write_sidecar(out_path, inputs=[...])` writes `<out_path>.provenance.json` (or `<dir>/omk_provenance.json` for a
directory artifact) with argv, cwd, script sha256, git revision + dirty flag of the script's repo, input sha256s, the
output sha256 (files only) and the UTC time. recipes/*/results/*.json without a sidecar fail
scripts/test_recipe_provenance.py (see docs/RECIPE_REPRODUCIBILITY_PROTOCOL.md).
"""
import datetime
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path


def sha256(path) -> str:
    """sha256 of a file, streamed."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _git(script: Path) -> dict:
    def run(*a):
        return subprocess.run(["git", "-C", str(script.parent), *a], capture_output=True, text=True).stdout.strip()
    rev = run("rev-parse", "HEAD")
    if not rev:
        return {"git_rev": None}
    return {"git_rev": rev, "git_dirty_script": bool(run("status", "--porcelain", "--", str(script)))}


def write_sidecar(out_path, inputs=(), extra=None) -> Path:
    """Write the provenance sidecar for `out_path`; returns the sidecar path."""
    out = Path(out_path)
    script = Path(sys.argv[0]).resolve()
    rec = {
        "argv": [sys.executable, *sys.argv],
        "cwd": os.getcwd(),
        "script": str(script),
        "script_sha256": sha256(script) if script.is_file() else None,
        **_git(script),
        "inputs": {str(Path(p).resolve()): sha256(p) for p in inputs if Path(p).is_file()},
        "output": str(out.resolve()),
        "output_sha256": sha256(out) if out.is_file() else None,
        "utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        **(extra or {}),
    }
    side = out / "omk_provenance.json" if out.is_dir() else out.with_name(out.name + ".provenance.json")
    side.write_text(json.dumps(rec, indent=1) + "\n")
    return side
