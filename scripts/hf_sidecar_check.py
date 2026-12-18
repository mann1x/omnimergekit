#!/usr/bin/env python3
"""Check every ``<file>.sha256`` sidecar of a Hub repo against the Hub's own LFS sha256 of ``<file>``.

A republish under the same names that uploads the files but not their sidecars leaves the old sidecars behind: anyone
running ``sha256sum -c`` on a download then sees a false mismatch (Qwen4-27B-A3B-Coder-GGUF, 2026-12-18: all four).

  hf_sidecar_check.py REPO [REPO ...]              report; exit 1 if any sidecar is stale
  hf_sidecar_check.py REPO --fix                   also commit corrected sidecars, ONE commit, written from the Hub's LFS
                                                   sha256 (the file on the Hub is the truth, a local copy is not needed)
Lines SIDECAR_OK / SIDECAR_STALE / SIDECAR_ORPHAN (sidecar without its file) / SIDECAR_FIXED. Token: the cached login.
"""
import argparse
import sys
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi
from huggingface_hub.hf_api import RepoFile


def check(api: HfApi, repo: str, fix: bool, repo_type: str) -> int:
    tree = {f.path: f for f in api.list_repo_tree(repo, repo_type=repo_type, recursive=True, expand=True)
            if isinstance(f, RepoFile)}
    ops, stale = [], 0
    for p in sorted(x for x in tree if x.endswith(".sha256")):
        target = tree.get(p[: -len(".sha256")])
        if target is None or target.lfs is None:
            print(f"SIDECAR_ORPHAN {repo} {p} (no LFS file {p[:-7]})")
            continue
        said = Path(api.hf_hub_download(repo, p, repo_type=repo_type, force_download=True)).read_text().split()
        want = target.lfs.sha256
        if said and said[0] == want:
            print(f"SIDECAR_OK {repo} {p} {want[:16]}")
            continue
        stale += 1
        print(f"SIDECAR_STALE {repo} {p} says {(said or ['-'])[0][:16]} file {want[:16]}")
        ops.append(CommitOperationAdd(path_in_repo=p,
                                      path_or_fileobj=f"{want}  {Path(target.path).name}\n".encode()))
    if fix and ops:
        c = api.create_commit(repo, ops, repo_type=repo_type,
                              commit_message=f"Fix {len(ops)} stale .sha256 sidecar(s) (now the Hub LFS sha256)")
        print(f"SIDECAR_FIXED {repo} {len(ops)} in {c.oid[:12]}")
        stale = 0
    return stale


def main() -> None:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("repos", nargs="+")
    ap.add_argument("--fix", action="store_true")
    ap.add_argument("--repo-type", default="model")
    a = ap.parse_args()
    api = HfApi()
    sys.exit(1 if sum(check(api, r, a.fix, a.repo_type) for r in a.repos) else 0)


if __name__ == "__main__":
    main()
