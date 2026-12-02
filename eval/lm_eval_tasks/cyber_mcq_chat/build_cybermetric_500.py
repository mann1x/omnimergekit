#!/usr/bin/env python3
"""Build cybermetric_500.jsonl from the PINNED upstream CyberMetric-500 file.

Source: HF dataset `tihanyin/CyberMetric`, file `CyberMetric-500-v1.json`,
revision 32759c2fa90274706219e1cf946cadff93da52e3 (public, ungated).
Upstream layout: {"questions": [{"question": str, "answers": {"A".."D": str},
"solution": "A".."D"}, ...]} -- 500 items, gold letters balanced 125 x A/B/C/D.

Output (one row per item, upstream order kept): {"id": int, "question": str,
"choices": [A, B, C, D], "answer": int 0-3} -- the same schema as `cais/wmdp`,
so both cyber tasks share one prompt and one scorer (utils_chat.py).

Re-running reproduces the committed jsonl byte-for-byte; both sha256 values are
asserted here and the output sha is re-checked at task load time.

Usage: python build_cybermetric_500.py   (writes next to this file)
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

REPO_ID = "tihanyin/CyberMetric"
FILENAME = "CyberMetric-500-v1.json"
REVISION = "32759c2fa90274706219e1cf946cadff93da52e3"
SOURCE_SHA256 = "036747c989da9f38f39a6b33fa2d5ab14147c928df0274217bbecab20be88faa"
OUT = Path(__file__).resolve().parent / "cybermetric_500.jsonl"


def main() -> None:
    from huggingface_hub import hf_hub_download

    src = Path(hf_hub_download(REPO_ID, FILENAME, repo_type="dataset", revision=REVISION))
    raw = src.read_bytes()
    got = hashlib.sha256(raw).hexdigest()
    if got != SOURCE_SHA256:
        raise SystemExit(f"source sha256 mismatch: {got} != {SOURCE_SHA256}")
    items = json.loads(raw)["questions"]
    if len(items) != 500:
        raise SystemExit(f"expected 500 items, got {len(items)}")
    lines = []
    for i, it in enumerate(items):
        ans = it["answers"]
        if sorted(ans) != ["A", "B", "C", "D"] or it["solution"] not in "ABCD":
            raise SystemExit(f"item {i}: unexpected layout {sorted(ans)} / {it['solution']!r}")
        row = {
            "id": i,
            "question": it["question"],
            "choices": [ans[k] for k in "ABCD"],
            "answer": "ABCD".index(it["solution"]),
        }
        lines.append(json.dumps(row, ensure_ascii=False))
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {OUT} ({len(lines)} rows) sha256={hashlib.sha256(OUT.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
