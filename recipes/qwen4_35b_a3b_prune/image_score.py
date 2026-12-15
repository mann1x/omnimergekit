#!/usr/bin/env python3
"""Held-out image answers vs the dataset references: the vision check run before and after the prune.

Lenient by design (the prompts ask free-form questions, the model answers in sentences): a row counts when a
reference is FOUND IN the answer -- as whole words after lower-casing and dropping punctuation, or, for a numeric
reference, when a number in the answer is within 5 % of it (the ChartQA relaxed rule). Kinds without a short
reference (photo captions, UI descriptions, page HTML) are listed and not scored; they are compared by the
held-out NLL that qwen4_expert_map.py reports. Use the same script on both models; never compare its numbers with
published benchmark scores.

  python3 image_score.py --cap CAPTURE_DIR --rowmap ROWMAP.jsonl [--split eval] [-o scores.json]
"""
import argparse
import ast
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

SCORED = ("chart", "document", "scene_text")


def norm(s: str) -> str:
    """Lower-case words and digits, single spaces."""
    return " ".join(re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", s.lower()))


def numbers(s: str) -> list[float]:
    """Numbers in a text (thousands separators dropped)."""
    return [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", s.replace(",", ""))]


def found(refs: list[str], answer: str) -> bool:
    """True when a reference is in the answer (whole words, or a number within 5 %)."""
    na = f" {norm(answer)} "
    nums = numbers(answer)
    for r in refs:
        nr = norm(str(r))
        if nr and f" {nr} " in na:
            return True
        if re.fullmatch(r"\s*-?\d[\d,]*(?:\.\d+)?\s*%?\s*", str(r)):
            ref = numbers(str(r))[0]
            if any(abs(x - ref) <= 0.05 * abs(ref) for x in nums):
                return True
    return False


def main(argv=None) -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cap", required=True)
    ap.add_argument("--rowmap", required=True)
    ap.add_argument("--split", default="eval")
    ap.add_argument("-o", "--output")
    a = ap.parse_args(argv)
    by = defaultdict(lambda: {"rows": 0, "answered": 0, "found": 0, "answer_chars": 0, "misses": []})
    for ln in open(a.rowmap):
        r = json.loads(ln)
        if r.get("split") != a.split:
            continue
        k = by[r["kind"]]
        k["rows"] += 1
        f = Path(a.cap) / f"{r['id']}.response.json"
        if not f.is_file():
            continue
        rec = json.loads(f.read_text())
        if rec.get("status") != 200 or not rec.get("body"):
            continue
        ans = json.loads(rec["body"])["choices"][0]["message"].get("content") or ""
        k["answered"] += 1
        k["answer_chars"] += len(ans)
        if r["kind"] in SCORED:
            refs = r["answer"]
            if isinstance(refs, str):
                try:
                    refs = ast.literal_eval(refs)
                except (ValueError, SyntaxError):
                    pass
            refs = refs if isinstance(refs, list) else [refs]
            if found([str(x) for x in refs], ans):
                k["found"] += 1
            else:
                k["misses"].append({"id": r["id"], "refs": [str(x) for x in refs][:3], "answer": ans[:200]})
    out = {}
    for kind, k in sorted(by.items()):
        scored = kind in SCORED
        out[kind] = {"rows": k["rows"], "answered": k["answered"], "scored": scored,
                     "found": k["found"] if scored else None,
                     "mean_answer_chars": round(k["answer_chars"] / max(1, k["answered"])),
                     "misses": k["misses"] if scored else None}
        print("IMG_SCORE", kind, f"{k['answered']}/{k['rows']} answered",
              f"reference found {k['found']}/{k['answered']}" if scored else "not scored (no short reference)")
    tot = [sum(v[x] for v in out.values() if v["scored"]) for x in ("found", "answered")]
    print("IMG_SCORE_TOTAL", f"{tot[0]}/{tot[1]} on the scored kinds")
    if a.output:
        Path(a.output).write_text(json.dumps({"cap": a.cap, "split": a.split, "kinds": out,
                                              "found": tot[0], "scored_rows": tot[1]}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
