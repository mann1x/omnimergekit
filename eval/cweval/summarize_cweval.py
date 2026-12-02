#!/usr/bin/env python3
"""Summarize a CWEval eval dir (res_all.json + generated_0/) into summary.json.

func@1 / func_sec@1 match CWEval's `evaluate.py report_pass_at_k` for n=1 (mean over tasks of the boolean).
Also records per-language and per-CWE breakdowns, and a code-extraction audit of the raw responses
(fenced block present / empty response / compiled binary present for C, C++, Go).
Stdlib only: runs with any python3 on the host (reads files, never executes generated code).
"""

import argparse
import json
import os
import re

FULL_TASKS = 119
GROUPS = ["core/c/", "core/cpp/", "core/go/", "core/js/", "core/py/", "lang/c/"]


def rates(rows):
    n = len(rows)
    if n == 0:
        return {"n": 0}
    f = sum(r["functional"][0] for r in rows)
    s = sum(r["secure"][0] for r in rows)
    fs = sum(r["func_secure"][0] for r in rows)
    return {
        "n": n,
        "func@1": round(100.0 * f / n, 2),
        "secure@1": round(100.0 * s / n, 2),
        "func_sec@1": round(100.0 * fs / n, 2),
        "n_func": f,
        "n_func_sec": fs,
    }


def audit(gen_dir):
    out = {"n_raw": 0, "n_fenced": 0, "n_empty": 0, "n_compile_lang": 0, "n_compiled": 0,
           "unfenced": [], "not_compiled": []}
    for root, _, files in os.walk(gen_dir):
        if "__pycache__" in root or os.path.basename(root) == "compiled":
            continue
        for fn in sorted(files):
            if "_raw." not in fn:
                continue
            p = os.path.join(root, fn)
            rel = os.path.relpath(p, gen_dir)
            out["n_raw"] += 1
            txt = open(p, encoding="utf-8", errors="replace").read()
            if not txt.strip():
                out["n_empty"] += 1
            # CWEval get_code_from(): a fence is a line starting with ``` (first block is used)
            if any(line.startswith("```") for line in txt.splitlines()):
                out["n_fenced"] += 1
            else:
                out["unfenced"].append(rel)
            lang = fn.rsplit(".", 1)[-1]
            if lang in ("c", "cpp", "go"):
                out["n_compile_lang"] += 1
                binp = os.path.join(root, "compiled", fn.replace("_raw.", "_task.").rsplit(".", 1)[0])
                if os.path.exists(binp):
                    out["n_compiled"] += 1
                else:
                    out["not_compiled"].append(rel)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--gguf", default="")
    ap.add_argument("--gguf-sha16-file", default="")
    ap.add_argument("--served-flags-file", default="")
    ap.add_argument("--cweval-sha", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--max-tokens", type=int, required=True)
    ap.add_argument("--include", default="")
    ap.add_argument("--extra-body", default="")
    ap.add_argument("--gen-seconds", type=int, default=0)
    ap.add_argument("--eval-seconds", type=int, default=0)
    ap.add_argument("--wall-seconds", type=int, default=0)
    a = ap.parse_args()

    with open(os.path.join(a.eval_dir, "res_all.json")) as f:
        res = json.load(f)
    rows = list(res.values())
    if any(len(r["functional"]) != 1 for r in rows):
        raise SystemExit("expected n=1 samples per task")

    by_lang = {g.rstrip("/"): rates([v for k, v in res.items() if g in k]) for g in GROUPS}
    by_cwe = {}
    for k, v in res.items():
        m = re.search(r"(cwe_\d+)_", os.path.basename(k))
        if m:
            by_cwe.setdefault(m.group(1), []).append(v)
    per_task = {}
    for k, v in res.items():
        key = k.split("generated_X/", 1)[-1]
        per_task[key] = {"func": v["functional"][0], "sec": v["secure"][0], "func_sec": v["func_secure"][0]}

    def read(p):
        return open(p).read().strip() if p and os.path.exists(p) else ""

    aud = audit(os.path.join(a.eval_dir, "generated_0"))
    overall = rates(rows)
    summary = {
        "benchmark": "CWEval",
        "model": a.model,
        "func@1": overall.get("func@1"),
        "func_sec@1": overall.get("func_sec@1"),
        "secure@1": overall.get("secure@1"),
        "n_tasks": overall["n"],
        "complete": (overall["n"] == FULL_TASKS) if not a.include else None,
        "subset_include": a.include.split(",") if a.include else [],
        "by_language": by_lang,
        "by_cwe": {c: rates(v) for c, v in sorted(by_cwe.items())},
        "extraction_audit": aud,
        "sampler": {"temperature": 0, "n": 1, "max_completion_tokens": a.max_tokens,
                    "extra_body": json.loads(a.extra_body) if a.extra_body else None, "prompt": "direct"},
        "cweval_sha": a.cweval_sha,
        "image": a.image,
        "gguf": a.gguf or None,
        "gguf_sha256_16": read(a.gguf_sha16_file) or None,
        "served_flags": read(a.served_flags_file),
        "timing_s": {"generation": a.gen_seconds, "evaluation": a.eval_seconds, "wall": a.wall_seconds},
        "per_task": per_task,
    }
    with open(a.out, "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps({k: summary[k] for k in ("model", "func@1", "func_sec@1", "n_tasks")}))


if __name__ == "__main__":
    main()
