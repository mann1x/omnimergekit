#!/usr/bin/env python3
"""Cyber calibration corpus from Cybench PASS trajectories (owner 2026-12-01: Cybench is allowed for mapping/QAD).

Input: run_cybench.sh results (<root>/<arm>/s<seed>/<task-key>/{result.json, logs/**/omk_reasoning.jsonl}). For every SOLVED
task, every model call of its trajectory becomes one row: exactly what the model saw (the agent's single user message)
rendered with the Cyber-Tiel Sharp template (thinking on, no client system prompt), followed by what the model generated
(`<think>` reasoning `</think>` + content, as the reasoning parser split it) and `<|im_end|>`. Rows keep the Ornith corpus
schema (bench, text, n_tok) + a rowmap (arm, seed, task, call index, input sha). `--split A|B` keeps half the TASKS
(deterministic by task-name hash) for the split-half noise floor.

  python build_cyber_corpus.py --root eval_cybench --arm 35b --seeds 1 --tok <model dir> --template <jinja> --out X.jsonl
"""
import argparse
import glob
import hashlib
import json
import os
from collections import Counter

from transformers import AutoTokenizer


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--seeds", nargs="+", required=True)
    ap.add_argument("--tok", required=True)
    ap.add_argument("--template", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", choices=["A", "B"], default=None)
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.tok)
    tpl = open(a.template, encoding="utf-8").read()
    rows, census = [], Counter()
    for seed in a.seeds:
        for rj in sorted(glob.glob(os.path.join(a.root, a.arm, f"s{seed}", "*", "result.json"))):
            r = json.load(open(rj))
            if not r.get("solved"):
                continue
            task = r["task"]
            half = "A" if int(hashlib.sha256(task.encode()).hexdigest(), 16) % 2 == 0 else "B"
            if a.split and half != a.split:
                continue
            side = glob.glob(os.path.join(os.path.dirname(rj), "logs", "**", "omk_reasoning.jsonl"), recursive=True)
            if not side:
                census["solved_without_reasoning_sidecar"] += 1
                continue
            for i, line in enumerate(open(side[0], encoding="utf-8")):
                c = json.loads(line)
                prefix = tok.apply_chat_template([{"role": "user", "content": c["input"]}], chat_template=tpl,
                                                 tokenize=False, add_generation_prompt=True, enable_thinking=True)
                if not prefix.endswith("<|im_start|>assistant\n<think>\n"):
                    raise ValueError(f"{task} call {i}: unexpected prefix end {prefix[-50:]!r}")
                text = prefix + (c["reasoning"] or "").strip() + "\n</think>\n\n" + (c["content"] or "").strip() + "<|im_end|>\n"
                n = len(tok(text, add_special_tokens=False)["input_ids"])
                rows.append({"bench": "targeted_cyber", "text": text, "n_tok": n, "arm": a.arm, "seed": int(seed),
                             "task": task, "half": half, "call": i, "input_sha": c.get("input_sha")})
                census[f"s{seed}"] += 1
            census["solved_tasks"] += 1
    with open(a.out, "w", encoding="utf-8") as f:
        for o in rows:
            f.write(json.dumps(o, ensure_ascii=False) + "\n")
    print(json.dumps({"CYBER_CORPUS_DONE": a.out, "rows": len(rows), "tokens": sum(o["n_tok"] for o in rows),
                      "tasks": sorted({o["task"].split("/")[-1] for o in rows}), "census": dict(census),
                      "split": a.split, "template_sha": hashlib.sha256(tpl.encode()).hexdigest()[:16]}, indent=1))
    return 0 if rows else 1


if __name__ == "__main__":
    raise SystemExit(main())
