#!/usr/bin/env python3
"""bm-926 pass 2 (owner 2026-12-25 "prepare corpus with competitive programming and math, let's see a 2nd pass with
it"): prompt files for a competitive-programming + math tier of the Qwen4-27B on-policy QAD corpus.

Why: run 8 matched IQ2_XXS on direct-answer tasks but fell behind on long reasoning (LCB 41 vs 57, AIME 53 vs 80); the
on-policy check found a per-token deficit on exactly this domain, which the run-8 corpus barely had (cp 31, math 37 rows).

Sources (pinned revisions, all dated before the eval windows):
  cp/codeforces  open-r1/codeforces@fbe3f6e9 train: contest year <= 2022, rating >= 1200, no interactive problems,
                 balanced over rating bins 1200-1599 / 1600-1999 / 2000-2399 / 2400+; 80 % Python, 20 % C++.
  cp/leetcode    newfacade/LeetCodeDataset@215604ae train: estimated_date < 2023-07-01, Medium + Hard, starter code.
  math           AI-MO/NuminaMath-1.5@1b05109f: synthetic False, problem_is_valid Yes, math-word-problem with an answer,
                 sources olympiads / amc_aime / aops_forum / number_theory / inequalities / cn_contest / olympiads_ref /
                 math (MATH train); text mentioning 2024 or 2025 dropped.
Decontamination: LiveCodeBench v6 eval problems are 2024-01..2025-03 (disjoint by date); every math problem sharing a
10-word shingle with MATH-500, AIME 2024 or GSM8K test is dropped (and its count reported).
Record format = the corpus prompt files (id, category, kind, source, body{messages, sampler, max_tokens 24576, thinking}).

  build_cpmath_prompts.py --src DIR --out-dir DIR [--seed 20261225]
"""
import argparse
import glob
import hashlib
import json
import random
import re

import pandas as pd

BODY = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0,
        "chat_template_kwargs": {"enable_thinking": True}, "max_tokens": 24576}
CF_REV, LC_REV, NM_REV = "fbe3f6e9", "215604ae", "1b05109f"
MATH_SOURCES = ("olympiads", "amc_aime", "aops_forum", "number_theory", "inequalities", "cn_contest", "olympiads_ref", "math")


def rec(cat, kind, source, text):
    h = hashlib.sha256((source + "\n" + text).encode()).hexdigest()[:12]
    return {"id": f"{cat}/{h}", "category": cat, "kind": kind, "source": source,
            "body": {"messages": [{"role": "user", "content": text}], **BODY}}


def cf_prompt(r, lang):
    ex = r["examples"]
    exs = "\n\n".join(f"Input:\n```\n{e['input'].rstrip()}\n```\nOutput:\n```\n{e['output'].rstrip()}\n```" for e in (ex if ex is not None else []))
    parts = [f"# {r['title']}", f"Time limit: {r['time_limit']:g} s. Memory limit: {r['memory_limit']:g} MB.", r["description"].strip(),
             "## Input\n" + str(r["input_format"]).strip(), "## Output\n" + str(r["output_format"]).strip()]
    if exs:
        parts.append("## Examples\n" + exs)
    if isinstance(r["note"], str) and r["note"].strip():
        parts.append("## Note\n" + r["note"].strip())
    head = (f"Solve this competitive programming problem in {lang}. Read the input from standard input and write the answer "
            f"to standard output. Give the complete program in one code block.")
    return (head + "\n\n" + "\n\n".join(parts)).replace("$$$", "$")  # Codeforces writes its LaTeX as $$$...$$$


def lc_prompt(r):
    return ("Solve the following problem in Python 3. Complete the `Solution` class below and give the full class in one "
            "code block.\n\n" + r["problem_description"].strip() + "\n\n```python\n" + r["starter_code"].rstrip() + "\n```")


def math_prompt(p):
    return p.strip() + "\n\nPlease reason step by step, and put your final answer within \\boxed{}."


def shingles(t, n=10):
    w = re.findall(r"[a-z0-9]+", t.lower())
    return {" ".join(w[i:i + n]) for i in range(max(0, len(w) - n + 1))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed", type=int, default=20261225)
    ap.add_argument("--cf", default="500,25")
    ap.add_argument("--lc", default="300,15")
    ap.add_argument("--math", default="700,35")
    a = ap.parse_args()
    rng = random.Random(a.seed)
    stats = {"args": vars(a)}

    # codeforces
    cf = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{a.src}/cf/data/train-*.parquet"))])
    cf = cf[(cf.contest_start_year <= 2022) & (cf.rating >= 1200) & (cf.interaction_format.isna())
            & cf.description.notna() & cf.input_format.notna()]
    cf = cf.drop_duplicates("id")
    bins = [(1200, 1599), (1600, 1999), (2000, 2399), (2400, 4000)]
    ntr, nev = map(int, a.cf.split(","))
    cf_tr, cf_ev = [], []
    for lo, hi in bins:
        rows = [r for _, r in cf[(cf.rating >= lo) & (cf.rating <= hi)].iterrows()]
        rng.shuffle(rows)
        k_ev, k_tr = nev // len(bins) + (1 if (lo, hi) == bins[0] else 0), ntr // len(bins)
        cf_ev += rows[:k_ev]
        cf_tr += rows[k_ev:k_ev + k_tr]
    stats["cf_pool"] = int(len(cf))

    def cf_recs(rows):
        out = []
        for r in rows:
            lang = "C++" if rng.random() < 0.2 else "Python 3"
            out.append(rec("cp", "codeforces", f"open-r1/codeforces@{CF_REV}:{r['id']}:rating{int(r['rating'])}", cf_prompt(r, lang)))
        return out

    # leetcode
    lc = [json.loads(line) for line in open(f"{a.src}/lc/LeetCodeDataset-train.jsonl")]
    lc = [r for r in lc if str(r.get("estimated_date", "9999")) < "2023-07-01" and r.get("difficulty") in ("Medium", "Hard")
          and r.get("starter_code")]
    rng.shuffle(lc)
    ntr_l, nev_l = map(int, a.lc.split(","))
    lc_ev, lc_tr = lc[:nev_l], lc[nev_l:nev_l + ntr_l]
    stats["lc_pool"] = len(lc)

    def lc_recs(rows):
        return [rec("cp", "leetcode", f"newfacade/LeetCodeDataset@{LC_REV}:{r['task_id']}:{r['difficulty']}", lc_prompt(r)) for r in rows]

    # math
    nm = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{a.src}/numina/data/*.parquet"))])
    nm = nm[(~nm.synthetic) & (nm.problem_is_valid == "Yes") & (nm.question_type == "math-word-problem")
            & nm.source.isin(MATH_SOURCES) & nm.answer.notna()]
    nm = nm[~nm.answer.astype(str).str.strip().str.lower().isin(["", "proof", "notfound", "none", "nan"])]
    nm = nm[~nm.problem.str.contains(r"202[45]", regex=True)]
    nm = nm[nm.problem.str.len().between(80, 3000)].drop_duplicates("problem")
    bench = set()
    for p in glob.glob("/root/.cache/huggingface/hub/datasets--HuggingFaceH4--MATH-500/snapshots/*/test.jsonl"):
        for line in open(p):
            bench |= shingles(json.loads(line)["problem"])
    for p in glob.glob("/root/.cache/huggingface/hub/datasets--Maxwell-Jia--AIME_2024/snapshots/*/*.parquet"):
        for t in pd.read_parquet(p)["Problem"]:
            bench |= shingles(t)
    for p in glob.glob(f"{a.src}/gsm8k/main/test-*.parquet"):
        for t in pd.read_parquet(p)["question"]:
            bench |= shingles(t)
    stats["bench_shingles"] = len(bench)
    keep = [not (shingles(t) & bench) for t in nm.problem]
    stats["math_contaminated_dropped"] = int(len(keep) - sum(keep))
    nm = nm[keep]
    stats["math_pool"] = int(len(nm))
    stats["math_pool_by_source"] = nm.source.value_counts().to_dict()
    ntr_m, nev_m = map(int, a.math.split(","))
    # spread over sources: equal share per source, capped by its pool, rest filled at random
    per = {s: g.sample(frac=1, random_state=a.seed) for s, g in nm.groupby("source")}
    want = ntr_m + nev_m
    take, share = [], want // len(per)
    for g in per.values():
        take.append(g.iloc[:share])
    rest = pd.concat([g.iloc[share:] for g in per.values()]).sample(frac=1, random_state=a.seed)
    picked = pd.concat(take + [rest.iloc[:max(0, want - sum(len(t) for t in take))]]).sample(frac=1, random_state=a.seed + 1)
    m_ev, m_tr = picked.iloc[:nev_m], picked.iloc[nev_m:want]

    def m_recs(df):
        return [rec("math", r.source, f"AI-MO/NuminaMath-1.5@{NM_REV}:{r.source}:{hashlib.sha256(r.problem.encode()).hexdigest()[:12]}",
                    math_prompt(r.problem)) for r in df.itertuples()]

    parts = {"cp_train": cf_recs(cf_tr) + lc_recs(lc_tr), "cp_eval": cf_recs(cf_ev) + lc_recs(lc_ev),
             "math_train": m_recs(m_tr), "math_eval": m_recs(m_ev)}
    ids = set()
    for name, rows in parts.items():
        rng.shuffle(rows)
        assert not ids & {r["id"] for r in rows}, f"{name}: id overlap"
        ids |= {r["id"] for r in rows}
        with open(f"{a.out_dir}/prompts.{name}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        stats[name] = {"rows": len(rows), "by_kind": {k: sum(r["kind"] == k for r in rows) for k in sorted({r["kind"] for r in rows})}}
    json.dump(stats, open(f"{a.out_dir}/prompts.cpmath.stats.json", "w"), indent=1, default=str)
    print(json.dumps({k: v for k, v in stats.items() if k != "args"}, indent=1, default=str))


if __name__ == "__main__":
    main()
