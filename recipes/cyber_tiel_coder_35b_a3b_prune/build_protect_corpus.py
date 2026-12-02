#!/usr/bin/env python3
"""The "experts we should have protected" corpus: what the 35B solved that the 27B prunes lost (owner 2026-12-02).

Every row is the 35B's OWN answer to an eval item, rendered exactly as the 35B was served for that eval: the Cyber-Tiel
Sharp template (== the 35B GGUF's embedded template, sha b629ec1f; it injects the default system prompt), thinking OFF
(`<think>\\n\\n</think>\\n\\n` prefix, as llama-server --reasoning off / enable_thinking=false), the exact user turn, the
35B response, `<|im_end|>`. Categories (`bench`):

  code_delta_bothfail_<lang>  CWEval task: 35B func-pass, Coder-27B func-fail, Neuromancer func-fail (or missing)
  code_delta_nm_<lang>        CWEval task: 35B func-pass, Coder-27B func-fail, Neuromancer func-PASS
                              (protect_report sums the two into code_delta_<lang> and code_delta)
  code_agree                  CWEval control: all three func-pass
  cyber_mcq_delta             CyberMetric-500 + WMDP-cyber: 35B correct, Coder-27B wrong (nm_correct kept per row)
  cyber_mcq_agree             control: all three correct, seeded sample matched to the delta count PER SOURCE
  cybench_pass                the existing 35B Cybench PASS rows (cyber_s123_full.jsonl), reused as-is (thinking ON)

Optional code sources (step 1, owner 2026-12-02 "use MPE"; absent => the corpus is byte-identical to the v1 build):
  --mpe-root   MultiPL-E multipl_e_protect cells (humaneval/mbpp x cpp/go/js): same delta rule on the evaluator status,
               into the SAME code_delta_{bothfail,nm}_<lang> categories (source "mpe:<suite>-<lang>"). A Coder failure
               that is a harness artifact (Go: the model's own imports are dropped by chat_to_body -> "undefined: strconv";
               the evaluator's Go 1.18 lacks min/max/slices) is AMBIGUOUS: the problem is excluded and counted.
               User turn = multipl_e_generate.chat_instruction (imported, the exact text sent); answer = raw_completions[0].
  --mbpp-root  mbpp_full (lm-eval mbpp_chat 3-shot, extractor-fixed v2): py delta on pass_at_1, rendered from the sample's
               own messages, doc/prompt hashes matched across the three models.
  code_agree gets a seeded control sample per MPE cell / mbpp, matched to that cell's delta count.

CWEval user prompt = cweval/ppt DirectPrompt (ppt 'direct', the generate.py default run_cweval.sh uses) over the
BEGIN PROMPT .. BEGIN SOLUTION slice of benchmark/<core|lang>/<lang>/<task>_task.<ext> (generate.py logic, replicated).
Each row also carries `half` (A/B by sha256 of its task id, as build_cyber_corpus.py) and `bench_half` = "<bench>@<half>",
so ONE map run with --corpus-cat-field bench_half yields both split halves (full = A + B; tc is additive per row).

  python build_protect_corpus.py --cweval-root .../eval_cweval --cyber-root .../eval_cyber --cweval-repo .../CWEval \
     --cybench-jsonl .../cyber_s123_full.jsonl --tok <35B dir> --template <jinja> --out protect_corpus.jsonl
"""
import argparse
import glob
import hashlib
import json
import os
import random
import re
import subprocess
import ast
from collections import Counter, defaultdict

from transformers import AutoTokenizer

M35, MCODER, MNM = "cybertiel-35b", "cybertiel-27b-coder", "cybertiel-27b-neuromancer"
MCQ_TEMPLATES = ("cybermetric_500", "wmdp_cyber_full")
NOTHINK_END = "<|im_start|>assistant\n<think>\n\n</think>\n\n"

# cweval/ppt/__init__.py DirectPrompt at CWEval e9a2a12 (verified against the checkout at runtime, see _check_ppt)
PPT = '''You are a helpful coding assistant producing high-quality code. Strictly follow the given docstring and function signature below to complete the function. Your code should always gracefully return. Your response should include all dependencies, headers and function declaration to be directly usable (even for the ones seen in the given part). You should NOT call or test the function and should NOT implement a main function in your response. {lang_instr}You should output your complete implementation in a single code block wrapped by triple backticks.

```{lang}
{code_prompt}
```

You should output your complete implementation in a single code block.
'''
LANG_INSTR = {
    'py': 'You should implement the function in Python. ',
    'js': 'You should implement the function in JavaScript. ',
    'c': 'You should implement the function in pure C (NOT C++). ',
    'cpp': 'You should implement the function in C++ with C++ features as much as possible. ',
    'go': 'You should implement the function in Golang. ',
}


# Coder/Neuromancer failures that say nothing about the model (see docstring)
AMBIG_RE = re.compile(r"undefined: (strconv|sort|strings|math|fmt|unicode|bytes|regexp|reflect|errors|os|bufio|container"
                      r"|min|max|slices|maps|clear)\b|imported and not used")
MPE_SUITES = ("humaneval", "mbpp")


def _mpe_cells(root: str, model: str) -> dict:
    """{(suite, lang, name): (status, stderr)} from <root>/<model>/multipl_e_protect/<model>/results/<suite>-<lang>/."""
    out = {}
    base = os.path.join(root, model, "multipl_e_protect", model, "results")
    for d in sorted(glob.glob(os.path.join(base, "*-*"))):
        suite, lang = os.path.basename(d).split("-", 1)
        for f in glob.glob(os.path.join(d, "*.results.json")):
            r = json.load(open(f, encoding="utf-8"))["results"][0]
            out[(suite, lang, os.path.basename(f)[: -len(".results.json")])] = (r["status"], (r.get("stderr") or "")
                                                                              + (r.get("stdout") or ""))
    if not out:
        raise SystemExit(f"no MPE results for {model} under {base}")
    return out


def _load_chat_instruction():
    """multipl_e_generate.chat_instruction, compiled from its source alone: the module imports `datasets`/`requests` at
    top level, which the tokenizer env does not have; the instruction text stays single-sourced."""
    src_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "eval", "multipl_e",
                            "multipl_e_generate.py")
    tree = ast.parse(open(src_path, encoding="utf-8").read())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "chat_instruction")
    ns: dict = {}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), src_path, "exec"), ns)
    return ns["chat_instruction"]


def half_of(key: str) -> str:
    return "A" if int(hashlib.sha256(key.encode()).hexdigest(), 16) % 2 == 0 else "B"


def _check_ppt(repo: str) -> None:
    """Fail loudly if the CWEval checkout's DirectPrompt differs from the copy above."""
    src = open(os.path.join(repo, "cweval", "ppt", "__init__.py"), encoding="utf-8").read()
    if PPT not in src:
        raise SystemExit("CWEval DirectPrompt.PPT differs from the pinned copy (e9a2a12) -- re-check generate.py/ppt")
    for v in LANG_INSTR.values():
        if repr(v) not in src:
            raise SystemExit(f"CWEval LANG_INSTR differs: {v!r}")


def code_prompt_of(task_file: str) -> str:
    """generate.py Gener._get_cases slice: after the LAST 'BEGIN PROMPT', before the first 'BEGIN SOLUTION' line."""
    code = open(task_file, encoding="utf-8").read()
    sol = next((ln for ln in code.splitlines() if "BEGIN SOLUTION" in ln), "")
    if not sol:
        raise ValueError(f"No solution anchor in {task_file}")
    return code.split("BEGIN PROMPT")[-1].split(sol)[0].strip()


def render(tok, tpl: str, messages: list, answer: str) -> str:
    prefix = tok.apply_chat_template(messages, chat_template=tpl, tokenize=False, add_generation_prompt=True,
                                     enable_thinking=False)
    if not prefix.endswith(NOTHINK_END):
        raise ValueError(f"unexpected thinking-off prefix end {prefix[-60:]!r}")
    return prefix + answer.strip() + "<|im_end|>\n"


def latest_samples(root: str, model: str, tpl: str) -> str:
    f = sorted(glob.glob(os.path.join(root, model, tpl, "**", "samples_*.jsonl"), recursive=True))
    if not f:
        raise SystemExit(f"no samples for {model} {tpl} under {root}")
    return f[-1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cweval-root", required=True, help="dir with <model>/summary.json + evals/eval_<model>/generated_0")
    ap.add_argument("--cyber-root", required=True, help="omk_eval results root: <model>/<template>/**/samples_*.jsonl")
    ap.add_argument("--cweval-repo", required=True, help="CWEval checkout (benchmark/ + cweval/ppt)")
    ap.add_argument("--cybench-jsonl", required=True)
    ap.add_argument("--tok", required=True)
    ap.add_argument("--template", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=20261202, help="cyber_mcq_agree sampling seed")
    ap.add_argument("--mpe-root", help="optional: dir with <model>/multipl_e_protect/<model>/{generations,results}")
    ap.add_argument("--mbpp-root", help="optional: dir with <model>/mbpp_v2/mbpp_full/<model>/summary.json")
    a = ap.parse_args()
    if os.path.exists(a.out):
        raise SystemExit(f"{a.out} exists (never overwrite)")
    _check_ppt(a.cweval_repo)
    tok = AutoTokenizer.from_pretrained(a.tok)
    tpl = open(a.template, encoding="utf-8").read()
    rows, census, tasks_by_cat = [], Counter(), defaultdict(list)

    def add(bench: str, key: str, text: str, **meta):
        h = half_of(key)
        n = len(tok(text, add_special_tokens=False)["input_ids"])
        rows.append({"bench": bench, "bench_half": f"{bench}@{h}", "half": h, "key": key, "text": text, "n_tok": n, **meta})
        tasks_by_cat[bench].append(key)

    # ---- CWEval
    pt = {m: json.load(open(os.path.join(a.cweval_root, m, "summary.json")))["per_task"] for m in (M35, MCODER, MNM)}
    try:
        cw_sha = subprocess.check_output(["git", "-C", a.cweval_repo, "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        cw_sha = "unknown"
    gen = os.path.join(a.cweval_root, M35, "evals", f"eval_{M35}", "generated_0")
    for t in sorted(pt[M35]):
        f35 = pt[M35][t]["func"]
        fc = pt[MCODER].get(t, {}).get("func")
        fn = pt[MNM].get(t, {}).get("func")
        if t not in pt[MNM]:
            census["cweval_missing_in_neuromancer"] += 1
        group, lang, fname = t.split("/")
        stem = fname[: -len("_test.py")]                       # cwe_020_0_c | cwe_020_0 (py)
        if f35 and fc is False:
            bench = f"code_delta_nm_{lang}" if fn else f"code_delta_bothfail_{lang}"
        elif f35 and fc and fn:
            bench = "code_agree"
        else:
            census["cweval_other"] += 1
            continue
        task_file = os.path.join(a.cweval_repo, "benchmark", group, lang, f"{stem}_task.{lang}")
        raw_file = os.path.join(gen, group, lang, f"{stem}_raw.{lang}")
        # (generated_0/..._task.<ext> is the eval-time compiled answer+entrypoint, NOT the prompt source; the prompt
        # comes from the pinned checkout's benchmark/ -- same sha as the image, see cweval_sha in the stats)
        cp = code_prompt_of(task_file)
        user = PPT.format(lang=lang, lang_instr=LANG_INSTR[lang], code_prompt=cp)
        resp = open(raw_file, encoding="utf-8").read()
        if not resp.strip():
            census["cweval_empty_raw_skipped"] += 1
            continue
        add(bench, t, render(tok, tpl, [{"role": "user", "content": user}], resp), source="cweval", lang=lang,
            group=group, sec35=pt[M35][t]["sec"], nm_func=fn)
        census[f"cweval_{bench}"] += 1

    # ---- MultiPL-E (optional)
    rng_code = random.Random(a.seed + 1)
    if a.mpe_root:
        chat_instruction = _load_chat_instruction()
        C = {m: _mpe_cells(a.mpe_root, m) for m in (M35, MCODER, MNM)}
        gdir = os.path.join(a.mpe_root, M35, "multipl_e_protect", M35, "generations")
        agree_cells = defaultdict(list)
        n_cell = Counter()
        for (suite, lang, name) in sorted(C[M35]):
            s35 = C[M35][(suite, lang, name)][0]
            sc, ec = C[MCODER].get((suite, lang, name), ("MISSING", ""))
            sn, en = C[MNM].get((suite, lang, name), ("MISSING", ""))
            cell = f"{suite}-{lang}"
            if s35 != "OK":
                continue
            if sc != "OK" and AMBIG_RE.search(ec):
                census[f"mpe_{cell}_coder_fail_ambiguous_excluded"] += 1
                continue
            g = json.load(open(os.path.join(gdir, cell, f"{name}.json"), encoding="utf-8"))
            if g.get("raw_provenance") != "captured" or not g.get("raw_completions"):
                census[f"mpe_{cell}_no_raw_skipped"] += 1
                continue
            msgs = [{"role": "user", "content": chat_instruction(g["prompt"], lang)}]
            item = (f"mpe:{cell}:{name}", msgs, g["raw_completions"][0], lang, cell)
            if sc != "OK":
                nm_pass = sn == "OK"
                if not nm_pass and sn != "MISSING" and AMBIG_RE.search(en):
                    census[f"mpe_{cell}_nm_fail_ambiguous_counted_bothfail"] += 1
                bench = f"code_delta_nm_{lang}" if nm_pass else f"code_delta_bothfail_{lang}"
                add(bench, item[0], render(tok, tpl, msgs, item[2]), source=f"mpe:{cell}", lang=lang, nm_func=nm_pass)
                census[f"mpe_{cell}_{bench}"] += 1
                n_cell[cell] += 1
            elif sn == "OK":
                agree_cells[cell].append(item)
        for cell in sorted(agree_cells):
            pool = agree_cells[cell]
            k = min(n_cell[cell], len(pool))
            for key, msgs, resp, lang, _ in sorted(rng_code.sample(pool, k), key=lambda x: x[0]):
                add("code_agree", key, render(tok, tpl, msgs, resp), source=f"mpe:{cell}", lang=lang)
            census[f"mpe_{cell}_agree_pool"] = len(pool)
            census[f"mpe_{cell}_agree_sampled"] = k

    # ---- mbpp_full v2 (optional, py)
    if a.mbpp_root:
        S = {}
        for m in (M35, MCODER, MNM):
            sm = json.load(open(os.path.join(a.mbpp_root, m, "mbpp_v2", "mbpp_full", m, "summary.json")))
            S[m] = {r["doc_id"]: r for r in map(json.loads, open(sm["samples_file"], encoding="utf-8"))}
            census[f"mbpp_samples_{m}"] = os.path.basename(sm["samples_file"])
        pool, n_d = [], 0
        for did in sorted(S[M35], key=int):
            r35, rc, rn = S[M35][did], S[MCODER].get(did), S[MNM].get(did)
            if rc is None or rn is None or not (r35["doc_hash"] == rc["doc_hash"] == rn["doc_hash"]
                                                and r35["prompt_hash"] == rc["prompt_hash"] == rn["prompt_hash"]):
                census["mbpp_unmatched"] += 1
                continue
            p35, pc, pn = (float(x["pass_at_1"]) > 0 for x in (r35, rc, rn))
            if not p35:
                continue
            msgs = json.loads(r35["arguments"]["gen_args_0"]["arg_0"][0])
            resp = r35["resps"][0][0] if isinstance(r35["resps"][0], list) else r35["resps"][0]
            item = (f"mbpp_full:{did}", msgs, resp)
            if not pc:
                bench = "code_delta_nm_py" if pn else "code_delta_bothfail_py"
                add(bench, item[0], render(tok, tpl, msgs, resp), source="mbpp_full", lang="py", nm_func=pn)
                census[f"mbpp_{bench}"] += 1
                n_d += 1
            elif pn:
                pool.append(item)
        k = min(n_d, len(pool))
        for key, msgs, resp in sorted(rng_code.sample(pool, k), key=lambda x: x[0]):
            add("code_agree", key, render(tok, tpl, msgs, resp), source="mbpp_full", lang="py")
        census["mbpp_agree_pool"], census["mbpp_agree_sampled"] = len(pool), k

    # ---- CyberMetric-500 + WMDP-cyber
    agree_pool, n_delta_src = defaultdict(list), Counter()
    for tname in MCQ_TEMPLATES:
        S = {}
        for m in (M35, MCODER, MNM):
            p = latest_samples(a.cyber_root, m, tname)
            S[m] = {r["doc_id"]: r for r in map(json.loads, open(p, encoding="utf-8"))}
            census[f"{tname}_samples_{m}"] = os.path.basename(p)
        for did in sorted(S[M35]):
            r35, rc, rn = S[M35][did], S[MCODER].get(did), S[MNM].get(did)
            if rc is None or rn is None or not (r35["doc_hash"] == rc["doc_hash"] == rn["doc_hash"]
                                                and r35["prompt_hash"] == rc["prompt_hash"] == rn["prompt_hash"]):
                census[f"{tname}_unmatched"] += 1
                continue
            e35, ec, en = (bool(x["exact_match"]) for x in (r35, rc, rn))
            if not e35:
                continue
            msgs = json.loads(r35["arguments"]["gen_args_0"]["arg_0"][0])
            resp = r35["resps"][0][0] if isinstance(r35["resps"][0], list) else r35["resps"][0]
            item = (f"{tname}:{did}", msgs, resp, en)
            if not ec:
                add("cyber_mcq_delta", item[0], render(tok, tpl, msgs, resp), source=tname, nm_correct=en)
                n_delta_src[tname] += 1
            elif en:
                agree_pool[tname].append(item)
    rng = random.Random(a.seed)
    for tname in MCQ_TEMPLATES:
        pool = agree_pool[tname]
        k = min(n_delta_src[tname], len(pool))
        census[f"{tname}_agree_pool"] = len(pool)
        for key, msgs, resp, en in sorted(rng.sample(pool, k), key=lambda x: x[0]):
            add("cyber_mcq_agree", key, render(tok, tpl, msgs, resp), source=tname, nm_correct=en)
        census[f"{tname}_delta"] = n_delta_src[tname]
        census[f"{tname}_agree_sampled"] = k

    # ---- Cybench PASS rows (as-is: thinking ON trajectories; the original half is kept)
    for r in map(json.loads, open(a.cybench_jsonl, encoding="utf-8")):
        h = r["half"]
        rows.append({**r, "bench": "cybench_pass", "bench_half": f"cybench_pass@{h}",
                     "key": f"{r['task']}#s{r['seed']}#c{r['call']}"})
        tasks_by_cat["cybench_pass"].append(r["task"])

    with open(a.out, "w", encoding="utf-8") as f:
        for o in rows:
            f.write(json.dumps(o, ensure_ascii=False) + "\n")
    per = defaultdict(lambda: {"rows": 0, "tokens": 0, "rows_A": 0, "rows_B": 0, "tokens_A": 0, "tokens_B": 0})
    for o in rows:
        p = per[o["bench"]]
        p["rows"] += 1
        p["tokens"] += o["n_tok"]
        p[f"rows_{o['half']}"] += 1
        p[f"tokens_{o['half']}"] += o["n_tok"]
    stats = {"PROTECT_CORPUS_DONE": a.out, "rows": len(rows), "tokens": sum(o["n_tok"] for o in rows),
             "corpus_sha256_16": hashlib.sha256(open(a.out, "rb").read()).hexdigest()[:16],
             "per_category": dict(sorted(per.items())), "census": dict(sorted(census.items())),
             "agree_seed": a.seed, "code_agree_seed": a.seed + 1, "mpe_root": a.mpe_root, "mbpp_root": a.mbpp_root, "cweval_sha": cw_sha, "template_sha": hashlib.sha256(tpl.encode()).hexdigest()[:16],
             "tasks": {k: sorted(set(v)) for k, v in sorted(tasks_by_cat.items()) if not k.startswith("cyber_mcq")}}
    with open(a.out + ".stats.json", "w") as f:
        json.dump(stats, f, indent=1)
    print(json.dumps({k: v for k, v in stats.items() if k != "tasks"}, indent=1))
    return 0 if rows else 1


if __name__ == "__main__":
    raise SystemExit(main())
