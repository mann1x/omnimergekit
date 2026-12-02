#!/usr/bin/env python3
"""Answer-only code calibration corpus for the re-weighted drop map (owner 2026-12-02, option 1).

Every row = one of the 35B's own PASSING code answers, rendered exactly as served (Sharp template b629ec1f, thinking off;
same render as build_protect_corpus.py). Map it with expert_neuron_analysis_v5 --corpus-score-after '<|im_start|>assistant\\n'
so only the answer tokens count. Categories `ans_code_<lang>` (c, cpp, go, js, py); `half` A/B by sha256 of the problem key
(build_protect_corpus.half_of), `bench_half` = "<bench>@<half>". Sources: MultiPL-E multipl_e_protect generations whose
evaluator status is OK, mbpp_full v2 samples with pass_at_1 > 0, CWEval tasks with func-pass.

  python build_code_answer_corpus.py --mpe-root .../eval_mpe --mbpp-root .../eval_mpe --cweval-root .../eval_cweval \\
     --cweval-repo .../CWEval --model cybertiel-35b --tok <35B dir> --template <jinja> --out code_answers.jsonl
"""
import argparse
import hashlib
import json
import os
from collections import Counter, defaultdict

from transformers import AutoTokenizer

from build_protect_corpus import LANG_INSTR, PPT, _check_ppt, _load_chat_instruction, _mpe_cells, code_prompt_of, half_of, render


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mpe-root", required=True)
    ap.add_argument("--mbpp-root", required=True)
    ap.add_argument("--cweval-root", required=True)
    ap.add_argument("--cweval-repo", required=True)
    ap.add_argument("--model", default="cybertiel-35b")
    ap.add_argument("--tok", required=True)
    ap.add_argument("--template", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if os.path.exists(a.out):
        raise SystemExit(f"{a.out} exists (never overwrite)")
    _check_ppt(a.cweval_repo)
    tok = AutoTokenizer.from_pretrained(a.tok)
    tpl = open(a.template, encoding="utf-8").read()
    chat_instruction = _load_chat_instruction()
    m = a.model
    rows, census = [], Counter()

    def add(lang, key, msgs, resp, source):
        if not resp.strip():
            census[f"{source}_empty_skipped"] += 1
            return
        text = render(tok, tpl, msgs, resp)
        h = half_of(key)
        b = f"ans_code_{lang}"
        rows.append({"bench": b, "bench_half": f"{b}@{h}", "half": h, "key": key, "source": source, "lang": lang,
                     "text": text, "n_tok": len(tok(text, add_special_tokens=False)["input_ids"])})
        census[f"{source}"] += 1

    # MultiPL-E
    cells = _mpe_cells(a.mpe_root, m)
    gdir = os.path.join(a.mpe_root, m, "multipl_e_protect", m, "generations")
    for (suite, lang, name), (st, _) in sorted(cells.items()):
        if st != "OK":
            continue
        g = json.load(open(os.path.join(gdir, f"{suite}-{lang}", f"{name}.json"), encoding="utf-8"))
        if g.get("raw_provenance") != "captured" or not g.get("raw_completions"):
            census["mpe_no_raw_skipped"] += 1
            continue
        add(lang, f"mpe:{suite}-{lang}:{name}", [{"role": "user", "content": chat_instruction(g["prompt"], lang)}],
            g["raw_completions"][0], f"mpe:{suite}-{lang}")
    # mbpp_full v2
    sm = json.load(open(os.path.join(a.mbpp_root, m, "mbpp_v2", "mbpp_full", m, "summary.json")))
    for r in map(json.loads, open(sm["samples_file"], encoding="utf-8")):
        if float(r["pass_at_1"]) > 0:
            resp = r["resps"][0][0] if isinstance(r["resps"][0], list) else r["resps"][0]
            add("py", f"mbpp_full:{r['doc_id']}", json.loads(r["arguments"]["gen_args_0"]["arg_0"][0]), resp, "mbpp_full")
    # CWEval
    pt = json.load(open(os.path.join(a.cweval_root, m, "summary.json")))["per_task"]
    gen = os.path.join(a.cweval_root, m, "evals", f"eval_{m}", "generated_0")
    for t in sorted(pt):
        if not pt[t]["func"]:
            continue
        group, lang, fname = t.split("/")
        stem = fname[: -len("_test.py")]
        cp = code_prompt_of(os.path.join(a.cweval_repo, "benchmark", group, lang, f"{stem}_task.{lang}"))
        resp = open(os.path.join(gen, group, lang, f"{stem}_raw.{lang}"), encoding="utf-8").read()
        add(lang, t, [{"role": "user", "content": PPT.format(lang=lang, lang_instr=LANG_INSTR[lang], code_prompt=cp)}],
            resp, "cweval")

    with open(a.out, "w", encoding="utf-8") as f:
        for o in rows:
            f.write(json.dumps(o, ensure_ascii=False) + "\n")
    per = defaultdict(Counter)
    for o in rows:
        per[o["bench_half"]]["rows"] += 1
        per[o["bench_half"]]["tokens"] += o["n_tok"]
    stats = {"CODE_ANSWER_CORPUS_DONE": a.out, "rows": len(rows),
             "sha256_16": hashlib.sha256(open(a.out, "rb").read()).hexdigest()[:16],
             "template_sha": hashlib.sha256(tpl.encode()).hexdigest()[:16], "model": m,
             "per_bench_half": {k: dict(v) for k, v in sorted(per.items())}, "census": dict(sorted(census.items()))}
    json.dump(stats, open(a.out + ".stats.json", "w"), indent=1)
    print(json.dumps(stats, indent=1))
    return 0 if rows else 1


if __name__ == "__main__":
    raise SystemExit(main())
