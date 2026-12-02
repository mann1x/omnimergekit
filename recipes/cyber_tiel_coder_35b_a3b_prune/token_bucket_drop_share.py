#!/usr/bin/env python3
"""Where in a row does the 35B route to experts a prune dropped? Per-token buckets (owner 2026-12-02: are the dropped
experts the ones handling end-of-turn / multi-turn tokens?).

For each token: d = number of its top-k routes (summed over all MoE layers) that land on a drop map's dropped experts;
share = sum(d) / (sum of all routes) per bucket. Buckets (last "<|im_start|>assistant\\n" = answer start):
  prompt          non-special tokens before the answer
  prompt_special  special tokens before the answer (<|im_start|>, <|im_end|>, tool tags...: turn boundaries)
  scaffold        answer tokens inside a leading "<think>...</think>\\n\\n" block
  body            the rest of the answer
  eot             from the final "<|im_end|>" to the end of the row
Rows are forwarded exactly as the competence maps do (whole row, 2048-token chunks, no overlap).

  python token_bucket_drop_share.py --model <35B> --corpus protect_corpus_v2.jsonl --cats code_agree,code_delta \\
     --max-per-cat 0 --extra-cat cybench_pass:30 --drop coder=<json> --drop neuromancer=<json> --out buckets.json
"""
import argparse
import json
import os
import random
import sys
from collections import defaultdict

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "gemma4", "neuron_analysis"))
from expert_neuron_analysis_v5_targeted import _decoder_layers, _experts_of, chunk_input, forward_pass  # noqa: E402

ANS = "<|im_start|>assistant\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--cat-field", default="bench")
    ap.add_argument("--cats", required=True, help="comma list of category PREFIXES (code_delta matches code_delta_*)")
    ap.add_argument("--max-per-cat", type=int, default=0, help="0 = all rows of a prefix")
    ap.add_argument("--extra-cat", action="append", default=[], metavar="PREFIX:N", help="seeded sample of N rows")
    ap.add_argument("--drop", action="append", required=True, metavar="NAME=JSON")
    ap.add_argument("--window", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=20261202)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if os.path.exists(a.out):
        raise SystemExit(f"{a.out} exists (never overwrite)")
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map={"": "cuda:0"},
                                                 low_cpu_mem_usage=True, attn_implementation="sdpa").eval()
    layers = _decoder_layers(model)
    L = len(layers)
    E = model.config.get_text_config().num_experts
    drops = {}
    for spec in a.drop:
        name, path = spec.split("=", 1)
        dm = json.load(open(path))
        m = torch.zeros(L, E, dtype=torch.bool)
        for li in range(L):
            m[li, dm[str(li)]] = True
        drops[name] = m.cuda()
    prefixes = a.cats.split(",")
    rows = [json.loads(x) for x in open(a.corpus, encoding="utf-8")]
    pick = defaultdict(list)
    for r in rows:
        c = r[a.cat_field]
        for p in prefixes:
            if c == p or c.startswith(p + "_"):
                pick[p].append(r)
    if a.max_per_cat:
        rng = random.Random(a.seed)
        pick = {p: rng.sample(v, min(a.max_per_cat, len(v))) for p, v in pick.items()}
    rng = random.Random(a.seed)
    for spec in a.extra_cat:
        p, n = spec.rsplit(":", 1)
        pool = [r for r in rows if r[a.cat_field] == p or r[a.cat_field].startswith(p + "_")]
        pick[p] = rng.sample(pool, min(int(n), len(pool)))

    cur = {}  # per forward: name -> [T] int tensor of dropped-route counts; plus "routes" [T]

    def make_hook(li):
        def hook(module, args, output):
            idx = args[1]                                   # [T, k]
            cur["routes"] += idx.shape[1]
            for name, m in drops.items():
                cur[name] += m[li][idx].sum(dim=1)
        return hook

    hooks = [_experts_of(ly).register_forward_hook(make_hook(li)) for li, ly in enumerate(layers) if _experts_of(ly) is not None]
    special_ids = set(tok.all_special_ids) | {i for t, i in tok.get_added_vocab().items()}
    acc = defaultdict(lambda: defaultdict(lambda: defaultdict(float)))   # group -> bucket -> {tokens, routes, <name>}
    eot_tok = defaultdict(lambda: defaultdict(float))
    try:
        for grp, rs in pick.items():
            for r in rs:
                t = r["text"]
                cut = t.rfind(ANS)
                if cut < 0:
                    continue
                ans0 = cut + len(ANS)
                think_end = t.find("</think>", ans0)
                scaf_end = -1
                if t.startswith("<think>", ans0) and think_end >= 0:
                    scaf_end = think_end + len("</think>")
                    while scaf_end < len(t) and t[scaf_end] == "\n":
                        scaf_end += 1
                eot0 = t.rfind("<|im_end|>")
                enc = tok(t, return_offsets_mapping=True)
                ids = torch.tensor([enc["input_ids"]], device="cuda")
                per = {n: [] for n in drops}
                routes = []
                for ch in chunk_input(ids, a.window, 0):
                    T = ch.shape[1]
                    cur.clear()
                    cur["routes"] = 0
                    for n in drops:
                        cur[n] = torch.zeros(T, dtype=torch.long, device="cuda")
                    forward_pass(model, ch)
                    routes += [cur["routes"]] * T
                    for n in drops:
                        per[n].append(cur[n].cpu())
                per = {n: torch.cat(v).tolist() for n, v in per.items()}
                for i, ((st, _), tid) in enumerate(zip(enc["offset_mapping"], enc["input_ids"])):
                    if st < ans0:
                        b = "prompt_special" if tid in special_ids else "prompt"
                    elif eot0 >= ans0 and st >= eot0:
                        b = "eot"
                    elif scaf_end > 0 and st < scaf_end:
                        b = "scaffold"
                    else:
                        b = "body"
                    for g in (grp, "ALL"):
                        d = acc[g][b]
                        d["tokens"] += 1
                        d["routes"] += routes[i]
                        for n in drops:
                            d[n] += per[n][i]
                    if b == "eot":
                        e = eot_tok[tok.convert_ids_to_tokens(tid)]
                        e["tokens"] += 1
                        e["routes"] += routes[i]
                        for n in drops:
                            e[n] += per[n][i]
            print(f"[bucket] {grp}: {len(rs)} rows", flush=True)
    finally:
        for h in hooks:
            h.remove()

    def fin(d):
        return {"tokens": int(d["tokens"]), **{f"{n}_drop_pct": round(100 * d[n] / d["routes"], 2) for n in drops if d["routes"]}}
    out = {"groups": {g: {b: fin(d) for b, d in bs.items()} for g, bs in acc.items()},
           "eot_tokens": {k: fin(v) for k, v in eot_tok.items()},
           "rows": {g: len(v) for g, v in pick.items()}, "drops": dict(s.split("=", 1) for s in a.drop),
           "corpus": a.corpus, "window": a.window, "seed": a.seed}
    json.dump(out, open(a.out, "w"), indent=1)
    for g, bs in out["groups"].items():
        for b in ("prompt", "prompt_special", "scaffold", "body", "eot"):
            if b in bs:
                print(f"{g:14s} {b:15s} {bs[b]}")
    print("eot tokens", out["eot_tokens"])
    print("BUCKETS_DONE", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
