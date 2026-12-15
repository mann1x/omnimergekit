#!/usr/bin/env python3
"""bm-919: loop screen of a served model on held-out conversation prompts (multilingual + ifchat_v2 by default).

The stock Qwen4-35B-A3B looped twice in 14,345 replay turns, both in ifchat_v2 (Korean, German); a prune that removes
multilingual capacity shows up first as more of these. Each prompt is generated once in the corpus regime (thinking on,
card sampler temp 1.0 / top_p 0.95 / top_k 20, seed = row index) with a generous cap. A turn counts as a LOOP when its
tail is degenerate: the last TAIL characters of reasoning + answer compress below RATIO (zlib), which catches token
loops and sentence loops alike; turns that end at the cap are counted separately (a loop always ends there, a long
answer may too). Resumable: one JSONL row per prompt, finished ids are skipped.

  loop_screen.py --base-url http://127.0.0.1:8340/v1 --model NAME --prompts prompts.v2.eval.jsonl --out DIR
"""
import argparse
import concurrent.futures as cf
import json
import os
import statistics
import urllib.request
import zlib

TAIL, RATIO = 6000, 0.12


def tail_ratio(text: str) -> float:
    t = text[-TAIL:].encode()
    return len(zlib.compress(t, 9)) / len(t) if len(t) >= 2000 else 1.0


def ask(url, model, row, seed, max_tokens, timeout):
    body = row["body"]
    req = {"model": model, "messages": body["messages"], "max_tokens": max_tokens, "seed": seed,
           "temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 0.0,
           "repetition_penalty": 1.0, "chat_template_kwargs": {"reasoning_effort": "high"}}
    if body.get("tools"):
        req["tools"] = body["tools"]
    r = urllib.request.Request(url + "/chat/completions", json.dumps(req).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=timeout) as f:
        j = json.load(f)
    c = j["choices"][0]; m = c["message"]
    text = (m.get("reasoning") or m.get("reasoning_content") or "") + "\n" + (m.get("content") or "")
    return {"id": row["id"], "category": row["category"], "finish": c.get("finish_reason"),
            "tokens": j["usage"]["completion_tokens"], "chars": len(text), "tail_ratio": round(tail_ratio(text), 4),
            "tail": text[-300:]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True); ap.add_argument("--model", required=True)
    ap.add_argument("--prompts", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--categories", default="multilingual,ifchat_v2")
    ap.add_argument("--max-tokens", type=int, default=12000); ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--timeout", type=int, default=3600)
    ap.add_argument("--seed-offset", type=int, default=0,
                    help="added to every row's seed: a second / third pass over the same prompts (use another --out)")
    a = ap.parse_args()
    cats = set(a.categories.split(","))
    rows = [r for r in map(json.loads, open(a.prompts)) if r["category"] in cats]
    os.makedirs(a.out, exist_ok=True); path = os.path.join(a.out, "turns.jsonl")
    done = {json.loads(line)["id"] for line in open(path)} if os.path.exists(path) else set()
    todo = [(i, r) for i, r in enumerate(rows) if r["id"] not in done]
    fails = 0
    with open(path, "a") as out, cf.ThreadPoolExecutor(a.concurrency) as ex:
        futs = {ex.submit(ask, a.base_url, a.model, r, i + a.seed_offset, a.max_tokens, a.timeout): r for i, r in todo}
        for f in cf.as_completed(futs):
            try:
                out.write(json.dumps(f.result(), ensure_ascii=False) + "\n"); out.flush()
            except Exception as e:  # noqa: BLE001 - one failed request must not end the screen; it is counted
                fails += 1; print("LS_REQ_FAIL", futs[f]["id"], repr(e)[:200], flush=True)
    res = [json.loads(line) for line in open(path)]
    summ = {"model": a.model, "prompts": len(rows), "scored": len(res), "failed_requests": fails, "seed_offset": a.seed_offset,
            "max_tokens": a.max_tokens, "tail_chars": TAIL, "loop_ratio_below": RATIO, "by_category": {}}
    for cat in sorted(cats) + ["all"]:
        rr = [r for r in res if cat == "all" or r["category"] == cat]
        if not rr:
            continue
        summ["by_category"][cat] = {
            "n": len(rr), "loops": sum(r["tail_ratio"] < RATIO for r in rr),
            "capped": sum(r["finish"] == "length" for r in rr),
            "tokens_p50": int(statistics.median(r["tokens"] for r in rr)), "tokens_max": max(r["tokens"] for r in rr),
            "loop_ids": [r["id"] for r in rr if r["tail_ratio"] < RATIO]}
    json.dump(summ, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    al = summ["by_category"].get("all", {})
    print(f"LS_DONE {a.model} scored {len(res)}/{len(rows)} loops {al.get('loops')} capped {al.get('capped')} "
          f"p50 {al.get('tokens_p50')} max {al.get('tokens_max')} failed {fails}", flush=True)


if __name__ == "__main__":
    main()
