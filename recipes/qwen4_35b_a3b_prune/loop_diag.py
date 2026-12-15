#!/usr/bin/env python3
"""Teacher-forced look at a degenerate loop under the reference (HF) implementation of the model.

For a captured sequence whose generated turn collapses into one repeated token: the probability and rank the model
gives the tokens around the onset and inside the loop, with the top alternatives. If the reference implementation
also gives the repeated token probability ~1 once the loop has started, the loop is the model's own fixed point and
not a serving fault; the probability of the FIRST stray token says how the turn got there (and whether it was inside
the sampler's top-k / top-p set).

  python loop_diag.py --model DIR --seqs seqs.jsonl --id ROW_ID [--id ..] [--top-k 20 --top-p 0.95] [--extra-path DIR]
"""
import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).parent))


def main(argv=None) -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--seqs", required=True)
    ap.add_argument("--id", action="append", required=True)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--after", type=int, default=400)
    ap.add_argument("--extra-path", action="append", default=[])
    a = ap.parse_args(argv)
    for x in a.extra_path:
        sys.path.insert(0, x)
    import torch
    from transformers import AutoTokenizer

    import qwen4_expert_map as q

    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    model, _layers, dev = q.load_model(SimpleNamespace(model=a.model))
    rows = {}
    for ln in open(a.seqs):
        if any(f'"{i}"' in ln[:300] for i in a.id):
            r = json.loads(ln)
            rows[r["id"]] = r
    with torch.inference_mode():
        for rid in a.id:
            r = rows[rid]
            p, g = r["prompt_ids"], r["gen_ids"]
            k = len(g)
            while k > 0 and g[k - 1] == g[-1]:
                k -= 1
            ids = (p + g)[:len(p) + k + a.after]
            t = torch.tensor(ids, device=dev)
            cache, s, hs = None, 0, []
            while s < len(ids):
                e = min(len(ids), s + 4096)
                out = model.model(input_ids=t[s:e][None], cache=cache, use_cache=True)
                cache, s = out.cache, e
                hs.append(out.last_hidden_state[0])
            h = torch.cat(hs)
            print("LOOP_DIAG", rid, "prompt", len(p), "generated", len(g), "loop token", repr(tok.decode([g[-1]])),
                  "starts at generated position", k)
            for gpos in [*range(k - 6, k + 10), k + 50, k + 200, k + a.after - 1]:
                pos = len(p) + gpos
                lp = torch.log_softmax(model.lm_head(h[pos - 1]).float(), dim=-1)
                pr = lp.exp()
                order = pr.argsort(descending=True)
                rank = int((order == ids[pos]).nonzero()[0])
                cum_before = float(pr[order[:rank]].sum())
                inside = rank < a.top_k and cum_before < a.top_p
                top = [(tok.decode([int(x)]), round(float(pr[x]), 3)) for x in order[:4]]
                print(f"  gen {gpos:6d} token {tok.decode([ids[pos]])!r:14} p {float(pr[ids[pos]]):.4f} rank {rank:3d} "
                      f"in sampler set {inside} | top {top}", flush=True)
    print("LOOP_DIAG_DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
