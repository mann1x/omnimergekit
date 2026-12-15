#!/usr/bin/env python3
"""Why do a whole forward and a chunked forward of the real bf16 model route slightly differently?

For a few short sequences: forward whole twice (is the forward deterministic?), then in chunks, and compare per layer
the MoE block input (relative L2 distance), the top-k membership (share of selections that changed) and where the
changes sit relative to the chunk boundaries. Rounding noise grows smoothly with depth and ignores the boundaries; a
cache fault would show as a jump right after a boundary. Also reports, for the changed selections, how close the
dropped expert was to the top-k edge (gate weight of the expert that left vs the mean weight).

  python chunk_diag.py --model DIR --seqs seqs.jsonl [--n 3] [--max-tokens 1500] [--chunk 256] [--extra-path DIR]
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
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=1500)
    ap.add_argument("--chunk", type=int, default=256)
    ap.add_argument("--extra-path", action="append", default=[])
    a = ap.parse_args(argv)
    for x in a.extra_path:
        sys.path.insert(0, x)
    import torch

    import qwen4_expert_map as q

    model, layers, dev = q.load_model(SimpleNamespace(model=a.model))
    cap: dict[int, list] = {}

    def hook(li):
        def fn(_m, args, _o):
            cap.setdefault(li, []).append((args[0].float().cpu(), args[1].cpu(), args[2].float().cpu()))
        return fn

    for li, layer in enumerate(layers):
        layer.mlp.experts.register_forward_hook(hook(li))

    def run(ids, chunk):
        cap.clear()
        t = torch.tensor(ids, device=dev)
        cache, s = None, 0
        while s < len(ids):
            e = min(len(ids), s + chunk)
            out = model.model(input_ids=t[s:e][None], cache=cache, use_cache=True)
            cache, s = out.cache, e
        return {li: tuple(torch.cat([c[k] for c in v]) for k in range(3)) for li, v in cap.items()}

    rows = []
    for ln in open(a.seqs):
        r = json.loads(ln)
        ids, _ = q.row_ids(r)
        if 400 <= len(ids) <= a.max_tokens and 248056 not in ids:
            rows.append((r["id"], ids))
        if len(rows) >= a.n:
            break
    with torch.inference_mode():
        for rid, ids in rows:
            n = len(ids)
            w1, w2, ch = run(ids, n), run(ids, n), run(ids, a.chunk)
            after = torch.zeros(n, dtype=torch.bool)
            for b in range(a.chunk, n, a.chunk):
                after[b:b + 8] = True
            print("CHUNK_DIAG", rid, "tokens", n, "chunk", a.chunk)
            for li in (0, 1, 2, 5, 10, 20, 30, len(layers) - 1):
                h_w, i_w, g_w = w1[li]
                h_c, i_c, g_c = ch[li]
                rel = ((h_w - h_c).norm(dim=1) / h_w.norm(dim=1))
                same = (i_w[:, :, None] == i_c[:, None, :]).any(dim=2)
                lost_w = g_w[~same]
                det = float((w1[li][1] != w2[li][1]).float().mean())
                print(f"  layer {li:2d} input rel.diff mean {float(rel.mean()):.4f} | after a boundary "
                      f"{float(rel[after].mean()):.4f} elsewhere {float(rel[~after].mean()):.4f} | selections changed "
                      f"{float((~same).float().mean()):.4f} (after boundary {float((~same)[after].float().mean()):.4f}) | "
                      f"weight of a lost expert {float(lost_w.mean()) if len(lost_w) else 0:.4f} vs mean "
                      f"{float(g_w.mean()):.4f} | whole vs whole changed {det:.4f}", flush=True)
    print("CHUNK_DIAG_DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
