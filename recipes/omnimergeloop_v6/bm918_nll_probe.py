#!/usr/bin/env python3
"""bm918_nll_probe.py -- bm-918 step 0 (owner 2026-12-10: reduced to the position-bucketed NLL baseline, run in step 1's env).

Question: does the current zero-shot loop adapter (looped-v3.1 ckpt_200, trained on stock Qwen3.8 traces) lower v6's next-token
loss at T=2/T=3 vs T=1 on v6's OWN held-out traffic, and where does it stop helping (context position, role)?

Drives upstream's own model (scratch-looped src: LoopedQwen38, load_adapters) exactly as its eval_state_gain_suite does
(base T=1 = stem + coda with coda LoRA off; T=n = forward_from_stem(num_passes=n, deep_supervision=False)), but keeps the
PER-TOKEN cross-entropy so it can be bucketed by position (0-4k / 4-8k / 8-16k) and by corpus role code (0/1/2 of
corpus_v1 eval.roles.jsonl). Every position after the first is scored (target = next token). One JSON line per window
(sums + counts per bucket and pass) -> resumable: windows already in --out are skipped. Summary to --summary.

  python bm918_nll_probe.py --src SRC --model V6_BF16_MLX --adapter ckpt_200.safetensors --data eval.roles.jsonl \
      --every 3 --passes 1,2,3 --out probe.jsonl --summary probe.summary.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

POS_EDGES = (4096, 8192)  # buckets: [0,4k) [4k,8k) [8k,16k)


def pos_bucket(p: int) -> str:
    """Name of the position bucket of target position p."""
    if p < POS_EDGES[0]:
        return "p0_4k"
    if p < POS_EDGES[1]:
        return "p4_8k"
    return "p8_16k"


def summarise(lines: list[dict], passes: list[int]) -> dict:
    """Token-weighted mean NLL per bucket and pass, and the T=n minus T=1 gain."""
    acc: dict[str, dict[str, list[float]]] = {}
    for ln in lines:
        for b, per in ln["buckets"].items():
            a = acc.setdefault(b, {})
            for t, (s, n) in per.items():
                x = a.setdefault(t, [0.0, 0])
                x[0] += s
                x[1] += n
    out = {}
    for b in sorted(acc):
        row = {f"nll_t{t}": round(acc[b][str(t)][0] / max(acc[b][str(t)][1], 1), 5) for t in passes}
        row["tokens"] = acc[b][str(passes[0])][1]
        for t in passes[1:]:
            row[f"gain_t{t}"] = round(row["nll_t1"] - row[f"nll_t{t}"], 5)  # > 0 = loop helps
        out[b] = row
    return out


def main() -> None:
    """Run the probe."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", required=True, help="ckpt_*.safetensors (its .json holds loop_config)")
    ap.add_argument("--data", required=True)
    ap.add_argument("--every", type=int, default=3, help="take every Nth eval window")
    ap.add_argument("--max-len", type=int, default=16384)
    ap.add_argument("--passes", default="1,2,3")
    ap.add_argument("--chunk", type=int, default=256)
    ap.add_argument("--out", required=True)
    ap.add_argument("--summary", required=True)
    a = ap.parse_args()
    sys.path.insert(0, a.src)
    passes = [int(x) for x in a.passes.split(",")]
    assert passes[0] == 1, "first pass count must be 1 (the baseline)"

    import mlx.core as mx
    import mlx.nn as nn
    from looped_qwen38 import LoopConfig, LoopedQwen38
    from mlx_lm import load

    meta = json.load(open(Path(a.adapter).with_suffix(".json")))
    lc = dict(meta["loop_config"])
    lc["grad_checkpoint"] = False
    lc["deep_supervision"] = False
    lc["num_passes"] = max(passes)
    lc["max_passes"] = max(lc.get("max_passes", 8), max(passes))
    known = set(LoopConfig.__dataclass_fields__)
    dropped = sorted(set(lc) - known)
    cfg = LoopConfig(**{k: v for k, v in lc.items() if k in known})

    done = set()
    outp = Path(a.out)
    if outp.exists():
        done = {json.loads(x)["id"] for x in outp.read_text().splitlines() if x.strip()}
    rows = []
    with open(a.data) as f:
        for i, line in enumerate(f):
            if i % a.every == 0:
                r = json.loads(line)
                if r["id"] not in done:
                    rows.append(r)
    print(f"NLLP_START windows todo {len(rows)} (done {len(done)}) passes {passes} cfg-dropped {dropped}", flush=True)

    t0 = time.time()
    base, _tok = load(a.model)
    model = LoopedQwen38(base, cfg)
    model.load_adapters(a.adapter, strict=False)
    model.eval()
    print(f"NLLP_LOADED {time.time() - t0:.0f}s peak {mx.get_peak_memory() / 1e9:.1f} GB "
          f"adapter {a.adapter} mode {cfg.mode}", flush=True)
    mx.set_cache_limit(2 * 1024**3)

    def tok_ce(h: mx.array, tgt: mx.array) -> list[float]:
        """Per-token CE of normed hidden h [1,L,D] vs targets [1,L], in chunks (no [L,vocab] tensor)."""
        out: list[float] = []
        L = int(h.shape[1])
        for s in range(0, L, a.chunk):
            e = min(s + a.chunk, L)
            lg = model._project_logits(h[:, s:e, :]).astype(mx.float32)
            ce = nn.losses.cross_entropy(lg.reshape(-1, lg.shape[-1]), tgt[:, s:e].reshape(-1), reduction="none")
            mx.eval(ce)
            out.extend(ce.tolist())
            del lg, ce
        return out

    with open(outp, "a") as fo:
        for wi, r in enumerate(rows):
            ts = time.time()
            ids_l = r["ids"][: a.max_len]
            roles = r["role"][: a.max_len]
            ids = mx.array([ids_l], dtype=mx.int32)
            L = len(ids_l)
            tgt = ids[:, 1:]
            sl = slice(0, L - 1)
            anchor, s0, _ = model.compute_stem(ids)
            mx.eval(anchor, s0)
            ces: dict[int, list[float]] = {}
            model._set_coda_lora_active(False)
            h, _ = model._head(s0, coda_caches=None, ckpt=False, logit_slice=sl, skip_lm_head=True)
            ces[1] = tok_ce(h, tgt)
            del h
            for t in passes[1:]:
                h = model.forward_from_stem(anchor, s0, num_passes=t, deep_supervision=False, logit_slice=sl,
                                            skip_lm_head=True)
                ces[t] = tok_ce(h, tgt)
                del h
            del anchor, s0
            mx.clear_cache()
            buckets: dict[str, dict[str, list[float]]] = {}
            for j in range(L - 1):
                p = j + 1  # position of the target token
                for b in (pos_bucket(p), f"role{roles[p]}", f"role{roles[p]}_{pos_bucket(p)}", "all"):
                    d = buckets.setdefault(b, {})
                    for t in passes:
                        x = d.setdefault(str(t), [0.0, 0])
                        x[0] += ces[t][j]
                        x[1] += 1
            line = {"id": r["id"], "L": L, "sec": round(time.time() - ts, 1), "buckets": buckets}
            fo.write(json.dumps(line) + "\n")
            fo.flush()
            al = buckets["all"]
            msg = " ".join(f"t{t} {al[str(t)][0] / al[str(t)][1]:.4f}" for t in passes)
            print(f"NLLP_WIN {wi + 1}/{len(rows)} L={L} {line['sec']}s peak {mx.get_peak_memory() / 1e9:.1f} GB {msg}",
                  flush=True)

    lines = [json.loads(x) for x in outp.read_text().splitlines() if x.strip()]
    summ = {"adapter": a.adapter, "model": a.model, "data": a.data, "every": a.every, "windows": len(lines),
            "passes": passes, "buckets": summarise(lines, passes)}
    Path(a.summary).write_text(json.dumps(summ, indent=1))
    for b, row in summ["buckets"].items():
        print(f"NLLP_SUM {b} {row}", flush=True)
    print(f"NLLP_DONE {a.summary} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
