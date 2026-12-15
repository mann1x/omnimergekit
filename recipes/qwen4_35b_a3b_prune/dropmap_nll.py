#!/usr/bin/env python3
"""Pruned candidates against the stock model on the same held-out sequences: NLL and top-1 of the generated tokens.

Each ``--cand NAME=DIR`` is a map made with ``--drop-map`` (the pruned model); ``--stock DIR`` is the stock model's
map of the same parts. Rows are groups of map keys (regex); the numbers are the generated tokens' mean NLL in nats
(and its increase over stock) and top-1 agreement with the tokens the stock model sampled.

  python dropmap_nll.py --stock DIR --cand A=DIR [--cand B=DIR ...] [--group NAME=REGEX ...] [--json out.json]
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

DEFAULT_GROUPS = ["agentic=^p2_", "code=^p3(py)?_", "p1_tools=^p1_[a-z]+\\|(agentic|hermes|opencode|kimi31b|swe)$",
                  "conversation=^p1_[a-z]+\\|(ifchat_v1|ifchat_v2|multilingual|math|science|cp)$", "image=^pimg_",
                  "all=."]


def load(d: str) -> dict:
    """Per key: nll sum, token count, top-1 count over the generated classes."""
    meta = json.loads((Path(d) / "map.json").read_text())
    z = np.load(Path(d) / "map.npz")
    return {k: (float(z["nll"][i].sum()), int(z["nll_n"][i].sum()), int(z["top1"][i].sum()))
            for i, k in enumerate(meta["keys"])}


def main(argv=None) -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--stock", required=True)
    ap.add_argument("--cand", action="append", required=True, metavar="NAME=DIR")
    ap.add_argument("--group", action="append", default=[], metavar="NAME=REGEX")
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    stock = load(a.stock)
    cands = {c.split("=", 1)[0]: load(c.split("=", 1)[1]) for c in a.cand}
    groups = [g.split("=", 1) for g in (a.group or DEFAULT_GROUPS)]
    out: dict = {}
    for name, rx in groups:
        ks = [k for k in stock if re.search(rx, k)]
        if not ks:
            continue
        s_nll, s_n, s_t = (sum(stock[k][i] for k in ks) for i in range(3))
        out[name] = {"tokens": s_n, "stock": {"nll": s_nll / s_n, "top1": s_t / s_n}}
        print(f"{name:13s} tokens {s_n:8d} | stock NLL {s_nll / s_n:.4f} top-1 {s_t / s_n:.4f}")
        for cn, c in cands.items():
            if any(k not in c or c[k][1] != stock[k][1] for k in ks):
                raise SystemExit(f"{cn}: keys or token counts differ from the stock map in group {name}")
            nll, t = sum(c[k][0] for k in ks) / s_n, sum(c[k][2] for k in ks) / s_n
            out[name][cn] = {"nll": nll, "nll_increase": nll - s_nll / s_n, "top1": t}
            print(f"   {cn:14s} NLL {nll:.4f} (+{nll - s_nll / s_n:.4f})  top-1 {t:.4f} ({t - s_t / s_n:+.4f})")
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
