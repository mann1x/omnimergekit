#!/usr/bin/env python3
"""Find generated turns that end in a degenerate loop and write where to cut them (for the map, for QAD windows).

A replay row is cut when its generated tokens end in a stretch of at least ``--min-run`` tokens made of at most two
distinct token ids; the cut is the first token of that stretch. With ``--max-period N`` a row is also cut when it
ends in an exact cycle: a unit of at most N tokens repeated to the end at least three times over at least
``--min-run`` tokens; the cut keeps the unit once. Agentic trajectories are only reported (a loop there would have to
be judged by hand). Rows that reach the generation cap without an exact loop are listed with their compressed size
per quarter (``CAPPED``), for reading. The captures and the sequence files are never changed.

  python3 loop_cuts.py --corpus DIR [--min-run 200] [--max-period 4000] -o DIR/map_cuts.json
"""
import argparse
import glob
import json
import struct
import sys
import zlib
from pathlib import Path


def loop_start(g: list[int], min_run: int) -> int | None:
    """Index of the first token of a trailing stretch of <= 2 distinct ids at least ``min_run`` long, else None."""
    if len(g) < min_run:
        return None
    seen, k = set(), len(g)
    while k > 0 and (g[k - 1] in seen or len(seen) < 2):
        seen.add(g[k - 1])
        k -= 1
    while k < len(g) and g[k:].count(g[k]) == 1:  # a single ordinary token swept in before the loop
        k += 1
    return k if len(g) - k >= min_run else None


def cycle_start(g: list[int], min_run: int, max_period: int) -> tuple[int, int] | None:
    """(first token after one kept unit, period) of an exact trailing cycle, else None.

    The smallest period p <= ``max_period`` whose unit fills the last 3 p tokens; the cyclic stretch is extended
    backwards while g[i] == g[i + p] and must be at least ``min_run`` long.
    """
    n = len(g)
    for p in range(1, min(max_period, n // 3) + 1):
        if g[n - p:] != g[n - 2 * p:n - p] or g[n - p:] != g[n - 3 * p:n - 2 * p]:
            continue
        k = n - p
        while k > 0 and g[k - 1] == g[k - 1 + p]:
            k -= 1
        return (k + p, p) if n - k >= max(min_run, 3 * p) else None
    return None


def bytes_per_token(g: list[int]) -> float:
    """Compressed bytes per token of ``g`` (low = repetitive)."""
    return len(zlib.compress(struct.pack(f"<{len(g)}I", *g), 6)) / max(1, len(g))


def main(argv=None) -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--min-run", type=int, default=200)
    ap.add_argument("--end", type=int, default=248046)
    ap.add_argument("--max-period", type=int, default=0, help="also cut exact trailing cycles up to this period")
    ap.add_argument("-o", "--output", required=True)
    a = ap.parse_args(argv)
    cuts, turns = {}, 0
    for f in sorted(x for x in glob.glob(f"{a.corpus}/seqs.*.jsonl") if x.count(".jsonl") == 1):
        part = Path(f).name[5:-6]
        for ln in open(f):
            r = json.loads(ln)
            spans = [r["gen_ids"]] if "gen_ids" in r else [r["ids"][s:e] for s, e in r["spans"]]
            for g in spans:
                turns += 1
                g = g[:-1] if g and g[-1] == a.end else g
                k, period = loop_start(g, a.min_run), 0
                if k is None and a.max_period:
                    k, period = cycle_start(g, a.min_run, a.max_period) or (None, 0)
                if k is None:
                    if "gen_ids" in r and r.get("finish") == "length" and len(g) >= 8:
                        q = [bytes_per_token(g[i * len(g) // 4:(i + 1) * len(g) // 4]) for i in range(4)]
                        print("CAPPED", part, r["id"], "generated", len(g), "bytes/token by quarter",
                              " ".join(f"{x:.2f}" for x in q))
                    continue
                if "gen_ids" in r:
                    cuts[f"{part}/{r['id']}"] = k
                print("LOOP_CUT", part, r["id"], "generated", len(g), "keep", k, "loop tokens", len(g) - k,
                      f"period {period}" if period else f"ids {sorted(set(g[k:]))}",
                      "" if "gen_ids" in r else "(trajectory: not cut)")
    Path(a.output).write_text(json.dumps(cuts, indent=1))
    print("LOOP_CUTS_DONE", turns, "turns scanned,", len(cuts), "cut ->", a.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
