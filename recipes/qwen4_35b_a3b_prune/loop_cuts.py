#!/usr/bin/env python3
"""Find generated turns that end in a degenerate loop and write where to cut them for the map.

A replay row is cut when its generated tokens end in a stretch of at least ``--min-run`` tokens made of at most two
distinct token ids; the cut is the first token of that stretch. Agentic trajectories are only reported (a loop there
would have to be judged by hand). The captures and the sequence files are never changed.

  python3 loop_cuts.py --corpus DIR [--min-run 200] -o DIR/map_cuts.json
"""
import argparse
import glob
import json
import sys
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


def main(argv=None) -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--min-run", type=int, default=200)
    ap.add_argument("--end", type=int, default=248046)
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
                k = loop_start(g, a.min_run)
                if k is None:
                    continue
                if "gen_ids" in r:
                    cuts[f"{part}/{r['id']}"] = k
                print("LOOP_CUT", part, r["id"], "generated", len(g), "keep", k, "loop tokens", len(g) - k,
                      "ids", sorted(set(g[k:])), "" if "gen_ids" in r else "(trajectory: not cut)")
    Path(a.output).write_text(json.dumps(cuts, indent=1))
    print("LOOP_CUTS_DONE", turns, "turns scanned,", len(cuts), "cut ->", a.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
