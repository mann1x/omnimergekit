#!/usr/bin/env python3
"""KL / top-1 of the Qwen4-27B GGUF tiers against the BF16 model, plain vs protected, on one common row set (bm-933).

  gguf27_fidelity.py --stride 10 --arm IQ2_M:plain=a.rows.json,b.rows.json --arm IQ2_M:protected=c.rows.json ... \
      --out fidelity.json

Input: the per-row sums `omk_qad.gguf_score --resume-rows` keeps (`{"identity": {...}, "rows": {row: {n, top1, klk,
miss}}}`). An arm may be spread over several files (a run in shards). The row set is rows 0, S, 2S, ... of the eval
set; every arm must hold every row of it, with the same number of scored positions per row as every other arm, and
all files of an arm must come from one GGUF (same byte size): anything else is refused, so two columns of the table
are always the same positions of the same windows. `klk` is the scorer's KL(teacher || file) over the teacher's
top-256 tokens + one rest bin, a lower bound of the full KL; `top1` the share of positions where the file's most
likely token is the teacher's.
"""
import argparse
import json
import sys
from pathlib import Path


def load_arm(files):
    """Rows of one arm from its files: ({row: sums}, identity). Refuses files of different GGUFs or eval sets."""
    rows, ident = {}, {}
    for f in files:
        d = json.loads(Path(f).read_text())
        i = {k: d["identity"][k] for k in ("gguf_bytes", "eval_rows", "seq", "topk")}
        if ident and i != ident:
            raise SystemExit(f"FIDELITY_ABORT {f}: {i} != {ident} (another GGUF or eval set)")
        ident = i
        for r, v in d["rows"].items():
            if r in rows and rows[r]["n"] != v["n"]:
                raise SystemExit(f"FIDELITY_ABORT {f}: row {r} scored {v['n']} positions, {rows[r]['n']} in another file")
            rows[r] = v
    return rows, ident


def table(arms, stride):
    """{tier: {kind: {klk, top1, miss_mass, gguf_bytes}}} + the basis, over rows 0, stride, 2*stride, ..."""
    loaded = {k: load_arm(v) for k, v in arms.items()}
    idents = [i for _, i in loaded.values()]
    for key in ("eval_rows", "seq", "topk"):
        if len({i[key] for i in idents}) != 1:
            raise SystemExit(f"FIDELITY_ABORT the arms differ in {key}: {sorted({i[key] for i in idents})}")
    want = [str(r) for r in range(0, idents[0]["eval_rows"], stride)]
    per_row, out = [], {}
    for (tier, kind), (rows, ident) in loaded.items():
        missing = [r for r in want if r not in rows]
        if missing:
            raise SystemExit(f"FIDELITY_ABORT {tier}:{kind} lacks rows {missing[:8]} of stride {stride}")
        ns = [rows[r]["n"] for r in want]
        if per_row and ns != per_row:
            raise SystemExit(f"FIDELITY_ABORT {tier}:{kind} scored other positions than the first arm")
        per_row = ns
        n = sum(ns)
        out.setdefault(tier, {})[kind] = {
            "klk": sum(rows[r]["klk"] for r in want) / n, "top1": sum(rows[r]["top1"] for r in want) / n,
            "miss_mass": sum(rows[r]["miss"] for r in want) / n, "gguf_bytes": ident["gguf_bytes"]}
    basis = {"stride": stride, "rows": len(want), "eval_rows": idents[0]["eval_rows"], "positions": sum(per_row),
             "window": idents[0]["seq"], "teacher_topk": idents[0]["topk"]}
    return {"basis": basis, "tiers": out}


def main():
    """Write the table and print it."""
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--arm", action="append", required=True, metavar="TIER:KIND=FILE[,FILE]", help="KIND = plain | protected")
    ap.add_argument("--stride", type=int, default=10)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    arms = {}
    for spec in a.arm:
        key, _, files = spec.partition("=")
        tier, _, kind = key.partition(":")
        if kind not in ("plain", "protected") or not files or (tier, kind) in arms:
            sys.exit(f"FIDELITY_ABORT bad or repeated --arm {spec}")
        arms[(tier, kind)] = files.split(",")
    res = table(arms, a.stride)
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    b = res["basis"]
    print(f"FIDELITY rows {b['rows']}/{b['eval_rows']} positions {b['positions']}")
    for tier, kinds in res["tiers"].items():
        for kind, v in kinds.items():
            print(f"FIDELITY {tier:7s} {kind:9s} {v['gguf_bytes'] / 1e9:6.2f} GB klk {v['klk']:.4f} top1 {v['top1']:.4f} miss {v['miss_mass']:.4f}")


if __name__ == "__main__":
    main()
