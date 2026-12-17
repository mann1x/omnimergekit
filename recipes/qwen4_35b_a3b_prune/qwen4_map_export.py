#!/usr/bin/env python3
"""Routing map (qwen4_expert_map.py) -> the competence-map JSON that make_drop_map.py reads, by named groups.

A group is a set of map keys (``part|category``, chosen by a regex) and token classes:

  --group agentic_gen='^p2\\|@thinking+answer+tool+end'   # what the model writes in agentic runs
  --group code_gen='^p3(py)?_train\\|@thinking+answer+tool+end'
  --group all_ctx='.@ctx+image'

``tc`` of an expert = times the router chose it on the group's positions; ``wsum`` = the gate weight it got there.
A lift group divides one group's per-layer SHARE by another's (the background), so an expert used everywhere does
not look specific to the target:

  --lift agentic_lift=agentic_gen/all_gen

Every group also reports its positions; a group with no positions is an error (an empty group would rank noise).

``--stat`` chooses what an expert's ``tc`` field holds (make_drop_map.py ranks on it): ``tc`` (default) the
selections, ``wsum`` the gate weight, or a quantity of a ``--razor`` map (rcs | loo | refill | reap) aggregated over
the selections of the group: ``NAME_rms`` = sqrt(sum of squares / selections) (RAZOR's aggregation: how much one use
of the expert matters), ``NAME_mean``, ``NAME_tot`` = sqrt(sum of squares) (keeps how often it is used).
``--rms-prior M`` adds M selections at the group-and-layer average to ``_rms`` / ``_mean``: an expert a category
selected three times is not ranked on those three tokens alone.

  python qwen4_map_export.py --map DIR --group NAME=REGEX@CLASSES [...] [--lift NAME=A/B ...] -o competence.json
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np


def main(argv=None) -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--map", required=True)
    ap.add_argument("--group", action="append", default=[], metavar="NAME=REGEX@CLASSES")
    ap.add_argument("--lift", action="append", default=[], metavar="NAME=A/B")
    ap.add_argument("--lift-floor", type=float, default=1e-6, help="share added to both sides of a lift ratio")
    ap.add_argument("--stat", default="tc", help="the tc field: tc | wsum | {rcs,loo,refill,reap}_{rms,mean,tot}")
    ap.add_argument("--rms-prior", type=float, default=0.0, help="_rms / _mean: selections added at the layer average")
    ap.add_argument("-o", "--output", required=True)
    a = ap.parse_args(argv)
    d = Path(a.map)
    meta = json.loads((d / "map.json").read_text())
    z = np.load(d / "map.npz")
    keys, classes = meta["keys"], meta["classes"]
    n_keys, n_layers, ce = z["tc"].shape
    n_exp = ce // len(classes)
    tc = z["tc"].reshape(n_keys, n_layers, len(classes), n_exp)
    ws = z["ws"].reshape(n_keys, n_layers, len(classes), n_exp)
    rz = j = agg = None
    if a.stat not in ("tc", "wsum"):
        name, _, agg = a.stat.rpartition("_")
        razor = meta.get("razor") or []
        if name not in razor or agg not in ("rms", "mean", "tot") or "rz" not in z.files:
            raise SystemExit(f"--stat {a.stat}: tc, wsum or NAME_rms|mean|tot with NAME in {razor} (a --razor map)")
        if a.lift:
            raise SystemExit("--lift divides selection shares: not defined for a --stat of a razor quantity")
        j = razor.index(name)
        rz = z["rz"].reshape(n_keys, n_layers, 2 * len(razor), len(classes), n_exp)
        n_q = len(razor)
    groups, info = {}, {}
    for spec in a.group:
        name, rest = spec.split("=", 1)
        rx, cl = rest.rsplit("@", 1)
        ki = [i for i, k in enumerate(keys) if re.search(rx, k)]
        ci = [classes.index(c) for c in cl.split("+")]
        if not ki:
            raise SystemExit(f"group {name}: no key matches {rx!r}")
        g_tc = tc[ki][:, :, ci].sum(axis=(0, 2))
        positions = int(z["pos"][ki][:, ci].sum())
        if positions == 0:
            raise SystemExit(f"group {name}: no positions")
        g_ws = ws[ki][:, :, ci].sum(axis=(0, 2))
        val = g_tc.astype(np.float64)
        if a.stat == "wsum":
            val = g_ws.astype(np.float64)
        elif rz is not None:
            n = g_tc.astype(np.float64)
            s1 = rz[ki][:, :, j][:, :, ci].sum(axis=(0, 2))
            s2 = rz[ki][:, :, n_q + j][:, :, ci].sum(axis=(0, 2))
            tot = np.maximum(n.sum(axis=1, keepdims=True), 1.0)
            den = np.maximum(n + a.rms_prior, 1e-12)
            if agg == "tot":
                val = np.sqrt(s2)
            elif agg == "rms":
                val = np.sqrt((s2 + a.rms_prior * s2.sum(axis=1, keepdims=True) / tot) / den)
            else:
                val = (s1 + a.rms_prior * s1.sum(axis=1, keepdims=True) / tot) / den
            val = np.where(n + a.rms_prior > 0, val, 0.0)
        groups[name] = (val, g_ws)
        info[name] = {"keys": [keys[i] for i in ki], "classes": cl.split("+"), "positions": positions,
                      "sequences": sum(meta["per_key"].get(keys[i], {}).get("seqs", 0) for i in ki)}
    for spec in a.lift:
        name, rest = spec.split("=", 1)
        num, den = rest.split("/")
        s_n = groups[num][0] / groups[num][0].sum(axis=1, keepdims=True)
        s_d = groups[den][0] / groups[den][0].sum(axis=1, keepdims=True)
        groups[name] = ((s_n + a.lift_floor) / (s_d + a.lift_floor), groups[num][1])
        info[name] = {"lift": f"{num}/{den}", "floor": a.lift_floor, "positions": info[num]["positions"]}
    cats = {name: {str(li): [{"id": e, "tc": float(g_tc[li, e]), "wsum": float(g_ws[li, e])} for e in range(n_exp)]
                   for li in range(n_layers)} for name, (g_tc, g_ws) in groups.items()}
    out = {"metadata": {"num_layers": n_layers, "num_experts": n_exp, "mode": "qwen4_expert_map", "tc_only": True,
                        "map": str(d), "map_serial": meta.get("serial"), "groups": info, "stat": a.stat,
                        "rms_prior": a.rms_prior,
                        "failed_sequences": len(meta.get("failed", []))},
           "categories": cats}
    Path(a.output).write_text(json.dumps(out))
    for name, i in info.items():
        print("EXPORT_GROUP", name, i.get("positions"), "positions", i.get("lift") or f"{len(i['keys'])} keys")
    return 0


if __name__ == "__main__":
    sys.exit(main())
