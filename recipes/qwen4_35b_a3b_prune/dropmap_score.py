#!/usr/bin/env python3
"""How much routing a drop map removes, measured on a routing map (normally the HELD-OUT one).

For each group (map keys by regex @ token classes, as in qwen4_map_export.py): the share of expert selections and of
gate weight that goes to experts the drop map removes, over all layers and for the worst layer. Lower is better; a
drop that ignored the data would remove ``dropped / experts`` of it (25 % for 64 of 256).

  python dropmap_score.py --map DIR --drop drop.json [--drop other.json ...] --group NAME=REGEX@CLASSES [...]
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
    ap.add_argument("--drop", action="append", required=True)
    ap.add_argument("--group", action="append", required=True, metavar="NAME=REGEX@CLASSES")
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    d = Path(a.map)
    meta = json.loads((d / "map.json").read_text())
    z = np.load(d / "map.npz")
    keys, classes = meta["keys"], meta["classes"]
    n_keys, n_layers, ce = z["tc"].shape
    n_exp = ce // len(classes)
    tc = z["tc"].reshape(n_keys, n_layers, len(classes), n_exp).astype(np.float64)
    ws = z["ws"].reshape(n_keys, n_layers, len(classes), n_exp).astype(np.float64)
    groups = {}
    for spec in a.group:
        name, rest = spec.split("=", 1)
        rx, cl = rest.rsplit("@", 1)
        ki = [i for i, k in enumerate(keys) if re.search(rx, k)]
        ci = [classes.index(c) for c in cl.split("+")]
        if not ki or not z["pos"][ki][:, ci].sum():
            raise SystemExit(f"group {name}: no positions for {rx!r} @ {cl}")
        groups[name] = (tc[ki][:, :, ci].sum(axis=(0, 2)), ws[ki][:, :, ci].sum(axis=(0, 2)),
                        int(z["pos"][ki][:, ci].sum()))
    out = {}
    for path in a.drop:
        dm = json.loads(Path(path).read_text())
        mask = np.zeros((n_layers, n_exp), dtype=bool)
        for li in range(n_layers):
            mask[li, dm[str(li)]] = True
        per_layer = mask.sum(axis=1)
        tag = Path(path).stem
        print(f"DROP {tag}: dropped per layer min {per_layer.min()} max {per_layer.max()} (of {n_exp})")
        out[tag] = {}
        for name, (g_tc, g_ws, pos) in groups.items():
            s_tc = (g_tc * mask).sum(axis=1) / g_tc.sum(axis=1)
            s_ws = (g_ws * mask).sum(axis=1) / g_ws.sum(axis=1)
            row = {"positions": pos, "selections_lost": float((g_tc * mask).sum() / g_tc.sum()),
                   "weight_lost": float((g_ws * mask).sum() / g_ws.sum()),
                   "worst_layer": int(s_tc.argmax()), "worst_layer_selections_lost": float(s_tc.max()),
                   "worst_layer_weight_lost": float(s_ws.max())}
            out[tag][name] = row
            print(f"  {name:16s} positions {pos:9d} | selections lost {row['selections_lost']:.4f} weight lost "
                  f"{row['weight_lost']:.4f} | worst layer {row['worst_layer']:2d}: "
                  f"{row['worst_layer_selections_lost']:.4f}")
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
