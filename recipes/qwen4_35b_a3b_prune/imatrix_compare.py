#!/usr/bin/env python3
"""Compare two GGUF-format imatrix files entry by entry (bm-928).

  imatrix_compare.py A.gguf B.gguf --gguf-py /path/llama.cpp/gguf-py [--json OUT]

For every tensor both files hold, the per-column importance is in_sum2 / counts
(per expert where the entry has one count per expert). Reported per tensor: the
cosine between the two importance vectors and the relative L2 difference; then
the distribution of both over all tensors and the worst tensors by name.
Used to check that statistics collected on a Q8_0 copy match those of the BF16
model over the same chunks.
"""
import argparse
import json
import sys

import numpy as np


def load(path, gguf):
    r = gguf.GGUFReader(path)
    kv = {}
    for k, f in r.fields.items():
        if k.startswith("imatrix.") and f.types[0].name not in ("STRING", "ARRAY"):
            kv[k] = f.parts[f.data[0]].tolist()[0]
    t = {x.name: x for x in r.tensors}
    out = {}
    for name, x in t.items():
        if not name.endswith(".in_sum2"):
            continue
        base = name[: -len(".in_sum2")]
        s = np.asarray(x.data, dtype=np.float64).reshape(-1)
        c = np.asarray(t[base + ".counts"].data, dtype=np.float64).reshape(-1)
        n = c.size
        s = s.reshape(n, -1)
        out[base] = (s / np.maximum(c, 1.0)[:, None]).reshape(-1), c
    return kv, out


def main():
    """Print the comparison and exit 0."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--gguf-py", required=True)
    ap.add_argument("--json")
    a = ap.parse_args()
    sys.path.insert(0, a.gguf_py)
    import gguf

    ka, ta = load(a.a, gguf)
    kb, tb = load(a.b, gguf)
    print("A", a.a, ka, len(ta), "entries")
    print("B", a.b, kb, len(tb), "entries")
    rows = []
    for name in sorted(set(ta) & set(tb)):
        va, ca = ta[name]
        vb, cb = tb[name]
        if va.shape != vb.shape:
            print("shape differs", name, va.shape, vb.shape)
            continue
        den = np.linalg.norm(va) * np.linalg.norm(vb)
        cos = float(va @ vb / den) if den > 0 else float("nan")
        rel = float(np.linalg.norm(va - vb) / max(np.linalg.norm(va), 1e-30))
        cnt = float(np.abs(ca - cb).max() / max(ca.max(), 1.0))
        rows.append((name, cos, rel, cnt))
    cos = np.array([r[1] for r in rows])
    rel = np.array([r[2] for r in rows])
    cnt = np.array([r[3] for r in rows])
    print(f"common entries {len(rows)}; only in A {len(set(ta) - set(tb))}; only in B {len(set(tb) - set(ta))}")
    print(f"cosine    min {np.nanmin(cos):.6f}  p1 {np.nanpercentile(cos, 1):.6f}  median {np.nanmedian(cos):.6f}")
    print(f"rel. L2   median {np.median(rel):.5f}  p99 {np.percentile(rel, 99):.5f}  max {rel.max():.5f}")
    print(f"count difference (max per entry, relative to the entry's largest count): median {np.median(cnt):.5f}  max {cnt.max():.5f}")
    worst = sorted(rows, key=lambda r: -r[2])[:8]
    for name, c, r, n in worst:
        print(f"  worst  {name:44s} cos {c:.6f}  rel {r:.5f}  count diff {n:.5f}")
    if a.json:
        with open(a.json, "w") as f:
            json.dump({"a": a.a, "b": a.b, "kv_a": ka, "kv_b": kb, "common": len(rows),
                       "cos_min": float(np.nanmin(cos)), "cos_median": float(np.nanmedian(cos)),
                       "rel_median": float(np.median(rel)), "rel_p99": float(np.percentile(rel, 99)), "rel_max": float(rel.max()),
                       "worst": [{"name": w[0], "cos": w[1], "rel": w[2]} for w in worst]}, f, indent=1)


if __name__ == "__main__":
    main()
