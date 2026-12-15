#!/usr/bin/env python3
"""Routing difference between two probes of qwen4_expert_map.py (e.g. reference vs optional kernels).

  python3 probe_diff.py probe_tc.a.npz probe_tc.b.npz

Per sequence: the share of router selections that moved to another expert (0 = identical routing).
"""
import sys

import numpy as np

a, b = np.load(sys.argv[1]), np.load(sys.argv[2])
worst = 0.0
for k in a.files:
    if k not in b.files:
        print("PROBE_DIFF", k, "only in the first")
        continue
    moved = float(np.abs(a[k] - b[k]).sum()) / (2 * float(a[k].sum()))
    worst = max(worst, moved)
    print("PROBE_DIFF", k, f"selections {int(a[k].sum())} moved {moved:.6f}")
print("PROBE_DIFF_WORST", f"{worst:.6f}")
