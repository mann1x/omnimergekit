#!/usr/bin/env python3
"""Tensor-level identity of two GGUFs: same names, shapes, types and data bytes (metadata KV may differ).
Used to prove a release HF folder reproduces the evaluated (expert-sliced) GGUF. Exit 0 = identical."""
import hashlib
import sys

from gguf import GGUFReader


def table(path):
    r = GGUFReader(path)
    return {t.name: (tuple(int(x) for x in t.shape), int(t.tensor_type), hashlib.sha256(t.data.tobytes()).hexdigest())
            for t in r.tensors}


a, b = table(sys.argv[1]), table(sys.argv[2])
only_a, only_b = sorted(set(a) - set(b)), sorted(set(b) - set(a))
diff = sorted(n for n in set(a) & set(b) if a[n] != b[n])
same = len(set(a) & set(b)) - len(diff)
print(f"tensors a={len(a)} b={len(b)} identical={same} differ={len(diff)} only_a={len(only_a)} only_b={len(only_b)}")
for n in (diff + only_a + only_b)[:20]:
    print("  ", n, a.get(n, "-")[:2], b.get(n, "-")[:2])
sys.exit(0 if not diff and not only_a and not only_b else 1)
