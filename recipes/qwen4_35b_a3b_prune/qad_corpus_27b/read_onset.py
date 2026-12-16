"""bm-926: per-128-token compressed size and distinct ids around a loop onset, with decoded text (manual cuts)."""
import json
import struct
import sys
import zlib

from tokenizers import Tokenizer

tok = Tokenizer.from_file(sys.argv[1])
seqs = sys.argv[2]
want = {}
for spec in sys.argv[3:]:
    i, a, b = spec.rsplit(":", 2)
    want[i] = (int(a), int(b))
for line in open(seqs):
    if not any(w in line[:200] for w in want):
        continue
    r = json.loads(line)
    if r["id"] not in want:
        continue
    g = r["gen_ids"]
    a, b = want[r["id"]]
    print("=====", r["id"], "gen", len(g))
    for i in range(a, b, 128):
        w = g[i:i + 128]
        bpt = len(zlib.compress(struct.pack(f"<{len(w)}I", *w), 6)) / len(w)
        print(f"  @{i} bytes/token {bpt:.2f} distinct {len(set(w))}:", repr(tok.decode(w, skip_special_tokens=False))[:330])
