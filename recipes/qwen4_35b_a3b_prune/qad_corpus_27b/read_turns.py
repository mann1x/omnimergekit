"""bm-926: decode generated turns of a corpus part at several points (reading loop suspects)."""
import json
import struct
import sys
import zlib

from tokenizers import Tokenizer

tok = Tokenizer.from_file(sys.argv[1])
seqs, want = sys.argv[2], set(sys.argv[3:])


def bpt(g):
    return len(zlib.compress(struct.pack(f"<{len(g)}I", *g), 6)) / max(1, len(g))


for line in open(seqs):
    if not any(w in line[:200] for w in want):
        continue
    r = json.loads(line)
    if r["id"] not in want:
        continue
    g = r["gen_ids"]
    print("=====", r["id"], "gen", len(g), "finish", r.get("finish"), "| bytes/token per 1024:",
          " ".join(f"{bpt(g[i:i + 1024]):.2f}" for i in range(0, len(g), 1024)))
    for at in (0, len(g) // 4, len(g) // 2, len(g) - 400):
        print(f"  @{at}:", repr(tok.decode(g[at:at + 160], skip_special_tokens=False))[:430])
