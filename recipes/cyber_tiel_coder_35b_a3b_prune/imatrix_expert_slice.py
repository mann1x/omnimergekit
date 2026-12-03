#!/usr/bin/env python3
"""Slice a llama-imatrix GGUF computed on the unpruned 256-expert model to a pruned model's kept experts.

Same keep rule as gguf_expert_slice.py / expert_drop_qwen35b.py: per main layer keep = sorted(range(n_exp) - drop[l]),
MTP layers use drop_map["mtp"] (default drop[0]). For blk.N.ffn_{gate,up,down}_exps.weight the in_sum2 [n_exp, d] and
counts [n_exp, 1] rows are sliced (expert = outermost axis); every other entry (router ffn_gate_inp in_sum2 is per
input dim, attention, shared expert, ssm) is copied unchanged. KV metadata (general.type, imatrix.*) is copied.
--check-model: per-tensor shape check against the pruned model GGUF (every imatrix entry must name a weight there, the
in_sum2 width must equal the weight's input dim, the expert axis must equal the model's expert count). Exit 0 = ok.
Owner 2026-12-02: the Neuromancer stock quants use the Cyber-Tiel imatrix, sliced with its own drop map.
"""
import argparse
import json
import re
import sys

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True)
ap.add_argument("--drop-map", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--check-model", required=True)
ap.add_argument("--gguf-py", required=True)
a = ap.parse_args()
sys.path.insert(0, a.gguf_py)
import gguf  # noqa: E402

raw = json.load(open(a.drop_map))
drop = {int(k): v for k, v in raw.items() if k != "mtp"}
model = gguf.GGUFReader(a.check_model)
arch = model.fields["general.architecture"].contents()
m_exp = int(model.fields[f"{arch}.expert_count"].contents())
n_blk = int(model.fields[f"{arch}.block_count"].contents())
src = gguf.GGUFReader(a.src)
n_exp = {t.data.shape[0] for t in src.tensors if t.name.endswith("_exps.weight.counts")}
assert len(n_exp) == 1, n_exp
n_exp = n_exp.pop()
keep = {li: sorted(set(range(n_exp)) - set(v)) for li, v in drop.items()}
mtp = raw.get("mtp", drop[0])
for li in range(max(drop) + 1, n_blk):
    keep[li] = sorted(set(range(n_exp)) - set(mtp))
assert all(len(v) == m_exp for v in keep.values()), f"keep sizes {sorted({len(v) for v in keep.values()})} != model {m_exp}"
RE = re.compile(r"^blk\.(\d+)\.ffn_(?:gate|up|down)_exps\.weight\.(in_sum2|counts)$")

w = gguf.GGUFWriter(a.out, arch="imatrix")
w.kv_data[0].pop("general.architecture", None)  # llama-imatrix files carry no architecture KV
for k, f in src.fields.items():
    if k.startswith("GGUF."):
        continue
    if k == "imatrix.datasets":
        w.add_array(k, [str(x) for x in f.contents()])
    elif k == "imatrix.chunk_count" or k == "imatrix.chunk_size":
        w.add_uint32(k, int(f.contents()))
    elif k == "general.type":
        w.add_string(k, f.contents())
    else:
        sys.exit(f"unhandled KV {k}")
weights = {t.name: t for t in model.tensors}
bad, n_sliced = [], 0
for t in src.tensors:
    d = np.array(t.data)
    m = RE.match(t.name)
    if m:
        d = np.ascontiguousarray(d[keep[int(m.group(1))]])
        n_sliced += 1
    wname = t.name.rsplit(".", 1)[0]
    wt = weights.get(wname)
    if wt is None:
        bad.append(f"{t.name}: no weight {wname} in model")
    elif t.name.endswith(".in_sum2"):
        in_dim = int(wt.shape[0])
        exp_ok = (d.ndim == 1) or (d.shape[0] == m_exp and int(wt.shape[-1]) == m_exp)
        if d.shape[-1] != in_dim or not exp_ok:
            bad.append(f"{t.name}: imatrix {d.shape} vs weight {tuple(int(x) for x in wt.shape)}")
    w.add_tensor(t.name, d, raw_dtype=gguf.GGMLQuantizationType.F32)
print(f"entries {len(src.tensors)} sliced {n_sliced} n_exp {n_exp}->{m_exp} shape_errors {len(bad)}")
for b in bad[:20]:
    print("  ", b)
if bad:
    sys.exit(1)
w.write_header_to_file()
w.write_kv_data_to_file()
w.write_tensors_to_file()
w.close()
print("wrote", a.out)
