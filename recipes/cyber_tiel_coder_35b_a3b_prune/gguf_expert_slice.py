#!/usr/bin/env python3
"""Drop routed experts directly from a GGUF (Qwen3.5-MoE / qwen35moe layout), no HF round trip.

Same operation as expert_drop_qwen35b.py (router rows + expert axis sliced, MTP head via drop_map["mtp"],
nothing rescaled), done on the packed GGUF tensors: blk.N.ffn_{gate,up,down}_exps (expert = outermost axis) and
blk.N.ffn_gate_inp (F32, expert = outermost axis). Q8_0 quantizes each 32-value block independently with no imatrix,
so slicing a Q8_0 35B must give the same bytes as quantizing the sliced bf16 model. Prove that per source with
--verify-against <shipped 27B Q8_0> --drop-map <its map> (compares every tensor, writes nothing).

Metadata (tokenizer, chat template, names) comes from --meta-from (the shipped 27B GGUF), so the candidate carries the
shipped template; only expert_count is checked/set and general.name overridden.
"""
import argparse, json, re, sys
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--gguf-py", required=True, help="llama.cpp gguf-py dir (version that wrote the inputs)")
ap.add_argument("--src", required=True, help="unpruned GGUF (e.g. 35B Q8_0)")
ap.add_argument("--drop-map", required=True)
ap.add_argument("--meta-from", help="GGUF whose KV metadata is copied (shipped pruned model)")
ap.add_argument("--out")
ap.add_argument("--name", help="general.name for the output")
ap.add_argument("--verify-against", help="compare sliced tensors to this GGUF byte for byte; write nothing")
a = ap.parse_args()
sys.path.insert(0, a.gguf_py)
import gguf  # noqa: E402

raw = json.load(open(a.drop_map))
drop = {int(k): v for k, v in raw.items() if k != "mtp"}
src = gguf.GGUFReader(a.src)
arch = src.fields["general.architecture"].contents()
n_exp = int(src.fields[f"{arch}.expert_count"].contents())
n_blk = int(src.fields[f"{arch}.block_count"].contents())
n_nextn = int(src.fields[f"{arch}.nextn_predict_layers"].contents()) if f"{arch}.nextn_predict_layers" in src.fields else 0
n_main = n_blk - n_nextn
assert sorted(drop) == list(range(n_main)), f"drop map layers {min(drop)}..{max(drop)} != 0..{n_main-1}"
cnt = {len(v) for v in drop.values()}; assert len(cnt) == 1, f"uneven drop counts {cnt}"
k_drop = cnt.pop(); target = n_exp - k_drop
keep = {li: sorted(set(range(n_exp)) - set(v)) for li, v in drop.items()}
mtp = raw.get("mtp", drop[0])
for li in range(n_main, n_blk):
    keep[li] = sorted(set(range(n_exp)) - set(mtp))
assert all(len(v) == target for v in keep.values())
RE = re.compile(r"^blk\.(\d+)\.(ffn_(?:gate|up|down)_exps|ffn_gate_inp)\.weight$")

def sliced(t):
    m = RE.match(t.name)
    if not m:
        return t.data, False
    d = t.data
    assert d.shape[0] == n_exp, f"{t.name}: outer axis {d.shape} != {n_exp}"
    return np.ascontiguousarray(d[keep[int(m.group(1))]]), True

print(f"src {a.src}: {arch} {n_exp} experts, {n_main} main + {n_nextn} nextn blocks -> {target} kept/layer")
if a.verify_against:
    ref = gguf.GGUFReader(a.verify_against)
    rt = {t.name: t for t in ref.tensors}
    assert len(rt) == len(src.tensors), f"tensor count {len(rt)} != {len(src.tensors)}"
    nbad = nsl = 0
    for t in src.tensors:
        d, s = sliced(t); nsl += s; r = rt[t.name]
        same = r.tensor_type == t.tensor_type and r.data.shape == d.shape and np.array_equal(r.data.view(np.uint8).reshape(-1), d.view(np.uint8).reshape(-1))
        if not same:
            nbad += 1; print("DIFF", t.name, t.tensor_type.name, d.shape, r.tensor_type.name, r.data.shape)
    ec = int(ref.fields[f"{arch}.expert_count"].contents())
    print(f"VERIFY tensors={len(src.tensors)} sliced={nsl} differ={nbad} ref_expert_count={ec} (expect {target})")
    print("SLICE_IDENTICAL" if nbad == 0 and ec == target else "SLICE_MISMATCH")
    sys.exit(0 if nbad == 0 and ec == target else 1)

assert a.out and a.meta_from
meta = gguf.GGUFReader(a.meta_from)
assert int(meta.fields[f"{arch}.expert_count"].contents()) == target, "meta-from expert_count != target"
w = gguf.GGUFWriter(a.out, arch=arch, endianess=src.endianess)
for f in meta.fields.values():
    if f.name == "general.architecture" or f.name.startswith("GGUF."):
        continue
    vt = f.types[0]; st = f.types[-1] if vt == gguf.GGUFValueType.ARRAY else None
    v = f.contents()
    if f.name == "general.name" and a.name:
        v = a.name
    w.add_key_value(f.name, v, vt, sub_type=st)
data = []
for t in src.tensors:
    d, _ = sliced(t)
    w.add_tensor_info(t.name, d.shape, d.dtype, d.nbytes, t.tensor_type)
    data.append(t)
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_ti_data_to_file()
for t in data:
    w.write_tensor_data(sliced(t)[0], tensor_endianess=src.endianess)
w.close()
print(f"WROTE {a.out}")
