#!/usr/bin/env python3
"""Copy a GGUF with new general.sampling.* metadata (the recommended sampler llama.cpp reads from the file).

convert_hf_to_gguf.py fills these keys from generation_config.json at conversion; this tool sets them on an existing GGUF
without reconverting. Tensor data is copied byte-for-byte (gguf-py's copy_with_new_metadata, the code behind
gguf_new_metadata.py, which has no flag for these keys). The output is opened exclusively: an existing file is never
overwritten. Only the keys given are set; the others are kept.

  gguf_set_sampling.py IN.gguf OUT.gguf --gguf-py /path/to/llama.cpp/gguf-py \
      --temp 0.8 --top-k 45 --top-p 0.95 --min-p 0 --penalty-last-n 96 --penalty-repeat 1.045
"""
import argparse
import os
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inp")
    ap.add_argument("out")
    ap.add_argument("--gguf-py", required=True, help="llama.cpp gguf-py dir (its scripts/gguf_new_metadata.py is used)")
    ap.add_argument("--temp", type=float)
    ap.add_argument("--top-k", type=int)
    ap.add_argument("--top-p", type=float)
    ap.add_argument("--min-p", type=float)
    ap.add_argument("--penalty-last-n", type=int)
    ap.add_argument("--penalty-repeat", type=float)
    a = ap.parse_args()
    sys.path.insert(0, a.gguf_py)
    sys.path.insert(0, os.path.join(a.gguf_py, "gguf", "scripts"))
    import gguf
    import gguf_new_metadata as gnm

    K = gguf.Keys.General
    T = gguf.GGUFValueType
    want = {K.SAMPLING_TEMP: (T.FLOAT32, a.temp), K.SAMPLING_TOP_K: (T.INT32, a.top_k),
            K.SAMPLING_TOP_P: (T.FLOAT32, a.top_p), K.SAMPLING_MIN_P: (T.FLOAT32, a.min_p),
            K.SAMPLING_PENALTY_LAST_N: (T.INT32, a.penalty_last_n),
            K.SAMPLING_PENALTY_REPEAT: (T.FLOAT32, a.penalty_repeat)}
    new = {k: gnm.MetadataDetails(t, v) for k, (t, v) in want.items() if v is not None}
    if not new:
        sys.exit("no sampling value given")
    if os.path.exists(a.out):
        sys.exit(f"refusing to overwrite {a.out}")
    open(a.out, "x").close()
    reader = gguf.GGUFReader(a.inp, "r")
    arch = reader.get_field(gguf.Keys.General.ARCHITECTURE)
    writer = gguf.GGUFWriter(a.out, arch=arch.contents() if arch else "unknown", endianess=reader.endianess)
    align = reader.get_field(gguf.Keys.General.ALIGNMENT)
    if align is not None:
        writer.data_alignment = int(align.contents())
    gnm.copy_with_new_metadata(reader, writer, new, [])
    out = gguf.GGUFReader(a.out, "r")
    for k in new:
        print("SET", k, out.get_field(k).contents())
    if len(out.tensors) != len(reader.tensors):
        sys.exit(f"tensor count {len(out.tensors)} != {len(reader.tensors)}")
    print("GGUF_SET_SAMPLING_OK", a.out, len(out.tensors), "tensors")


if __name__ == "__main__":
    main()
