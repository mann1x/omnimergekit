"""NLL per packed session inside parity windows (MLX T=1 dump), split at <|im_start|>system."""
import json
import numpy as np
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("/mnt/sdc/ml/models/Qwen3.8-27B-Omnimerge-v6")
ref = np.load("/mnt/sdc/ml/bm918_loop/parity_mlx.npz")
P = "/mnt/sdc/omk-model-optimizer/runs/v6_onpolicy/corpus_v1/eval.roles.jsonl"
im = tok.convert_tokens_to_ids("<|im_start|>"); sysid = tok("system", add_special_tokens=False)["input_ids"]
for n, line in enumerate(open(P)):
    if n > 1:
        break
    ids = json.loads(line)["ids"][:4096]; nll = -ref[f"r{n}_t1_nxt"]
    starts = [i for i in range(len(ids) - 1) if ids[i] == im and ids[i + 1:i + 1 + len(sysid)] == sysid]
    ims = sum(1 for t in ids if t == im)
    print(f"row {n}: {len(starts)} system prompts at {starts}, {ims} <|im_start|> total")
    b = starts + [len(ids) - 1]
    for k in range(len(b) - 1):
        seg = nll[b[k]:b[k + 1]]
        print(f"   session {k} pos {b[k]}-{b[k+1]} NLL mean {seg.mean():.2f} median {np.median(seg):.3f} first-200 {seg[:200].mean():.2f}")
