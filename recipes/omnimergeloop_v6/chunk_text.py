import json
import numpy as np
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("/mnt/sdc/ml/models/Qwen3.8-27B-Omnimerge-v6")
ids = json.loads(open("/mnt/sdc/omk-model-optimizer/runs/v6_onpolicy/corpus_v1/eval.roles.jsonl").readline())["ids"][:4096]
nll = -np.load("/mnt/sdc/ml/bm918_loop/parity_mlx.npz")["r0_t1_nxt"]
for s in (3330, 1300):
    print(f"--- pos {s}..{s+60}, NLL per token:")
    print(" ".join(f"{tok.decode([ids[j+1]])!r}:{nll[j]:.1f}" for j in range(s, s + 60)))
