"""Are corpus_v1 eval windows the canonical v6 tokenization of their own text? (re-tokenize decoded text, compare)."""
import json, sys
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("/mnt/sdc/ml/models/Qwen3.8-27B-Omnimerge-v6")
P = "/mnt/sdc/omk-model-optimizer/runs/v6_onpolicy/corpus_v1/eval.roles.jsonl"
for n, line in enumerate(open(P)):
    if n >= int(sys.argv[1]):
        break
    r = json.loads(line); ids = r["ids"][:4096]; role = r.get("role", [])[:4096]
    re_ids = tok(tok.decode(ids), add_special_tokens=False)["input_ids"]
    same = 0
    while same < min(len(ids), len(re_ids)) and ids[same] == re_ids[same]:
        same += 1
    print(f"row {n} id={r.get('id','?')} len {len(ids)} retok {len(re_ids)} first_diff_at {same} "
          f"scored {sum(1 for x in role if x > 0)} keys {sorted(r)[:6]}")
    if n == 0 and same < len(ids):
        print("   corpus :", [tok.decode([t]) for t in ids[same - 3:same + 8]])
        print("   canon  :", [tok.decode([t]) for t in re_ids[same - 3:same + 8]])
