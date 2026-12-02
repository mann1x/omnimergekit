import json, sys
d = json.load(open(sys.argv[1]))["share_pct"]
names = [k for k in next(iter(d.values())) if k != "tc"]
def wavg(cs, n):
    t = sum(d[c]["tc"] for c in cs); return sum(d[c][n] * d[c]["tc"] for c in cs) / t
G = ["corpus_gsm8k", "corpus_ifeval", "corpus_arc_challenge", "corpus_math500", "corpus_aime2024", "corpus_gpqa_diamond", "corpus_mbpp", "corpus_humaneval"]
CB = [c for c in d if c.startswith("corpus_ans_code") and c.endswith("@B")]
DE = [c for c in d if c.startswith("corpus_code_delta")]
print(f"{'map':14s} {'code@B':>7s} {'delta':>6s} {'cyb@B':>6s} {'generic':>7s} {'gpqa':>5s} {'lcb':>5s}")
for n in names:
    gen = sum(d[c][n] for c in G) / len(G)
    print(f"{n:14s} {wavg(CB,n):7.2f} {wavg(DE,n):6.2f} {d['corpus_cybench_pass@B'][n]:6.2f} {gen:7.2f} {d['corpus_gpqa_diamond'][n]:5.2f} {d['corpus_targeted_lcb'][n]:5.2f}")
