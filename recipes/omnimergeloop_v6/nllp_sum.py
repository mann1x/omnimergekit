import json, sys
acc = {}
for ln in open(sys.argv[1]):
    d = json.loads(ln)
    for b, per in d["buckets"].items():
        a = acc.setdefault(b, {})
        for t, (s, n) in per.items():
            x = a.setdefault(t, [0.0, 0]); x[0] += s; x[1] += n
for b in ("all", "role0", "role1", "role2", "role1_p0_4k", "role1_p4_8k", "role1_p8_16k", "role2_p0_4k", "role2_p4_8k", "role2_p8_16k"):
    if b not in acc:
        continue
    a = acc[b]; r = {t: a[t][0] / a[t][1] for t in a}
    print(f"{b:14s} tok {a['1'][1]:7d}  t1 {r['1']:.4f}  t2 {r['2']:.4f} ({r['1']-r['2']:+.4f})  t3 {r['3']:.4f} ({r['1']-r['3']:+.4f})")
