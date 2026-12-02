#!/usr/bin/env python3
"""Score candidate drop maps offline: per category of a tc competence map, the share of routing (tc) on dropped experts.

  python drop_share_eval.py --map competence_code_answers.json --map competence_cybertiel_tc.json \\
     --drop base=drop_map_184e_cybertiel_coder_tc.json --drop w2=drop_map_ans_w2.json --out drop_share.json
Lower = the drop map keeps more of what that category routes to. Categories from every --map are reported (prefix kept).
"""
import argparse
import json
import os


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", action="append", required=True)
    ap.add_argument("--drop", action="append", required=True, metavar="NAME=JSON")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if os.path.exists(a.out):
        raise SystemExit(f"{a.out} exists (never overwrite)")
    drops = {n: json.load(open(p)) for n, p in (s.split("=", 1) for s in a.drop)}
    res = {}
    for mp in a.map:
        cm = json.load(open(mp))
        L = cm["metadata"]["num_layers"]
        for cat, layers in cm["categories"].items():
            tot = sum(e["tc"] for li in range(L) for e in layers[str(li)])
            if not tot:
                continue
            row = {"tc": tot}
            for n, dm in drops.items():
                dropped = sum(e["tc"] for li in range(L) for e in layers[str(li)] if e["id"] in set(dm[str(li)]))
                row[n] = round(100 * dropped / tot, 2)
            res[cat] = row
    names = list(drops)
    json.dump({"maps": a.map, "drops": dict(s.split("=", 1) for s in a.drop), "share_pct": res}, open(a.out, "w"), indent=1)
    print("category".ljust(36) + "".join(n[:10].rjust(11) for n in names))
    for cat, row in sorted(res.items()):
        print(cat[:36].ljust(36) + "".join(f"{row[n]:11.2f}" for n in names))
    overlap = {n: sum(len(set(drops[n][str(li)]) & set(drops[names[0]][str(li)])) for li in range(L)) for n in names}
    print("drop-set overlap with", names[0], overlap, "of", L * len(drops[names[0]]["0"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
