#!/usr/bin/env python3
"""bm-919: drop map that minimises the weighted routing share lost per domain (budgeted greedy).

make_drop_map.py ranks experts by a max / sum of per-category RANKS; the measured candidates show the held-out loss
of a domain grows much faster than linearly with the share of its routing that lands on dropped experts (5 % ->
+0.01-0.03 nats, 11-12 % -> +0.3-0.4, 19-25 % -> +0.6-1.0). This tool works on the shares themselves. A domain is a
set of map categories with a weight; in each layer share_d(e) = selections of expert e in the domain / all selections
of the domain. Experts are dropped one at a time, each time the one that adds the least to

    cost = sum_d  weight_d * lost_d ** power          lost_d = sum of share_d over the dropped experts

power 1 = plain weighted share (drops the lowest weighted-share experts); power 2 (default) also evens the loss out:
a domain that has already lost a lot becomes expensive to cut further, in proportion to its weight. The MTP head gets
the 'global' rule of make_drop_map.py (lowest importance summed over the layers, importance = weighted share).

  share_drop_map.py --competence-map competence_cats.json --drop-count 64 \
      --domain 'agentic=4:^agentic_gen$' --domain 'code=4:^code_' --domain 'science=0.25:^p1_science$' ... -o OUT.json
Categories matched by no --domain form the domain 'rest' with --rest-weight (default 1.0).
"""
import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "qwen3_6_35b_a3b_prune"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from make_drop_map import raw_per_cat_layer  # noqa: E402
from omk_provenance import write_sidecar  # noqa: E402


def greedy_layer(shares: list[list[float]], w: list[float], n_drop: int, power: float) -> tuple[list[int], list[float]]:
    """shares[d][e]; returns (dropped expert ids, lost share per domain)."""
    n_dom, n_exp = len(shares), len(shares[0])
    lost = [0.0] * n_dom; alive = set(range(n_exp)); dropped = []
    for _ in range(n_drop):
        best, best_cost = None, None
        for e in sorted(alive):
            cost = sum(w[d] * ((lost[d] + shares[d][e]) ** power - lost[d] ** power) for d in range(n_dom))
            if best_cost is None or cost < best_cost:
                best, best_cost = e, cost
        alive.discard(best); dropped.append(best)
        for d in range(n_dom):
            lost[d] += shares[d][best]
    return sorted(dropped), lost


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--competence-map", required=True)
    ap.add_argument("--drop-count", type=int, required=True)
    ap.add_argument("--domain", action="append", default=[], metavar="NAME=WEIGHT:REGEX")
    ap.add_argument("--rest-weight", type=float, default=1.0)
    ap.add_argument("--power", type=float, default=2.0)
    ap.add_argument("--score", choices=["tc", "wsum"], default="tc",
                    help="share of selections (tc) or of gate weight (wsum)")
    ap.add_argument("-o", "--output", required=True)
    a = ap.parse_args()
    cm = json.load(open(a.competence_map)); md = cm["metadata"]
    n_layers, n_exp = int(md["num_layers"]), int(md["num_experts"]); cats = list(cm["categories"])
    if a.score == "tc":
        raw = raw_per_cat_layer(cm, cats, n_layers, n_exp, "tc")
    else:  # gate weight the expert received (qwen4_map_export.py writes it as "wsum")
        raw = {c: {li: [0.0] * n_exp for li in range(n_layers)} for c in cats}
        for c in cats:
            for li in range(n_layers):
                for x in cm["categories"][c][str(li)]:
                    raw[c][li][int(x["id"])] = float(x["wsum"])
    doms, used = [], set()
    for spec in a.domain:
        name, rest = spec.split("=", 1); weight, rx = rest.split(":", 1)
        m = [c for c in cats if re.search(rx, c) and c not in used]
        if not m:
            raise SystemExit(f"--domain {name}: regex {rx!r} matches no (unclaimed) category; available: {cats}")
        used.update(m); doms.append((name, float(weight), m))
    left = [c for c in cats if c not in used]
    if left:
        doms.append(("rest", a.rest_weight, left))
    w = [d[1] for d in doms]
    drop, mean_lost, glob = {}, [0.0] * len(doms), [0.0] * n_exp
    for li in range(n_layers):
        shares = []
        for _, _, m in doms:
            tot = [sum(float(raw[c][li][e]) for c in m) for e in range(n_exp)]; s = sum(tot)
            if s <= 0:
                raise SystemExit(f"layer {li}: domain {m} has no selections in the map")
            shares.append([t / s for t in tot])
        ids, lost = greedy_layer(shares, w, a.drop_count, a.power)
        drop[str(li)] = ids
        for d in range(len(doms)):
            mean_lost[d] += lost[d] / n_layers
        for e in range(n_exp):
            glob[e] += sum(w[d] * shares[d][e] for d in range(len(doms)))
    drop["mtp"] = sorted(sorted(range(n_exp), key=lambda e: (glob[e], e))[:a.drop_count])
    json.dump(drop, open(a.output, "w"))
    write_sidecar(a.output, inputs=[a.competence_map])
    print(f"[share_drop_map] L={n_layers} E={n_exp} drop {a.drop_count}/layer power {a.power:g} score {a.score} -> {a.output}")
    print("[share_drop_map] share lost on the map (mean over layers): "
          + "  ".join(f"{n} w={wt:g} {100 * x:.1f}%" for (n, wt, _), x in zip(doms, mean_lost)))


if __name__ == "__main__":
    main()
