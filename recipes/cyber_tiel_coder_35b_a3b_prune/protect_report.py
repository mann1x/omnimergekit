#!/usr/bin/env python3
"""Experts we should have protected: where does the 35B's routing mass on what the prunes LOST land? (owner 2026-12-02)

Input: one or more tc competence maps (expert_neuron_analysis_v5_targeted.py --tc-only, corpus mode) of the SOURCE 35B
over build_protect_corpus.py's corpus, and the drop maps of the prunes ({layer: [dropped ids], "mtp": ..}). CPU only.

Categories: map keys `corpus_<bench>` or `corpus_<bench>@<A|B>` (run with --corpus-cat-field bench_half). Halves are
summed for the full category; when both halves exist, every protect decision is re-made per half (noise floor).
Virtual categories (sums of real ones, built from what is present):
  code_delta_<lang> = code_delta_bothfail_<lang> + code_delta_nm_<lang>   code_delta = all code_delta_*
  code_delta_nm = all code_delta_nm_*                                      code_delta_bothfail = all code_delta_bothfail_*
or any `--virtual name=pat1+pat2` (fnmatch globs over real category names).

Measures (p = a category's per-layer routing share, sum_e p = 1; tc counts every token of the row, prompt included):
  drop share      sum of p over the experts a prune dropped (uniform expectation = dropped/E = 72/256 = 28.1 %)
  excess x        p_delta - p_control for a (delta, control) pair; an expert is DELTA-SPECIFIC when x >= --min-x-rel / E,
                  p_delta/p_control >= --min-ratio and p_delta >= --min-rel-share / E
  captured excess share of the positive excess mass sitting on experts a prune dropped
  protect set     per layer, per protect pair: Coder-dropped delta-specific experts by x desc until they hold
                  --cover of the Coder-dropped positive excess (cap --max-per-layer); union over protect pairs.
                  Each expert is tagged nm_kept (Neuromancer kept it) and stable (also selected in BOTH halves).

  python protect_report.py --map competence_protect.json --drop coder=drop_coder.json --drop neuromancer=drop_nm.json \
     --corpus-stats protect_corpus.jsonl.stats.json --out-dir report/
"""
import argparse
import fnmatch
import hashlib
import json
import os
from collections import defaultdict

PROTECT_PAIRS_DEFAULT = ["code_delta=code_agree", "code_delta_c=code_agree", "code_delta_cpp=code_agree",
                         "code_delta_go=code_agree", "code_delta_js=code_agree", "code_delta_py=code_agree",
                         "cyber_mcq_delta=cyber_mcq_agree"]
INFO_PAIRS_DEFAULT = ["code_delta_nm=code_delta_bothfail", "cybench_pass=code_agree+cyber_mcq_agree"]


def load_maps(paths):
    """-> ({cat: {half: [[tc]*E]*L}}, L, E, meta)."""
    cats, L, E, meta = defaultdict(dict), None, None, []
    for p in paths:
        d = json.load(open(p))
        md = d["metadata"]
        L0, E0 = int(md["num_layers"]), int(md["num_experts"])
        if L is not None and (L0, E0) != (L, E):
            raise SystemExit(f"{p}: shape {(L0, E0)} != {(L, E)}")
        L, E = L0, E0
        meta.append({"path": p, "model": md.get("model"), "corpus": md.get("corpus"),
                     "cat_field": md.get("corpus_cat_field"), "sha256_16": hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]})
        for k, layers in d["categories"].items():
            name = k[len("corpus_"):] if k.startswith("corpus_") else k
            base, _, half = name.partition("@")
            half = half or "all"
            if half in cats[base]:
                raise SystemExit(f"category {name} appears twice across --map files")
            tc = [[0] * E0 for _ in range(L0)]
            for li in range(L0):
                for r in layers[str(li)]:
                    tc[li][int(r["id"])] = int(r["tc"])
            cats[base][half] = tc
    return cats, L, E, meta


def add_mat(a, b):
    return [[x + y for x, y in zip(ra, rb)] for ra, rb in zip(a, b)]


def halves_view(cats, L, E):
    """{view: {cat: tc}} for view in full / A / B. A/B exist when any category was split; a category whose rows all
    hashed to one half gets a zero matrix for the other (small categories, e.g. 1-3 rows)."""
    views = {"full": {}}
    have_halves = any({"A", "B"} & set(h) for h in cats.values()) and "all" not in {k for h in cats.values() for k in h}
    if have_halves:
        views["A"], views["B"] = {}, {}
    for c, hs in cats.items():
        tot = None
        for h, m in hs.items():
            tot = m if tot is None else add_mat(tot, m)
        views["full"][c] = tot
        if have_halves:
            z = [[0] * E for _ in range(L)]
            views["A"][c], views["B"][c] = hs.get("A", z), hs.get("B", z)
    return views


def resolve(expr, real, virtual):
    names = []
    for part in expr.split("+"):
        if part in virtual:
            names += virtual[part]
        else:
            m = [c for c in real if fnmatch.fnmatchcase(c, part)]
            names += m
    return sorted(set(names))


def default_virtual(real):
    v = {}
    langs = sorted({c.rsplit("_", 1)[1] for c in real if c.startswith("code_delta_")})
    for lg in langs:
        v[f"code_delta_{lg}"] = [c for c in (f"code_delta_bothfail_{lg}", f"code_delta_nm_{lg}") if c in real]
    for pre in ("code_delta", "code_delta_nm", "code_delta_bothfail"):
        m = [c for c in real if c.startswith(pre + "_") and (pre != "code_delta" or c.split("_")[2] in ("bothfail", "nm"))]
        if m:
            v[pre] = sorted(m)
    return {k: x for k, x in v.items() if x}


def cat_matrix(view, names, L, E):
    m = [[0] * E for _ in range(L)]
    for n in names:
        m = add_mat(m, view[n])
    return m


def shares(m):
    out = []
    for row in m:
        s = sum(row)
        out.append([x / s if s else 0.0 for x in row])
    return out


def drop_share(m, drop, L):
    num = sum(sum(m[li][e] for e in drop[li]) for li in range(L))
    den = sum(sum(m[li]) for li in range(L))
    per = [(sum(m[li][e] for e in drop[li]) / sum(m[li])) if sum(m[li]) else 0.0 for li in range(L)]
    return (num / den if den else 0.0), per


def pair_stats(pd, pc, L, E, min_ratio, min_rel, min_x_rel):
    """per layer: list of (e, x, ratio, p_d, p_c) for delta-specific experts, plus all x."""
    eps = 0.1 / E
    spec, xs = [], []
    for li in range(L):
        row, xr = [], []
        for e in range(E):
            x = pd[li][e] - pc[li][e]
            r = (pd[li][e] + eps) / (pc[li][e] + eps)
            xr.append(x)
            if x >= min_x_rel / E and r >= min_ratio and pd[li][e] >= min_rel / E:
                row.append((e, x, r, pd[li][e], pc[li][e]))
        spec.append(sorted(row, key=lambda t: -t[1]))
        xs.append(xr)
    return spec, xs


def captured(xs, drop, L):
    pos = sum(max(x, 0) for li in range(L) for x in xs[li])
    on = sum(max(xs[li][e], 0) for li in range(L) for e in drop[li])
    return on / pos if pos else 0.0


def protect_layer(spec_l, xs_l, cdrop_l, cover, cap):
    pool = [t for t in spec_l if t[0] in cdrop_l]
    tot = sum(max(xs_l[e], 0) for e in cdrop_l)
    out, acc = [], 0.0
    for t in pool:
        if len(out) >= cap or (tot and acc >= cover * tot):
            break
        out.append(t)
        acc += t[1]
    return out, (acc / tot if tot else 0.0)


def pct(x):
    return f"{100 * x:.1f}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", action="append", required=True)
    ap.add_argument("--drop", action="append", required=True, help="name=path; the FIRST is the prune to protect for")
    ap.add_argument("--corpus-stats", default=None)
    ap.add_argument("--pair", action="append", default=None, help="delta=control (protect pairs); default: the code/mcq set")
    ap.add_argument("--info-pair", action="append", default=None, help="delta=control, reported but not in the protect set")
    ap.add_argument("--virtual", action="append", default=[], help="name=glob+glob")
    ap.add_argument("--min-ratio", type=float, default=1.5)
    ap.add_argument("--min-rel-share", type=float, default=0.5, help="p_delta >= this / E (0.5 = half of uniform)")
    ap.add_argument("--min-x-rel", type=float, default=0.25, help="x >= this / E (0.25 = a quarter of uniform)")
    ap.add_argument("--cover", type=float, default=0.8)
    ap.add_argument("--max-per-layer", type=int, default=16)
    ap.add_argument("--rank-top", type=int, default=8)
    ap.add_argument("--rank-pair", action="append", default=None,
                    help="pairs that get a per-layer ranked-dropped table (default code_delta + cyber_mcq_delta)")
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    a.rank_pair = a.rank_pair or ["code_delta=code_agree", "cyber_mcq_delta=cyber_mcq_agree"]
    if os.path.exists(os.path.join(a.out_dir, "protect_report.md")):
        raise SystemExit(f"{a.out_dir}/protect_report.md exists (never overwrite)")
    os.makedirs(a.out_dir, exist_ok=True)

    cats, L, E, meta = load_maps(a.map)
    views = halves_view(cats, L, E)
    real = sorted(views["full"])
    virtual = default_virtual(real)
    for v in a.virtual:
        k, _, pats = v.partition("=")
        virtual[k] = resolve(pats, real, {})
    drops = {}
    for d in a.drop:
        k, _, p = d.partition("=")
        dm = json.load(open(p))
        drops[k] = [set(int(e) for e in dm[str(li)]) for li in range(L)]
    pnames = list(drops)
    P0 = pnames[0]
    P1 = pnames[1] if len(pnames) > 1 else None
    n_drop = [len(drops[P0][li]) for li in range(L)]
    uniform = sum(n_drop) / (L * E)

    def mat(view, expr):
        names = resolve(expr, real, virtual)
        return (cat_matrix(views[view], names, L, E) if names else None), names

    def usable(pairs):
        out = []
        for pr in pairs:
            d, _, c = pr.partition("=")
            if resolve(d, real, virtual) and resolve(c, real, virtual):
                out.append((d, c))
        return out

    protect_pairs = usable(a.pair or PROTECT_PAIRS_DEFAULT)
    info_pairs = usable(a.info_pair or INFO_PAIRS_DEFAULT)
    stats = json.load(open(a.corpus_stats)) if a.corpus_stats else None

    # ---------- drop share per category
    show = real + sorted(k for k in virtual if k not in real)
    ds = {}
    for c in show:
        m, names = mat("full", c)
        tok = sum(m[0]) / 8 if m else 0
        row = {"members": names, "tokens_routed_l0_div8": int(tok)}
        for pn in pnames:
            tot, per = drop_share(m, drops[pn], L)
            row[pn] = {"total": tot, "per_layer": per}
        if P1:
            both = [drops[P0][li] & drops[P1][li] for li in range(L)]
            tot, per = drop_share(m, both, L)
            row["both"] = {"total": tot, "per_layer": per}
        ds[c] = row

    # ---------- pairs
    def run_pair(view, d, c):
        md, _ = mat(view, d)
        mc, _ = mat(view, c)
        pd, pc = shares(md), shares(mc)
        spec, xs = pair_stats(pd, pc, L, E, a.min_ratio, a.min_rel_share, a.min_x_rel)
        return pd, pc, spec, xs

    pair_out, protect = {}, defaultdict(dict)      # protect[layer][expert] = info
    half_sel = {"A": defaultdict(set), "B": defaultdict(set)}
    for kind, pairs in (("protect", protect_pairs), ("info", info_pairs)):
        for d, c in pairs:
            key = f"{d} vs {c}"
            pd, pc, spec, xs = run_pair("full", d, c)
            rec = {"kind": kind, "delta": d, "control": c, "delta_members": resolve(d, real, virtual),
                   "control_members": resolve(c, real, virtual),
                   "n_delta_specific_per_layer": [len(s) for s in spec],
                   "captured_excess": {pn: captured(xs, drops[pn], L) for pn in pnames},
                   "delta_specific_dropped": {pn: [len([t for t in spec[li] if t[0] in drops[pn][li]]) for li in range(L)]
                                              for pn in pnames},
                   "ranked_dropped": {}, "protect": {}}
            for pn in pnames + (["both"] if P1 else []):
                dset = [drops[P0][li] & drops[P1][li] for li in range(L)] if pn == "both" else drops[pn]
                rec["ranked_dropped"][pn] = [
                    [{"e": e, "p_delta_rel": round(pd[li][e] * E, 3), "x_rel": round(xs[li][e] * E, 3)}
                     for e in sorted(dset[li], key=lambda e: -pd[li][e])[: a.rank_top]] for li in range(L)]
            if kind == "protect":
                for li in range(L):
                    sel, cov = protect_layer(spec[li], xs[li], drops[P0][li], a.cover, a.max_per_layer)
                    rec["protect"][str(li)] = {"experts": [t[0] for t in sel], "covered": round(cov, 3)}
                    for e, x, r, pdv, pcv in sel:
                        info = protect[li].setdefault(e, {"pairs": {}, "nm_kept": (P1 is not None and e not in drops[P1][li])})
                        info["pairs"][key] = {"x_rel": round(x * E, 3), "ratio": round(r, 2), "p_delta_rel": round(pdv * E, 3)}
                for h in ("A", "B"):
                    if h not in views:
                        continue
                    _, _, sh, xh = run_pair(h, d, c)
                    for li in range(L):
                        sel, _ = protect_layer(sh[li], xh[li], drops[P0][li], a.cover, a.max_per_layer)
                        half_sel[h][li] |= {t[0] for t in sel}
            pair_out[key] = rec
    have_halves = "A" in views
    for li, ex in protect.items():
        for e, info in ex.items():
            info["stable"] = (e in half_sel["A"][li] and e in half_sel["B"][li]) if have_halves else None

    # ---------- protect summary
    per_layer = []
    for li in range(L):
        ex = protect.get(li, {})
        per_layer.append({"layer": li, "n": len(ex), "nm_kept": sum(1 for i in ex.values() if i["nm_kept"]),
                          "nm_dropped_too": sum(1 for i in ex.values() if not i["nm_kept"]),
                          "stable": sum(1 for i in ex.values() if i["stable"]) if have_halves else None,
                          "experts": sorted(ex, key=lambda e: -max(p["x_rel"] for p in ex[e]["pairs"].values()))})
    ns = [r["n"] for r in per_layer]
    summary = {"total": sum(ns), "per_layer_min": min(ns), "per_layer_mean": round(sum(ns) / L, 2), "per_layer_max": max(ns),
               "nm_kept_total": sum(r["nm_kept"] for r in per_layer),
               "nm_dropped_too_total": sum(r["nm_dropped_too"] for r in per_layer),
               "stable_total": sum(r["stable"] for r in per_layer) if have_halves else None,
               "keep_slots_note": f"a {E - max(n_drop)}e recipe that forces these in must displace n_l currently-kept "
                                  f"experts in layer l (n_l above); a uniform per-layer reserve needs {max(ns)} slots"}
    if have_halves:
        jac = []
        for li in range(L):
            A_, B_ = half_sel["A"][li], half_sel["B"][li]
            jac.append(len(A_ & B_) / len(A_ | B_) if (A_ | B_) else None)
        js = [j for j in jac if j is not None]
        summary["half_jaccard_mean"] = round(sum(js) / len(js), 3) if js else None
        summary["half_jaccard_per_layer"] = [None if j is None else round(j, 3) for j in jac]

    out_json = {"meta": {"maps": meta, "drops": {d.partition("=")[0]: d.partition("=")[2] for d in a.drop},
                         "num_layers": L, "num_experts": E, "uniform_drop_share": uniform,
                         "params": {k: getattr(a, k) for k in ("min_ratio", "min_rel_share", "min_x_rel", "cover", "max_per_layer")},
                         "protect_for": P0, "halves": have_halves, "virtual": virtual},
                "corpus": stats and {k: stats[k] for k in ("rows", "tokens", "corpus_sha256_16", "per_category", "agree_seed",
                                                           "cweval_sha", "template_sha") if k in stats},
                "drop_share": ds, "pairs": pair_out, "protect_summary": summary,
                "protect_per_layer": per_layer,
                "protect_candidates": {str(li): {str(e): info for e, info in protect[li].items()} for li in sorted(protect)}}
    jp = os.path.join(a.out_dir, "protect_candidates.json")
    with open(jp, "w") as f:
        json.dump(out_json, f, indent=1)

    # ---------- markdown
    md = ["# Experts we should have protected", "",
          f"Source maps: {', '.join(os.path.basename(m['path']) + ' (' + m['sha256_16'] + ')' for m in meta)}  ",
          f"Drop maps: {', '.join(f'{k} = {os.path.basename(v)}' for k, v in out_json['meta']['drops'].items())}  ",
          f"Protect set built for **{P0}**; {L} layers x {E} experts; uniform drop share = {pct(uniform)} %.  ",
          f"Delta-specific: x = p_delta - p_control >= {a.min_x_rel}/E, ratio >= {a.min_ratio}, p_delta >= {a.min_rel_share}/E. "
          f"Protect: cover {a.cover} of the {P0}-dropped positive excess per layer, cap {a.max_per_layer}. "
          f"Split halves: {'yes (A/B by task hash)' if have_halves else 'no (no noise floor)'}.  ",
          "tc counts every token of a row (system prompt + user turn + answer); rel = share x E (1.0 = uniform).", ""]
    if stats:
        md += ["## Corpus", "", f"{stats['rows']} rows, {stats['tokens']} tokens, sha {stats.get('corpus_sha256_16')}, "
               f"agree seed {stats.get('agree_seed')}, CWEval {stats.get('cweval_sha')}, template {stats.get('template_sha')}", "",
               "| category | rows | tokens | rows A/B |", "|---|---:|---:|---|"]
        for c, p in stats["per_category"].items():
            md.append(f"| {c} | {p['rows']} | {p['tokens']} | {p['rows_A']}/{p['rows_B']} |")
        md.append("")
    hdr = "| category | tokens | " + " | ".join(f"{pn} drop %" for pn in pnames) + (" | both %" if P1 else "") + " |"
    md += ["## Share of the 35B's routing mass on DROPPED experts", "", hdr,
           "|---|---:|" + "---:|" * (len(pnames) + (1 if P1 else 0))]
    for c in show:
        r = ds[c]
        md.append(f"| {c}{' (sum)' if c in virtual else ''} | {r['tokens_routed_l0_div8']} | "
                  + " | ".join(pct(r[pn]["total"]) for pn in pnames) + (f" | {pct(r['both']['total'])}" if P1 else "") + " |")
    md.append("")
    main_cats = [c for c in ("code_delta", "code_agree", "cyber_mcq_delta", "cyber_mcq_agree", "cybench_pass") if c in ds] or show[:5]
    md += ["### Per layer (drop share %)", "",
           "| layer | " + " | ".join(f"{c} {pn[:5]}" for c in main_cats for pn in pnames) + " |",
           "|---:|" + "---:|" * (len(main_cats) * len(pnames))]
    for li in range(L):
        md.append(f"| {li} | " + " | ".join(pct(ds[c][pn]["per_layer"][li]) for c in main_cats for pn in pnames) + " |")
    md.append("")
    md += ["## Delta vs control pairs", "",
           "| pair | kind | protect n | delta-specific experts (sum over layers) | " + " | ".join(f"of which {pn}-dropped" for pn in pnames)
           + " | " + " | ".join(f"excess captured by {pn} drops %" for pn in pnames) + " |",
           "|---|---|---:|---:|" + "---:|" * (2 * len(pnames))]
    for key, rec in pair_out.items():
        npr = sum(len(v["experts"]) for v in rec["protect"].values()) if rec["protect"] else "-"
        md.append(f"| {key} | {rec['kind']} | {npr} | {sum(rec['n_delta_specific_per_layer'])} | "
                  + " | ".join(str(sum(rec["delta_specific_dropped"][pn])) for pn in pnames) + " | "
                  + " | ".join(pct(rec["captured_excess"][pn]) for pn in pnames) + " |")
    md += ["", f"(excess captured: share of the pair's positive excess mass on experts that prune dropped; "
           f"uniform = {pct(uniform)} %)", ""]
    md += [f"## Proposed protect set (for {P0})", "",
           f"Total {summary['total']} experts over {L} layers: per layer min {summary['per_layer_min']} / mean "
           f"{summary['per_layer_mean']} / max {summary['per_layer_max']}. "
           + (f"{P1} already kept {summary['nm_kept_total']}; {summary['nm_dropped_too_total']} were dropped by both. " if P1 else "")
           + (f"Stable in both halves: {summary['stable_total']}; mean per-layer half Jaccard {summary.get('half_jaccard_mean')}. "
              if have_halves else "") + summary["keep_slots_note"] + ".", "",
           "`*` = Neuromancer kept it, `s` = selected in both split halves; ordered by max excess.", "",
           "| layer | n | NM kept | dropped by both | " + ("stable | " if have_halves else "") + "experts |",
           "|---:|---:|---:|---:|" + ("---:|" if have_halves else "") + "---|"]
    for r in per_layer:
        li = r["layer"]
        tags = []
        for e in r["experts"]:
            i = protect[li][e]
            tags.append(f"{e}{'*' if i['nm_kept'] else ''}{'s' if i.get('stable') else ''}")
        md.append(f"| {li} | {r['n']} | {r['nm_kept']} | {r['nm_dropped_too']} | " + (f"{r['stable']} | " if have_halves else "")
                  + " ".join(tags) + " |")
    md.append("")
    rank_keys = [k for k in (f"{d} vs {c}" for d, _, c in (r.partition("=") for r in a.rank_pair)) if k in pair_out]
    for key in rank_keys or list(pair_out)[:1]:
        rec = pair_out[key]
        md += [f"## Dropped experts ranked by delta mass: {key}", "",
               f"Top {a.rank_top} per layer as `expert:p_delta_rel/x_rel`.", "",
               "| layer | " + " | ".join(rec["ranked_dropped"]) + " |", "|---:|" + "---|" * len(rec["ranked_dropped"])]
        for li in range(L):
            md.append(f"| {li} | " + " | ".join(" ".join(f"{t['e']}:{t['p_delta_rel']:.2f}/{t['x_rel']:+.2f}" for t in rec["ranked_dropped"][pn][li])
                                                 for pn in rec["ranked_dropped"]) + " |")
        md.append("")
    mp = os.path.join(a.out_dir, "protect_report.md")
    with open(mp, "w") as f:
        f.write("\n".join(md) + "\n")
    print(json.dumps({"PROTECT_REPORT_DONE": mp, "candidates": jp, "protect_total": summary["total"],
                      "per_layer_max": summary["per_layer_max"], "pairs": list(pair_out),
                      "half_jaccard_mean": summary.get("half_jaccard_mean")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
