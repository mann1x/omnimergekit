#!/usr/bin/env python3
"""bm-919: sanity check + one-line summary of a model's canary results (HE+ samples, MPE per language, loop screen).

  canary_check.py CANARY_DIR NAME...      prints one row per model; anomalies (empty / fenced / junk HE+ answers,
                                          missing MPE problems) are printed next to the scores
"""
import glob
import json
import sys


def he(d, t="humanevalplus_full_think", label="HE+ think"):
    f = sorted(glob.glob(f"{d}/{t}/**/samples_*.jsonl", recursive=True))
    s = sorted(glob.glob(f"{d}/{t}/**/summary.json", recursive=True))
    if not f or not s:
        return f"{label} missing"
    rows = [json.loads(line) for line in open(f[-1])]; n = len(rows); emp = fence = junk = ok = 0
    for r in rows:
        resp = r["resps"][0][0] if r.get("resps") else ""; filt = r.get("filtered_resps", [""])[0]
        filt = filt[0] if isinstance(filt, list) else filt
        emp += not resp.strip(); fence += "```" in filt; junk += len(resp.strip()) < 5
        ok += bool(r.get("pass@1") or r.get("pass_at_1"))
    sm = json.load(open(s[-1]))
    return (f"{label} {100 * sm['score']:.2f}% ({ok}/{n}) empty {emp} fenced {fence} junk {junk} "
            f"limit {sm.get('code_eval_timeout') or 3.0:g}s sampler {(sm.get('sampler') or {}).get('name')}")


def mpe(d):
    f = sorted(glob.glob(f"{d}/multipl_e_100/**/mpe_result.json", recursive=True))
    if not f:
        return "MPE missing"
    r = json.load(open(f[-1])); langs = r.get("langs") or r.get("per_lang") or {}
    per = " ".join(f"{k} {v.get('n_pass')}/{v.get('n_total')}" for k, v in langs.items())
    sc = r.get("pass_at_1") if r.get("pass_at_1") is not None else r.get("macro")
    return f"MPE100 {100 * sc:.2f}% ({per})" if isinstance(sc, (int, float)) else f"MPE100 ? ({per})"


def loops(d):
    try:
        a = json.load(open(f"{d}/loopscreen/summary.json"))["by_category"]["all"]
    except (OSError, KeyError):
        return "loops missing"
    extra = ""
    for f in sorted(glob.glob(f"{d}/loopscreen_s*/summary.json")):
        b = json.load(open(f))["by_category"]["all"]; extra += f" +{b['loops']}/{b['n']}"
    return f"loops {a['loops']}/{a['n']}{extra} capped {a['capped']} p50 {a['tokens_p50']} tok"


for name in sys.argv[2:]:
    d = f"{sys.argv[1]}/{name}"
    print(f"{name:18s} {he(d)} | {mpe(d)} | {loops(d)}")
    if glob.glob(f"{d}/humanevalplus_full*/**/summary.json", recursive=True):
        for t in sorted({p.split("/")[len(d.split("/"))] for p in glob.glob(f"{d}/humanevalplus_full*/**/summary.json", recursive=True)} - {"humanevalplus_full_think"}):
            print(f"{'':18s}   also {he(d, t, t)}")
