#!/usr/bin/env python3
"""Merge categories from one competence map into another (same model: layers/experts must match). Writes a new file.

  python merge_competence.py --base competence_cybertiel_tc.json --add competence_cyber.json \
      --rename corpus_targeted_cyber=corpus_targeted_cyber_A --out merged.json
"""
import argparse
import json
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--add", required=True)
    ap.add_argument("--rename", action="append", default=[], metavar="OLD=NEW")
    ap.add_argument("--only-suffix", default=None, help="add only categories ending with this (e.g. '@A' = one split half)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    base, add = json.load(open(a.base)), json.load(open(a.add))
    for k in ("num_layers", "num_experts"):
        if base["metadata"][k] != add["metadata"][k]:
            raise SystemExit(f"refuse: {k} differs ({base['metadata'][k]} vs {add['metadata'][k]})")
    ren = dict(x.split("=", 1) for x in a.rename)
    for cat, v in add["categories"].items():
        if a.only_suffix and not cat.endswith(a.only_suffix):
            continue
        new = ren.get(cat, cat)
        if new in base["categories"]:
            raise SystemExit(f"refuse: category {new} already in base")
        base["categories"][new] = v
        base["metadata"].setdefault("categories", []).append(new)
        base["metadata"].setdefault("merged_from", {})[new] = a.add
    json.dump(base, open(a.out, "w"))
    print(json.dumps({"MERGE_DONE": a.out, "categories": list(base["categories"])}))
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
    from omk_provenance import write_sidecar
    write_sidecar(a.out, inputs=[a.base, a.add])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
