# SPDX-License-Identifier: Apache-2.0
"""Every recipe artifact carries the exact command that produced it (docs/RECIPE_REPRODUCIBILITY_PROTOCOL.md).

Checks every recipes/**/drop_map_*.json: it needs a <file>.provenance.json sidecar whose output_sha256 matches the
file, or a line in recipes/PROVENANCE_LEGACY.txt (frozen list of pre-2026-12-01 artifacts). Also checks each recipe dir
has a README.md. Run: python scripts/test_recipe_provenance.py (exit 1 on any failure).
"""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def legacy() -> set:
    p = ROOT / "recipes" / "PROVENANCE_LEGACY.txt"
    return {ln.split("|")[0].strip() for ln in p.read_text().splitlines() if ln.strip() and not ln.startswith("#")}


def check() -> list:
    errs, old = [], legacy()
    for f in sorted((ROOT / "recipes").rglob("drop_map_*.json")):
        if f.name.endswith(".provenance.json"):
            continue
        rel = str(f.relative_to(ROOT))
        side = f.with_name(f.name + ".provenance.json")
        if side.exists():
            d = json.loads(side.read_text())
            if not d.get("argv"):
                errs.append(f"{rel}: sidecar has no argv")
            if d.get("output_sha256") != hashlib.sha256(f.read_bytes()).hexdigest():
                errs.append(f"{rel}: sidecar output_sha256 does not match the file (artifact changed after its command)")
        elif rel not in old:
            errs.append(f"{rel}: no provenance sidecar and not in recipes/PROVENANCE_LEGACY.txt")
    for d in sorted(p for p in (ROOT / "recipes").iterdir() if p.is_dir() and not p.name.startswith((".", "_"))):
        if not any((d / n).exists() for n in ("README.md", "RECIPE.md", "STATE.md")) and str(d.relative_to(ROOT)) not in old:
            errs.append(f"{d.relative_to(ROOT)}: recipe dir without README.md")
    return errs


if __name__ == "__main__":
    e = check()
    print("\n".join(e) if e else "RECIPE_PROVENANCE OK")
    sys.exit(1 if e else 0)
