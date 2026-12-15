#!/usr/bin/env python3
"""Published keep lists of other Qwen4-35B-A3B prunes -> drop maps in our format, to score them like our candidates.

Sources (JSON files fetched from the Hub, see runhost/external_fetch.sh):
  yanauto/Qwen4-27B-A3B-Heretic-REAP-GGUF   reap_pruning_manifest.json  kept_experts{layer: [ids]}   192 kept (rsum,
                                             pruned from an abliterated 35B; expert numbering is the stock one)
  mchen04/Qwen4-35B-A3B-REAP192-8bit-MLX    reap_manifest.json          layers{layer: retained_indices}  192 kept
  barozp/Qwen4-29B-A3B-Pruned-GGUF          keep_l205.json              {layer: [ids]} (+ layer 40 = MTP)  205 kept
  swarmagents/Qwen4-35B-A3B-Bonsai-GGUF     reap192_keep_set.json       keep_layers{layer: [ids]} (+ layer 40 = MTP)
                                             192 kept (reap_blend); its MTP list is written as our "mtp" key

  python3 external_dropmaps.py --src DIR --out DIR      writes X_<name>.json, prints kept counts
"""
import argparse
import json
import sys
from pathlib import Path

E, L = 256, 40


def main(argv=None) -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    src, out = Path(a.src), Path(a.out)
    keeps = {}
    y = json.loads((src / "yanauto.reap_pruning_manifest.json").read_text())
    keeps["X_yanauto_rsum192"] = {str(li): y["kept_experts"][str(li)] for li in range(L)}
    m = json.loads((src / "mchen04.reap_manifest.json").read_text())
    keeps["X_mchen04_reap192"] = {str(li): m["layers"][str(li)]["retained_indices"] for li in range(L)}
    b = json.loads((src / "barozp.keep_l205.json").read_text())
    keeps["X_barozp_keep205"] = {str(li): b[str(li)] for li in range(L)}
    mtp = {}
    sw = src / "swarmagents.reap192_keep_set.json"
    if sw.exists():
        w = json.loads(sw.read_text())["keep_layers"]
        keeps["X_swarm_reap192"] = {str(li): w[str(li)] for li in range(L)}
        mtp["X_swarm_reap192"] = sorted({int(x) for x in w[str(L)]})
    for name, keep in keeps.items():
        drop = {}
        for li in range(L):
            k = sorted({int(x) for x in keep[str(li)]})
            if not k or k[0] < 0 or k[-1] >= E or len(k) != len(keep[str(li)]):
                raise SystemExit(f"{name} layer {li}: bad keep list")
            drop[str(li)] = [e for e in range(E) if e not in set(k)]
        if name in mtp:
            drop["mtp"] = [e for e in range(E) if e not in set(mtp[name])]
        (out / f"{name}.json").write_text(json.dumps(drop))
        n = sorted({len(v) for k, v in drop.items() if k != "mtp"})
        print("EXTERNAL", name, "dropped per layer", n, "-> kept", [E - x for x in n])
    return 0


if __name__ == "__main__":
    sys.exit(main())
