#!/usr/bin/env python3
"""Turn a llama.cpp imatrix GGUF (MoE) into a competence-map category, merged into an existing competence map.

The imatrix stores, per expert tensor, `<name>.counts` [1, E] = tokens routed to each expert over the calibration text, and
`<name>.in_sum2` [K, E] = per-expert sum of squared inputs (for ffn_down_exps: the expert's intermediate neurons). That is
the routing-frequency signal `tc` of expert_neuron_analysis + a per-neuron activation map, measured on the imatrix's own
calibration (for Cyber-Tiel: a cyber-weighted text corpus). Written as category `--category` with, per layer/expert,
`tc` = counts (ffn_gate_exps), `wnorm` = sqrt(sum in_sum2 of ffn_down_exps), `neuron_act` = in_sum2 of ffn_down_exps / count.
Main layers 0..L-1; the MTP layer (blk.L) is skipped (make_drop_map --mtp-strategy global uses the main layers).

  python imatrix_to_competence.py --imatrix X.imatrix.gguf --gguf-py <llama.cpp>/gguf-py \
      --competence-map competence_cybertiel_tc.json --category corpus_cyber_imatrix --out competence_cybertiel_tc_cyberimx.json
"""
import argparse
import json
import sys

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--imatrix", required=True)
    ap.add_argument("--gguf-py", required=True)
    ap.add_argument("--competence-map", required=True)
    ap.add_argument("--category", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sys.path.insert(0, a.gguf_py)
    from gguf import GGUFReader
    t = {x.name: np.asarray(x.data, dtype=np.float64) for x in GGUFReader(a.imatrix).tensors}
    comp = json.load(open(a.competence_map))
    L, E = comp["metadata"]["num_layers"], comp["metadata"]["num_experts"]
    if a.category in comp["categories"]:
        raise SystemExit(f"refuse: category {a.category} already in {a.competence_map}")
    cat = {}
    for li in range(L):
        cnt = t[f"blk.{li}.ffn_gate_exps.weight.counts"].reshape(-1)
        s2 = t[f"blk.{li}.ffn_down_exps.weight.in_sum2"].reshape(E, -1)
        if cnt.shape != (E,):
            raise SystemExit(f"blk.{li}: counts shape {cnt.shape} != ({E},)")
        cat[str(li)] = [{"id": e, "tc": float(cnt[e]), "wnorm": float(np.sqrt(s2[e].sum())),
                         "neuron_act": (s2[e] / max(cnt[e], 1.0)).tolist()} for e in range(E)]
    comp["categories"][a.category] = cat
    comp["metadata"].setdefault("categories", []).append(a.category)
    comp["metadata"].setdefault("imatrix_sources", {})[a.category] = a.imatrix
    json.dump(comp, open(a.out, "w"))
    c0 = np.array([x["tc"] for x in cat["0"]])
    print(json.dumps({"IMX_TO_COMP_DONE": a.out, "category": a.category, "layers": L,
                      "L0_counts_min_med_max": [float(c0.min()), float(np.median(c0)), float(c0.max())],
                      "L0_zero_count_experts": int((c0 == 0).sum())}))
    sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2] / "tools"))
    from omk_provenance import write_sidecar
    write_sidecar(a.out, inputs=[a.imatrix, a.competence_map])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
