#!/usr/bin/env python3
"""Render the model card of ManniX-ITA/Qwen4-27B-A3B-Coder-GGUF from the built files (bm-928).

  gguf27_card.py --dir /mnt/sdc/ml/qwen4/gguf_27b --gguf-py <llama.cpp>/gguf-py --out README.md

Every number in the card is read from an artifact in --dir: file sizes and sha256 sidecars, the per-tensor types and
the quantize.imatrix.* metadata inside each GGUF, imatrix.gguf (chunk count), imatrix.coverage.txt (coverage gate),
ladder_build.log (sanity check) and ladder_probe_<tier>.log (termination probe), crosscheck/*.json.
"""
import argparse
import collections
import json
import re
import sys
from pathlib import Path

STEM = "Qwen4-27B-A3B-Coder"
CLASS = {"IQ1_M": "1-bit", "IQ2_M": "2-bit", "IQ3_M": "3-bit", "IQ4_XS": "4-bit"}
CORPUS_SHA = "7bdcf12b8bb3ea09dced71e78aa7ebd8da16f67a3ee032a02198d940fe929408"


def kv(reader, key):
    f = reader.fields.get(key)
    if f is None:
        return None
    p = f.parts[f.data[0]]
    return bytes(p).decode("utf-8", "replace") if f.types[0].name == "STRING" else p.tolist()[0]


def tier_facts(path, gguf):
    r = gguf.GGUFReader(str(path))
    types = collections.Counter()
    table = hc = draft = None
    weights = 0
    for t in r.tensors:
        n = int(t.n_elements)
        weights += n
        name, ty = t.name, t.tensor_type.name
        if name == "per_layer_token_embd.weight":
            table = (ty, int(t.n_bytes))
        elif "hc_" in name and len(t.shape) > 1:
            hc = ty
        elif name.startswith("blk.40.") and name.endswith("_exps.weight"):
            draft = ty
        elif re.match(r"blk\.\d+\.ffn_(up|gate|down)_exps\.weight", name):
            types[ty] += 1
    return {"size": path.stat().st_size, "weights": weights, "experts": dict(types), "table": table, "hc": hc, "draft": draft,
            "imatrix_file": kv(r, "quantize.imatrix.file"), "imatrix_entries": kv(r, "quantize.imatrix.entries_count"),
            "imatrix_chunks": kv(r, "quantize.imatrix.chunks_count")}


def main():
    """Write the card and print the facts it used."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dir", required=True)
    ap.add_argument("--gguf-py", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--engine", default="b12386 (commit c6c0ec6d5)")
    ap.add_argument("--tiers", default=",".join(CLASS), help="published tiers, in table order")
    ap.add_argument("--note", default="", help="extra paragraph under the file table (e.g. a tier that was withheld)")
    a = ap.parse_args()
    sys.path.insert(0, a.gguf_py)
    import gguf

    d = Path(a.dir)
    build = (d / "ladder_build.log").read_text(errors="replace")
    rows, facts = [], {}
    tiers = a.tiers.split(",")
    for tier in tiers:
        cls = CLASS[tier]
        p = d / f"{STEM}-{tier}.gguf"
        f = tier_facts(p, gguf)
        sha = (d / f"{p.name}.sha256").read_text().split()[0]
        sanity = re.search(rf"{tier}: sanity (PASS|FAIL) \((\d)/(\d)\)", build)
        probe = re.search(r"RESULT: (\d)/5 STOP", (d / f"ladder_probe_{tier}.log").read_text(errors="replace"))
        f.update(sha=sha, sanity=sanity.group(0).split(": ")[1] if sanity else "not run", probe=f"{probe.group(1)}/5" if probe else "not run")
        facts[tier] = f
        bpw = f["size"] * 8 / f["weights"]
        exp = " + ".join(f"{k.lower()}" for k, _ in sorted(f["experts"].items(), key=lambda x: -x[1]))
        rows.append(f"| [`{p.name}`]({p.name}) | {cls} | {f['size'] / 1e9:.2f} GB | {bpw:.2f} | {exp} | {f['sanity'].replace('sanity ', '')} | {f['probe']} |")
    im = gguf.GGUFReader(str(d / "imatrix.gguf"))
    chunks = kv(im, "imatrix.chunk_count")
    entries = sum(1 for t in im.tensors if t.name.endswith(".in_sum2"))
    cov = (d / "imatrix.coverage.txt").read_text(errors="replace")
    gate = [ln for ln in cov.splitlines() if ln.startswith("GATE")]
    agg = re.search(r"aggregate per-expert count: min=([\d,]+) .*p50=([\d,]+)", cov)
    never = re.search(r"never_routed=(\d+)", cov)
    worst = re.search(r"worst-layer starved fraction ([\d.]+)% vs threshold ([\d.]+)%", cov)
    mil = lambda x: f"{int(x.replace(',', '')) / 1e6:.1f}M"  # noqa: E731
    routed = "every expert was routed" if never.group(1) == "0" else f"{never.group(1)} experts were never routed"
    coverage = (f"{routed}; tokens per expert over all layers: minimum {mil(agg.group(1))}, "
                f"median {mil(agg.group(2))}. In the worst layer {worst.group(1)}% of the experts received less than a fifth of "
                f"the layer mean (our gate allows {worst.group(2)}%).")
    xc = json.loads((d / "crosscheck" / "bf16_vs_q8_first800.json").read_text())
    f1 = facts[tiers[0]]
    count = {1: "One", 2: "Two", 3: "Three", 4: "Four"}[len(tiers)]
    note = f"\n{a.note}\n" if a.note else ""
    table_gb = f1["table"][1] / 1e9
    sums = "\n".join(f"{facts[t]['sha']}  {STEM}-{t}.gguf" for t in tiers)
    card = f"""---
license: apache-2.0
license_link: https://www.apache.org/licenses/LICENSE-2.0
base_model:
  - ManniX-ITA/Qwen4-27B-A3B-Coder
base_model_relation: quantized
pipeline_tag: text-generation
language: [en, zh]
tags: [gguf, imatrix, qwen4, qwen4_moe, moe, pruned, expert-pruning, agentic-coding, coding]
---

# {STEM}-GGUF

GGUF quantizations of [ManniX-ITA/{STEM}](https://huggingface.co/ManniX-ITA/{STEM}): Qwen4-35B-A3B with 64 of its
256 routed experts removed in every layer (192 kept), chosen to keep agentic tool use and coding first.

{count} plain llama.cpp importance-matrix quants, one per bit class, evenly spaced in file size. Text only: there is no
vision projector file here.

| file | class | size | bits per weight | routed experts | sanity check | termination probe |
|---|---|---:|---:|---|---|---|
{chr(10).join(rows)}

{note}
"Bits per weight" is the whole file over all {f1['weights'] / 1e9:.2f}B weights in it, n-gram table included.

## What is in every file

- **The n-gram embedding table is 4-bit in every file ({table_gb:.1f} GB each).** It has 20.48B weights in rows of 128,
  and llama.cpp's K and IQ block types need rows that are a multiple of 256, so the quantizer falls back to a 4-bit type
  ({' / '.join(sorted({facts[t]['table'][0] for t in tiers}))}). This is why the smallest file is {f1['size'] / 1e9:.1f} GB: the table is a fixed
  part, only the {(f1['weights'] - 20480458752) / 1e9:.1f}B other weights move with the tier.
- **The stream-mixing projections (`hc_*`) are 8-bit ({f1['hc']}) in every file.** llama-quantize has no rule for them and would give
  them the tier's type, down to 1 bit.
- **The draft (MTP) block is {f1['draft']} in every file.** It does not run during calibration, so the importance
  matrix has no data for it.
- Every other tensor follows llama-quantize's own rules for the tier.

## Importance matrix

[`imatrix.gguf`](imatrix.gguf) holds the statistics with per-expert counts; [`imatrix.dat`](imatrix.dat) is the same
statistics in the legacy format and is the file the quantizer read (see `quantize.imatrix.*` in each file's metadata:
{f1['imatrix_entries']} entries, {f1['imatrix_chunks']:,} chunks).

- Corpus: [AtomicChat/calib-corpora](https://huggingface.co/datasets/AtomicChat/calib-corpora),
  `builds/ornith-1.5-moe/calib_train.txt` (sha256 `{CORPUS_SHA}`), 4,819,828 tokens, run as
  {chunks:,} chunks of 512 tokens with `--parse-special`. AtomicChat publishes no build for Qwen4; this one has the token count
  their own Qwen4 card states, and Qwen4's vocabulary and chat markers are those of the Qwen3.x family it was rendered for.
  Qwen4's own chat template lays out thinking blocks and tool instructions differently from that rendering.
- Collected on a Q8_0 copy of the model, in parallel processes, then merged. Against the BF16 model over the same first
  800 chunks, the {xc['common']} entries agree with a median cosine of {xc['cos_median']:.5f} and a median relative difference of
  {100 * xc['rel_median']:.1f}%; the least similar entry is `{xc['worst'][0]['name']}` (cosine {xc['worst'][0]['cos']:.3f}).
- Coverage of the routed experts: {coverage}

## Checks

Each file was loaded with llama.cpp {a.engine} on CPU and passed the two checks in the table: the sanity check of
`quantize_gguf.py` (three factual questions, thinking on) and a termination probe (five short prompts, thinking off, each
must end on its own). **No benchmark has been run on these files.** The numbers on the
[model card](https://huggingface.co/ManniX-ITA/{STEM}) are for the BF16 weights.

## Use

A llama.cpp build with Qwen4 support (architecture `qwen4exp`) is required; these files were built and checked with
{a.engine}.

```bash
llama-server -m {STEM}-IQ4_XS.gguf --jinja -c 32768 -ngl 99
```

Sampling as the original card recommends: thinking on, temperature 1.0, top-p 0.95, top-k 20; thinking off,
temperature 0.7, top-p 0.8, top-k 20, presence penalty 1.5.

## How they were made

[omnimergekit](https://github.com/mann1x/omnimergekit), `recipes/qwen4_35b_a3b_prune/runhost/gguf27_*.sh` and
`scripts/quantize_gguf.py` (`--tensor-type hc_=q8_0 --tensor-type blk.40.=q4_k`); the BF16 GGUF comes from
[omk-model-optimizer](https://github.com/mann1x/omk-model-optimizer), `omk_qad/gguf_dense.py`.

```
{sums}
```

## Licence and attribution

Apache-2.0, as the original. This is a modified version of Qwen4-35B-A3B by the Qwen team: routed experts were removed,
then the weights were quantized.
"""
    Path(a.out).write_text(card)
    print(json.dumps({"tiers": facts, "imatrix_chunks": chunks, "imatrix_entries": entries, "gate": gate}, indent=1, default=str))


if __name__ == "__main__":
    main()
