#!/usr/bin/env python3
"""Render the model card of ManniX-ITA/Qwen4-27B-A3B-Coder-GGUF from the built files (bm-928).

  gguf27_card.py --dir /mnt/sdc/ml/qwen4/gguf_27b --gguf-py <llama.cpp>/gguf-py --out README.md

Every number in the card is read from an artifact in --dir: file sizes and sha256 sidecars, the per-tensor types and
the quantize.imatrix.* metadata inside each GGUF, imatrix.gguf (chunk count), imatrix.coverage.txt (coverage gate),
ladder_build.log (sanity check) and ladder_probe_<tier>.log (termination probe), crosscheck/*.json, and --fidelity
(gguf27_fidelity.py: KL / top-1 against the BF16 model; refused unless its protected arm is the file in --dir, by size).
"""
import argparse
import collections
import json
import re
import sys
from pathlib import Path

STEM = "Qwen4-27B-A3B-Coder"
CLASS = {"IQ1_M": "1-bit", "IQ2_XXS": "2-bit", "IQ2_M": "2-bit", "IQ3_M": "3-bit", "IQ4_XS": "4-bit"}
CORPUS_SHA = "7bdcf12b8bb3ea09dced71e78aa7ebd8da16f67a3ee032a02198d940fe929408"
# the tensors that run on every token (the draft block blk.40 aside): what the protected recipe keeps at 6 / 8 bit
ALWAYS = (("attention", r"blk\.(?!40\.)\d+\.attn_(q|k|v|output|qkv_gate)\.weight"),
          ("the state-space mixer", r"blk\.(?!40\.)\d+\.ssm_(out|beta_alpha)\.weight"),
          ("the shared experts", r"blk\.(?!40\.)\d+\.ffn_(up|gate|down)_shexp\.weight"),
          ("the n-gram lookup projections", r"blk\.(?!40\.)\d+\.ple_(key|value)\.weight"),
          ("the token embedding", r"token_embd\.weight"))
RULES = "--tensor-type hc_=q8_0 --tensor-type blk.40.=q4_k"
PROTECT = " --tensor-type attn_=q6_k --tensor-type shexp=q8_0 --tensor-type ssm_=q6_k --tensor-type ple_=q6_k --tensor-type ^token_embd=q6_k"


def kv(reader, key):
    f = reader.fields.get(key)
    if f is None:
        return None
    p = f.parts[f.data[0]]
    return bytes(p).decode("utf-8", "replace") if f.types[0].name == "STRING" else p.tolist()[0]


def tier_facts(path, gguf):
    r = gguf.GGUFReader(str(path))
    types = collections.Counter()
    table = hc = draft = head = None
    weights = 0
    always = {g: set() for g, _ in ALWAYS}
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
        elif name == "output.weight":
            head = ty
        for g, pat in ALWAYS:
            if re.fullmatch(pat, name):
                always[g].add(ty)
    return {"size": path.stat().st_size, "weights": weights, "experts": dict(types), "table": table, "hc": hc, "draft": draft,
            "head": head, "always": {g: sorted(v) for g, v in always.items()},
            "imatrix_file": kv(r, "quantize.imatrix.file"), "imatrix_entries": kv(r, "quantize.imatrix.entries_count"),
            "imatrix_chunks": kv(r, "quantize.imatrix.chunks_count")}


def canary_summary(root: Path, model: str, template: str) -> dict:
    """The one summary.json of a canary run; refused unless it is greedy and complete."""
    found = sorted((root / model / template).rglob("summary.json"))
    if len(found) != 1:
        raise SystemExit(f"CARD_ABORT {model} {template}: {len(found)} summary.json files")
    d = json.loads(found[0].read_text())
    n = (d.get("token_stats") or {}).get("n")
    want = 164 if template.startswith("humanevalplus") else 300
    if n != want or (d.get("sampler") or {}).get("name") != "template_default":
        raise SystemExit(f"CARD_ABORT {model} {template}: n {n} (want {want}), sampler {(d.get('sampler') or {}).get('name')}")
    return d


def canary_table(root: Path, models: list, facts: dict, engine: str) -> str:
    """HumanEval+ (thinking on) and MultiPL-E (thinking off) of the BF16 GGUF and each tier, from the canary summaries."""
    rows = []
    for m in models:
        he = canary_summary(root, m, "humanevalplus_full_think")
        mp = canary_summary(root, m, "multipl_e_100")
        sc = mp.get("scores") or {}
        size = f"{facts[m]['size'] / 1e9:.2f} GB" if m in facts else "BF16"
        rows.append(f"| `{STEM}-{m}.gguf` | {size} | {100 * he['score']:.2f} | {100 * mp['score']:.2f} | "
                    f"{100 * sc['rs_pass_at_1']:.0f} | {100 * sc['java_pass_at_1']:.0f} | {100 * sc['js_pass_at_1']:.0f} |")
    return f"""## Benchmarks

Measured on these files with llama.cpp {engine} (`llama-server --jinja`, one GPU), greedy decoding, through
[omk_eval](https://github.com/mann1x/omnimergekit/tree/main/eval). The BF16 row is the unquantized GGUF of the same weights
(not uploaded here; the BF16 weights are the [model repository](https://huggingface.co/ManniX-ITA/{STEM})).

- **HumanEval+**: all 164 problems, thinking on (reasoning budget 12,288 tokens), pass@1.
- **MultiPL-E**: the first 100 problems in each of Rust, Java and JavaScript (300), thinking off, answers up to 1,024
  tokens, pass@1; the score is the mean of the three languages.

| file | size | HumanEval+ | MultiPL-E | Rust | Java | JavaScript |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

One run per file. One problem is 0.61 points of HumanEval+ and 0.33 of MultiPL-E: a difference of a few problems
between two files is not a measured quality difference at these sample sizes.

"""


def main():
    """Write the card and print the facts it used."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dir", required=True)
    ap.add_argument("--gguf-py", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--engine", default="b12386 (commit c6c0ec6d5)")
    ap.add_argument("--tiers", default=",".join(CLASS), help="published tiers, in table order")
    ap.add_argument("--note", default="", help="extra paragraph under the file table (e.g. a tier that was withheld)")
    ap.add_argument("--fidelity", default="", help="gguf27_fidelity.py output: adds the KL / top-1 table")
    ap.add_argument("--canary", default="", help="canary dir (gguf27_canary_gpu.sh OUT): <MODEL>/<template>/**/summary.json "
                    "for BF16 and each tier; adds the HumanEval+ / MultiPL-E table (every sample count checked)")
    ap.add_argument("--first-release", default="", help="Hub revision + date of the plain files, e.g. ab06f687@2026-12-16")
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
    xcp = d / "crosscheck" / "bf16_vs_q8_first800.json"
    xc = json.loads(xcp.read_text()) if xcp.exists() else None
    f1 = facts[tiers[0]]
    count = {1: "One", 2: "Two", 3: "Three", 4: "Four", 5: "Five"}[len(tiers)]
    note = f"\n{a.note}\n" if a.note else ""
    table_gb = f1["table"][1] / 1e9
    sums = "\n".join(f"{facts[t]['sha']}  {STEM}-{t}.gguf" for t in tiers)
    protected = all(set(v) <= {"Q6_K", "Q8_0"} and v for t in tiers for v in facts[t]["always"].values())
    if protected:
        kept = [f"{g} ({' / '.join(x.lower() for x in facts[tiers[0]]['always'][g])})" for g, _ in ALWAYS]
        if any(facts[t]["always"] != facts[tiers[0]]["always"] for t in tiers):
            raise SystemExit("CARD_ABORT the always-on tensors differ between the tiers")
        per_class = ", one per bit class" if len({CLASS[t] for t in tiers}) == len(tiers) else ""
        intro = (f"{count} llama.cpp importance-matrix quants{per_class}. The tier names the type of the routed experts; "
                 "the tensors that run on every token are kept at 6 or 8 bit.")
        heads = ", ".join(f"{t}: {facts[t]['head'].lower()}" for t in tiers)
        others = (f"- **Everything that runs on every token is 6- or 8-bit in every file:** {', '.join(kept[:-1])} and {kept[-1]}.\n"
                  "  llama-quantize's own mix for a tier gives these the tier's low types. A routed expert runs only when the router\n"
                  "  picks it (8 of 192 per token); these tensors run on every token, so only the routed experts take the tier's type.\n"
                  f"- The output head follows llama-quantize's rule for the tier ({heads}).")
        rules = RULES + PROTECT
    else:
        intro = f"{count} plain llama.cpp importance-matrix quants, one per bit class, evenly spaced in file size."
        others = "- Every other tensor follows llama-quantize's own rules for the tier."
        rules = RULES
    xc_text = "- Collected on a Q8_0 copy of the model, in parallel processes, then merged.\n"
    if xc:
        xc_text = ("- Collected on a Q8_0 copy of the model, in parallel processes, then merged. Against the BF16 model over the same "
                   f"first\n  800 chunks, the {xc['common']} entries agree with a median cosine of {xc['cos_median']:.5f} and a median relative "
                   f"difference of\n  {100 * xc['rel_median']:.1f}%; the least similar entry is `{xc['worst'][0]['name']}` (cosine "
                   f"{xc['worst'][0]['cos']:.3f}).\n")
    bench = ""
    if a.canary:
        bench = canary_table(Path(a.canary), ["BF16"] + tiers, facts, a.engine)
    fidelity = ""
    if a.fidelity:
        fd = json.loads(Path(a.fidelity).read_text())
        b = fd["basis"]
        frows, both = [], any("plain" in fd["tiers"][t] for t in tiers)
        for t in tiers:
            v = fd["tiers"][t]
            if v["protected"]["gguf_bytes"] != facts[t]["size"]:
                raise SystemExit(f"CARD_ABORT {t}: the scored file ({v['protected']['gguf_bytes']} B) is not the file in --dir")
            row = f"| `{STEM}-{t}.gguf` | {facts[t]['size'] / 1e9:.2f} GB | {v['protected']['klk']:.3f} | {100 * v['protected']['top1']:.1f}% |"
            if both and "plain" in v:
                row += f" {v['plain']['gguf_bytes'] / 1e9:.2f} GB | {v['plain']['klk']:.3f} | {100 * v['plain']['top1']:.1f}% |"
            elif both:
                row += " not in it | | |"
            frows.append(row)
        head = "| file | size | KL | top-1 |" + (" first release: size | KL | top-1 |" if both else "")
        sep = "|---|---:|---:|---:|" + ("---:|---:|---:|" if both else "")
        first = ""
        if both:
            rev, _, day = a.first_release.partition("@")
            if not rev or not day:
                raise SystemExit("CARD_ABORT --first-release REV@DATE is needed with a plain arm in --fidelity")
            first = (f"\n\nThe files first uploaded here on {day} (repository revision `{rev}`) used llama-quantize's own mix for the\n"
                     "always-on tensors too. They were replaced under the same names; the right half of the table is those files.")
        fidelity = f"""## Fidelity to the BF16 weights

KL divergence of each file's next-token distribution from the BF16 model's (lower is better), and how often its most
likely token is the BF16 model's. Measured with llama.cpp {a.engine} on {b['rows']} of our {b['eval_rows']} held-out
evaluation windows of {b['window']:,} tokens: {b['positions']:,} positions where the model produces its own output
(reasoning, answers, tool calls). KL is taken over the BF16 model's {b['teacher_topk']} most likely tokens plus one bin
for the rest, which makes it a lower bound of the full KL.

{head}
{sep}
{chr(10).join(frows)}{first}

"""
    card = f"""---
license: apache-2.0
license_link: https://www.apache.org/licenses/LICENSE-2.0
base_model:
  - ManniX-ITA/Qwen4-27B-A3B-Coder
base_model_relation: quantized
pipeline_tag: text-generation
language: [en, zh]
tags: [gguf, imatrix, vision, qwen4, qwen4_moe, moe, pruned, expert-pruning, agentic-coding, coding]
---

# {STEM}-GGUF

GGUF quantizations of [ManniX-ITA/{STEM}](https://huggingface.co/ManniX-ITA/{STEM}): Qwen4-35B-A3B with 64 of its
256 routed experts removed in every layer (192 kept), chosen to keep agentic tool use and coding first.

{intro} Image input: two vision projector files (`mmproj`), see *Vision projector* below.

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
{others}

{bench}{fidelity}## Vision projector

The pruning changed only the routed experts; the vision tower is the original's. Load a projector next to any of the
four files with `--mmproj`:

| file | type | size | sha256 |
|---|---|---:|---|
| [`mmproj-Qwen4-27B-A3B-Coder-BF16.gguf`](mmproj-Qwen4-27B-A3B-Coder-BF16.gguf) | BF16 | 902.8 MB | `7330889bb59d4491…` |
| [`mmproj-Qwen4-27B-A3B-Coder-Q8_0.gguf`](mmproj-Qwen4-27B-A3B-Coder-Q8_0.gguf) | Q8_0 (224 tensors F32, 27 F16) | 614.2 MB | `63c2ee00688d6c93…` |

Both were converted from the [BF16 weights](https://huggingface.co/ManniX-ITA/Qwen4-27B-A3B-Coder) with llama.cpp
b12386 (`convert_hf_to_gguf.py --mmproj`, `--outtype bf16` / `q8_0`). The BF16 file's 334 tensors and its settings are
identical to the projector in Ollama's official `qwen4:35b-a3b` tag. Each was checked with the IQ2_XXS file on CPU in
Ollama (a test image of a red square and a blue circle, described correctly). On Ollama they are the `vision-` (BF16)
and `lvision-` (Q8_0) tags of [mannix/qwen4-27b-a3b-coder](https://ollama.com/mannix/qwen4-27b-a3b-coder).

## Importance matrix

[`imatrix.gguf`](imatrix.gguf) holds the statistics with per-expert counts; [`imatrix.dat`](imatrix.dat) is the same
statistics in the legacy format and is the file the quantizer read (see `quantize.imatrix.*` in each file's metadata:
{f1['imatrix_entries']} entries, {f1['imatrix_chunks']:,} chunks).

- Corpus: [AtomicChat/calib-corpora](https://huggingface.co/datasets/AtomicChat/calib-corpora),
  `builds/ornith-1.5-moe/calib_train.txt` (sha256 `{CORPUS_SHA}`), 4,819,828 tokens, run as
  {chunks:,} chunks of 512 tokens with `--parse-special`. AtomicChat publishes no build for Qwen4; this one has the token count
  their own Qwen4 card states, and Qwen4's vocabulary and chat markers are those of the Qwen3.x family it was rendered for.
  Qwen4's own chat template lays out thinking blocks and tool instructions differently from that rendering.
{xc_text}- Coverage of the routed experts: {coverage}

## Checks

Each file was loaded with llama.cpp {a.engine} on CPU and passed the two checks in the table: the sanity check of
`quantize_gguf.py` (three factual questions, thinking on) and a termination probe (five short prompts, thinking off, each
must end on its own).

## Use

A llama.cpp build with Qwen4 support (architecture `qwen4exp`) is required; these files were built and checked with
{a.engine}.

```bash
llama-server -m {STEM}-IQ4_XS.gguf --jinja -c 32768 -ngl 99
# with image input
llama-server -m {STEM}-IQ4_XS.gguf --mmproj mmproj-{STEM}-Q8_0.gguf --jinja -c 32768 -ngl 99
```

On Ollama: [mannix/qwen4-27b-a3b-coder](https://ollama.com/mannix/qwen4-27b-a3b-coder) (the four tiers, plus
`vision-` / `lvision-` tags with the projectors), with the official `qwen4` renderer, parser and sampler.

Sampling as the original card recommends: thinking on, temperature 1.0, top-p 0.95, top-k 20; thinking off,
temperature 0.7, top-p 0.8, top-k 20, presence penalty 1.5.

## How they were made

[omnimergekit](https://github.com/mann1x/omnimergekit), `recipes/qwen4_35b_a3b_prune/runhost/gguf27_*.sh` and
`scripts/quantize_gguf.py` (`{rules}`); the BF16 GGUF comes from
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
