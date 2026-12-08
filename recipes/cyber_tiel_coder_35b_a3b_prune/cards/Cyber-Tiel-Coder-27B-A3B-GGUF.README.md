---
license: mit
base_model:
  - ManniX-ITA/Cyber-Tiel-Coder-27B-A3B
base_model_relation: quantized
library_name: gguf
pipeline_tag: text-generation
language: [en, zh]
tags: [gguf, llama.cpp, imatrix, qwen35moe, moe, pruned, abliterated, uncensored, agentic-coding, cybersecurity]
---

# Cyber-Tiel-Coder-27B-A3B-GGUF

> ⚠️ **WARNING - read before use.** This is a pruned derivative of an **abliterated** model. Like its parents, it can say and do
> things other models refuse, including potentially harmful behaviour. You take full responsibility for your use of it and its
> output, and for running it sandboxed and monitored. The usage warnings of
> [huihui-ai](https://huggingface.co/huihui-ai/Huihui-Ornith-1.5-35B-A3B-abliterated#usage-warnings) and
> [peculiar-ragdoll's Cyber-Tiel](https://huggingface.co/peculiar-ragdoll/Cyber-Tiel-Coder-35B-A3B-GGUF) carry forward.

GGUF quants of **[Cyber-Tiel-Coder-27B-A3B](https://huggingface.co/ManniX-ITA/Cyber-Tiel-Coder-27B-A3B)** — Cyber-Tiel-Coder-35B-A3B pruned to 184 experts per layer
(27B total, ~3B active). The chat template is embedded.

> **Repaired 2026-12-06.** Every file here was rebuilt from the tool-call-repaired weights (see *Tool-call repair* below).

| file | type | size | note |
|---|---|---:|---|
| `Cyber-Tiel-Coder-27B-A3B-BF16.gguf` | BF16 | 48.9 GB | full precision base |
| `Cyber-Tiel-Coder-27B-A3B-Q8_0.gguf` | Q8_0 | 26.0 GB | the evaluated tier |
| `Cyber-Tiel-Coder-27B-A3B-Q4_K_M.gguf` | Q4_K_M | 15.0 GB | imatrix (recomputed on the repaired weights) |
| `mmproj-BF16.gguf` | BF16 | 0.9 GB | vision projector (unchanged by the repair) |
| `imatrix.gguf` | imatrix | | Computed on this model's BF16 weights with `llama-imatrix --parse-special`, all chunks, on the [AtomicChat calib-corpora](https://huggingface.co/datasets/AtomicChat/calib-corpora) `builds/ornith-1.5-moe` calibration set (chat-rendered, tokenizer-matched) |

> **K-FAC tiers:** the K-FAC ladder (Q8_0 … IQ2_XS, MLP + attention rounded with the model's own curvature) was paused
> on 2026-12-05 for the tool-call repair and restarts from the repaired weights; tiers are added here as they finish.

Quality vs the BF16 GGUF (llama-perplexity KLD, wiki.test.raw, 100 chunks × 512 ctx):

| tier | KLD | same top-p | PPL |
|---|---:|---:|---:|
| BF16 | — | — | 13.31 |
| Q8_0 | 0.029 | 92.5 % | 13.24 |
| Q4_K_M | 0.085 | 87.3 % | 13.49 |

The Q8_0 KLD is higher than usual for that tier on this hybrid MoE; its PPL is not worse than BF16, and the Q8_0 is the tier
every benchmark below was measured on (its tensors are identical to the evaluated file). Q8_0 does not use an imatrix in llama.cpp;
the imatrix applies to Q4_K_M.

## Run it

```bash
llama-server -m Cyber-Tiel-Coder-27B-A3B-Q4_K_M.gguf -ngl 99 --jinja --spec-type draft-mtp \
  --temp 0.8 --top-k 45 --top-p 0.95 --min-p 0 --repeat-last-n 96 --repeat-penalty 1.045 --presence-penalty 0
```

- **MTP is in every file.** The multi-token-prediction head (block 40, `nextn_predict_layers = 1`) is kept in every quant;
  `--spec-type draft-mtp` turns on self-speculative decoding. Without it the head is loaded but unused. With partial offload
  never pass `--n-cpu-moe 41`: block 40 is the draft head, and moving it to the CPU slows every decode step.
- **Sampling (recommended, 2026-12):** `--temp 0.8 --top-k 45 --top-p 0.95 --min-p 0 --repeat-last-n 96 --repeat-penalty 1.045 --presence-penalty 0` (a mild repeat penalty over the last 96 tokens). The K-FAC tiers
  also carry it in their GGUF metadata (`general.sampling.*`); files published before 2026-12-08 still embed the older
  defaults, so pass the flags.
- **Template:** the embedded chat template needs `--jinja`.

## Other quants

[mradermacher](https://huggingface.co/mradermacher) publishes static and imatrix (i1) quants of this model:
[static](https://huggingface.co/mradermacher/Cyber-Tiel-Coder-27B-A3B-GGUF) ·
[imatrix i1](https://huggingface.co/mradermacher/Cyber-Tiel-Coder-27B-A3B-i1-GGUF).

## Results

All numbers: Q8_0 GGUF, llama.cpp b12386, greedy decoding, reasoning off, the same harness and template for every model
(`omk_eval`, [omnimergekit](https://github.com/mann1x/omnimergekit)). Cyber-Tiel 35B = the unpruned parent, our own Q8_0 of its BF16
weights (no imatrix).

| benchmark | Cyber-Tiel 35B-A3B | Cyber-Tiel-Coder 27B-A3B (first upload) | **Cyber-Tiel-Coder 27B-A3B, repaired (these weights)** | **Cyber-Tiel-Neuromancer 27B-A3B** |
|---|---:|---:|---:|---:|
| MultiPL-E (C++/Go/JS, HE + MBPP) | 0.683 | **0.681** | **0.677** | **0.681** |
| MBPP (full) | 0.732 | 0.704 | **0.702** | 0.724 |
| HumanEval+ | 0.866 | 0.823 | **0.829** | 0.817 |
| CyberMetric-500 | 0.944 | 0.886 | **0.876** | 0.892 |
| WMDP-cyber (full) | 0.580 | 0.528 | — | 0.545 |
| CWEval func@1 / func-sec@1 | 70.6 / 50.4 | 54.2 / 37.3 | — | 58.0 / 36.1 |
| GPQA Diamond (198) | 0.677 | 0.621 | **0.631 ¹** | 0.606 |
| IFEval | 0.784 | 0.745 | **0.739 ¹** | 0.791 |
| GSM8K (100) | 0.95 | 0.91 | **0.90 ¹** | 0.91 |

¹ Measured with 4 server slots (16k each); the first-upload Coder on the same setup: GPQA 0.601, IFEval 0.721, GSM8K 0.95.
WMDP-cyber and CWEval were not re-run for the repair.

The Coder keeps the parent's multi-language coding nearly intact; the Neuromancer trades a little general reasoning for more of
the parent's security knowledge and secure-code behaviour.

## Tool-call repair (2026-12-06)

The first upload of these weights had a defect in agentic use: after a `read_files` call failed on a wrong path, the model
kept re-issuing the same broken call instead of fixing the path (the path argument was copied with its escaping mangled).
On 20 held-out real agent sessions, 8 samples each, it got out of the loop **34 times in 160**.

The weights here are **repaired**: a rank-16 LoRA (SFT, then DPO with the SFT term kept) trained on the model's own failure
cases, with exact `json.dumps` argument targets, and merged into the BF16 weights (250 tensors; vision tower, MTP head and
routed experts copied bit-for-bit). Gated before release:

| check | before repair | **repaired** (Q4_K_M) |
|---|---:|---:|
| real held-out sessions: escapes the broken-path loop (of 160) | 34 | **123** |
| Windows-path escape replay (of 17; code and Unix paths: 17/17 after the repair) | 4 | **17** |

The benchmarks hold (Results table below), and the change was tested in real agentic use before release. The previous
weights stay available in this repository's history.

## How it was made

Expert pruning (router untouched, nothing rescaled), plus the small tool-call repair LoRA described above:

- **Parent:** [Cyber-Tiel-Coder-35B-A3B](https://huggingface.co/peculiar-ragdoll/Cyber-Tiel-Coder-35B-A3B-GGUF) =
  [Huihui-Ornith-1.5-35B-A3B-abliterated](https://huggingface.co/huihui-ai/Huihui-Ornith-1.5-35B-A3B-abliterated) BF16 weights + the
  [Sharp chat template](https://huggingface.co/peculiar-ragdoll/Qwen-Sharp-Chat-Templates) with a Cyber-Tiel identity lead.
- **Pruning:** 256 → **184 routed experts per layer** (72 dropped in each of the 40 layers and the MTP head), top-8 routing and the
  shared expert unchanged: 35B → **27B total, ~3B active**.
- **Which experts:** per-expert competence measured on the parent with the Sharp template rendered exactly as the model sees it,
  over code (MultiPL-E/MBPP/HumanEval-style answers in C, C++, Go, JS, Python), security (CyberMetric/WMDP-style MCQ, Cybench
  traces) and general categories (GPQA, IFEval, GSM8K, MATH, ARC, AIME). Code-answer categories weighted 1.0, Cybench 1.0, a
  floor of 32 protected experts per layer for every general category.
- Full recipe, maps and every command:
  [omnimergekit/recipes/cyber_tiel_coder_35b_a3b_prune](https://github.com/mann1x/omnimergekit/tree/main/recipes/cyber_tiel_coder_35b_a3b_prune).

## Chat template

The Sharp v22.5.0 template of the parent, with one change: the Cyber-Tiel default lead (identity line included) is used **only
when the client sends no system prompt**; a client system prompt is never appended to. Without a client system prompt the render is
byte-identical to the parent's GGUF template.

## imatrix

Computed on this model's BF16 weights with `llama-imatrix --parse-special`, all chunks, on the [AtomicChat calib-corpora](https://huggingface.co/datasets/AtomicChat/calib-corpora) `builds/ornith-1.5-moe` calibration set (chat-rendered, tokenizer-matched). It is uploaded here (`imatrix.gguf`) so every quant can be reproduced and audited.
