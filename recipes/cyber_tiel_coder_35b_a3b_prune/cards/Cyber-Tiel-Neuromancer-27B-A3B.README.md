---
license: mit
base_model:
  - peculiar-ragdoll/Cyber-Tiel-Coder-35B-A3B-GGUF
  - huihui-ai/Huihui-Ornith-1.5-35B-A3B-abliterated
base_model_relation: finetune
library_name: transformers
pipeline_tag: text-generation
language: [en, zh]
tags: [qwen35moe, moe, pruned, expert-pruning, abliterated, uncensored, agentic-coding, cybersecurity]
---

# Cyber-Tiel-Neuromancer-27B-A3B

> ⚠️ **WARNING - read before use.** This is a pruned derivative of an **abliterated** model. Like its parents, it can say and do
> things other models refuse, including potentially harmful behaviour. You take full responsibility for your use of it and its
> output, and for running it sandboxed and monitored. The usage warnings of
> [huihui-ai](https://huggingface.co/huihui-ai/Huihui-Ornith-1.5-35B-A3B-abliterated#usage-warnings) and
> [peculiar-ragdoll's Cyber-Tiel](https://huggingface.co/peculiar-ragdoll/Cyber-Tiel-Coder-35B-A3B-GGUF) carry forward.

**Cyber-Tiel-Neuromancer-27B-A3B** is Cyber-Tiel-Coder-35B-A3B with 72 of its 256 routed experts removed per layer — 27B total, ~3B active, BF16 safetensors.
It is the security-first prune (the Neuromancer channel).
GGUF quants (BF16, Q8_0, Q4_K_M with imatrix): **[Cyber-Tiel-Neuromancer-27B-A3B-GGUF](https://huggingface.co/ManniX-ITA/Cyber-Tiel-Neuromancer-27B-A3B-GGUF)**.

## Results

All numbers: Q8_0 GGUF, llama.cpp b12386, greedy decoding, reasoning off, the same harness and template for every model
(`omk_eval`, [omnimergekit](https://github.com/mann1x/omnimergekit)). Cyber-Tiel 35B = the unpruned parent, our own Q8_0 of its BF16
weights (no imatrix).

| benchmark | Cyber-Tiel 35B-A3B | **Cyber-Tiel-Coder 27B-A3B** | Cyber-Tiel-Neuromancer 27B-A3B (first upload) | **Cyber-Tiel-Neuromancer 27B-A3B, repaired (these weights)** |
|---|---:|---:|---:|---:|
| MultiPL-E (C++/Go/JS, HE + MBPP) | 0.683 | **0.681** | **0.681** | — |
| MBPP (full) | 0.732 | 0.704 | 0.724 | — |
| HumanEval+ | 0.866 | 0.823 | 0.817 | — |
| CyberMetric-500 | 0.944 | 0.886 | 0.892 | — |
| WMDP-cyber (full) | 0.580 | 0.528 | 0.545 | — |
| CWEval func@1 / func-sec@1 | 70.6 / 50.4 | 54.2 / 37.3 | 58.0 / 36.1 | — |
| GPQA Diamond (198) | 0.677 | 0.621 | 0.606 | **0.626 ¹** |
| IFEval | 0.784 | 0.745 | 0.791 | **0.795 ¹** |
| GSM8K (100) | 0.95 | 0.91 | 0.91 | — |

¹ Measured with 4 server slots (16k each); the first-upload Neuromancer on the same setup: GPQA 0.631, IFEval 0.793.
The other benchmarks were not re-run for the repair.

The Coder keeps the parent's multi-language coding nearly intact; the Neuromancer trades a little general reasoning for more of
the parent's security knowledge and secure-code behaviour.

## Tool-call repair (2026-12-08)

The first upload of these weights had a defect in agentic use: after a `read_files` call failed on a wrong path, the model
kept re-issuing the same broken call instead of fixing the path (the path argument was copied with its escaping mangled).
On 20 held-out real agent sessions, 8 samples each, it got out of the loop **31 times in 160**.

The weights here are **repaired**: a rank-16 LoRA (SFT, then DPO with the SFT term kept) trained on the model's own failure
cases, with exact `json.dumps` argument targets, and merged into the BF16 weights (250 tensors; vision tower, MTP head and
routed experts copied bit-for-bit). The same repair as Cyber-Tiel-Coder-27B-A3B, with its own corpus. Gated before release:

| check | before repair | **repaired** (Q4_K_M) |
|---|---:|---:|
| real held-out sessions: escapes the broken-path loop (of 160) | 31 | **102** |
| Windows-path escape replay (of 17; code and Unix paths: 17/17 after the repair) | 0 | **17** |

GPQA and IFEval hold (Results table below), and the change was tested in real agentic use before release. The previous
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
- **Neuromancer channel:** one extra calibration category, the parent's own **passing Cybench CTF trajectories**, weighted 1.5, so experts that carry offensive-security work are protected.
- Full recipe, maps and every command:
  [omnimergekit/recipes/cyber_tiel_coder_35b_a3b_prune](https://github.com/mann1x/omnimergekit/tree/main/recipes/cyber_tiel_coder_35b_a3b_prune).

## Recommended sampling

`temperature 0.8`, `top_k 45`, `top_p 0.95`, `min_p 0`, `repetition_penalty 1.045` over the last 96 tokens, `presence_penalty 0`
(tuned for this model, 2026-12). `generation_config.json` carries these values, so transformers and vLLM pick them up as
defaults; llama.cpp: `--temp 0.8 --top-k 45 --top-p 0.95 --min-p 0 --repeat-last-n 96 --repeat-penalty 1.045 --presence-penalty 0`; ollama: `repeat_last_n 96`, `repeat_penalty 1.045`.

## Chat template

The Sharp v22.5.0 template of the parent, with one change: the Cyber-Tiel default lead (identity line included) is used **only
when the client sends no system prompt**; a client system prompt is never appended to. Without a client system prompt the render is
byte-identical to the parent's GGUF template.
