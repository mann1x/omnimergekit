---
license: mit
tags:
  - quantization
  - qad
  - k-fac
  - gguf
  - qwen35moe
  - moe
base_model:
  - ManniX-ITA/Cyber-Tiel-Coder-27B-A3B
pretty_name: Cyber-Tiel-Coder-27B-A3B K-FAC + QAD assets
---

# Cyber-Tiel-Coder-27B-A3B — K-FAC and QAD assets

Everything needed to reproduce, audit or extend the low-bit quantization work on
[ManniX-ITA/Cyber-Tiel-Coder-27B-A3B](https://huggingface.co/ManniX-ITA/Cyber-Tiel-Coder-27B-A3B): the on-policy corpus, the teacher (QAD) cache, the imatrices, the
K-FAC curvature factors for the MLP (routed experts + shared expert) and attention, the grow probe, and the logs and evals
of every stage. The published quants live in [ManniX-ITA/Cyber-Tiel-Coder-27B-A3B-GGUF](https://huggingface.co/ManniX-ITA/Cyber-Tiel-Coder-27B-A3B-GGUF).

The pipeline is [omk-model-optimizer](https://github.com/mann1x/omk-model-optimizer) (`omk_qad`): K-FAC-aware rounding of
llama.cpp quant types (every tier keeps llama-quantize's size and types), then quantization-aware distillation (QAD).

**Status (2026-12-09):** complete. The K-FAC ladder ran on the tool-call-repaired weights (cache, combined imatrix and
factors all rebuilt on them, 2026-12-08); the 7 published tiers are Q8_0, Q6_K, Q5_K_M, Q4_K_M, IQ4_XS, Q3_K_M and IQ3_XXS
(K-FAC lowers KL by 4.6–26.5 % at the same size). IQ2_M and IQ2_XS were built and scored (their records stay in `ladder/`)
but **withdrawn**: this A3B hybrid MoE is not usable below 3 bits without a full QAD, which these assets are kept for.
Recipe, scripts and the full table: [omk-model-optimizer `omk/models/cyber-tiel-coder-27b-a3b`](https://github.com/mann1x/omk-model-optimizer/tree/omk-main/omk/models/cyber-tiel-coder-27b-a3b).

## Contents

| path | what |
|---|---|
| `corpus_v1/` | on-policy corpus: `train.roles.jsonl` / `eval_part{1,2,3}.roles.jsonl` (scored roles), per-part builds, `corpus_card.json` + approval |
| `cache/` | teacher cache built from `corpus_v1` with the bf16 model: top-k teacher logits per window (`train_*.pt`, `eval.pt`), the cache imatrix, identity and state |
| `kfac/imatrix_combined.gguf` | the imatrix every tier is quantized and rounded with: the AtomicChat `ornith-1.5-moe` calibration imatrix combined with the cache imatrix (`imatrix_combine.log`, `imatrix_check.log`) |
| `kfac/factors_mlp_attn_w512_s2048/` | K-FAC factors (A and G) of every routed expert, the shared expert and every attention projection (full attention + GatedDeltaNet), 512 windows × 2048 tokens, one sweep (`meta.json` = arguments) |
| `kfac/grow_probe/` | the probe that set the drop-grow cut |
| `kfac/*.log` | chain log (one sentinel line per stage), cache and factor logs |
| `ladder/` | per tier: llama-quantize twin command, K-FAC rounding report, both arms' eval JSONs, sha256 of the published file |
| `ladder/kfac_cache/` | the rounding cache (`kfac_round --cache`: finished layer-tensors, byte-identical on reuse) |

## Eval basis

KL is measured against the bf16 teacher's cached top-k on the eval rows, on the positions the model generates only.
On this MoE the BF16 GGUF itself scores KL 0.00742 / top-1 0.9785 against the torch teacher on 147,831 positions (bit-identical tensors; expert routing flips on
backend rounding), so every tier number includes that floor (`ladder/base_gate/`).

## License

MIT, as the model.
