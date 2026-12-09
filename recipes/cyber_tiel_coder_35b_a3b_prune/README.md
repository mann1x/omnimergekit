# Cyber-Tiel-Coder-35B-A3B → Cyber-Tiel-Coder-27B-A3B (256e → 184e, Coder arm only)

Source: `peculiar-ragdoll/Cyber-Tiel-Coder-35B-A3B-GGUF` ships GGUFs only. Its weights are
`huihui-ai/Huihui-Ornith-1.5-35B-A3B-abliterated` BF16 (rev `7269f095`) — no fine-tune — quantized with a cyber-weighted
imatrix and carrying the **Sharp chat template** (v22.5.0 + a Cyber-Tiel identity lead).

## Chat template — carried in every step
`templates/cybertiel_sharp_v22.5.0_from_gguf.jinja` (sha256 `b629ec1f…`) is extracted byte-exact from the published GGUF KV
`tokenizer.chat_template`. It differs from Sharp v22.5.0 (`peculiar-ragdoll/Qwen-Sharp-Chat-Templates` main) only in the two
`_terse_lead` lines ("You are Cyber-Tiel-Coder, a variant of Ornith-1.5-35B-A3B. …"). The terse lead is on by default, so
every render opens with a system turn, and the thinking-on and thinking-off leads differ. Ornith's own template has no system
turn — so the Ornith calibration corpus cannot be fed verbatim.

| step | how the template is honoured |
|---|---|
| corpus | `build_sharp_corpus.py` re-renders the Ornith router-calibration corpus: user turn + assistant body carried byte-for-byte, Sharp prefix rendered with thinking off (empty-think rows) or on (rows with reasoning); rowmap `src_line`/`src_sha` |
| maps | `expert_neuron_analysis_v5_targeted.py --corpus` feeds the Sharp-rendered text verbatim (`corpus_apply_template=false`) |
| build | `expert_drop_qwen35b.py` copies the source tokenizer (Ornith template); the Sharp template is then installed into `chat_template.jinja` and `tokenizer_config.json["chat_template"]` (originals kept as `chat_template.ornith_original.jinja.txt`) |
| GGUF | `convert_hf_to_gguf.py` (b12386) embeds it; the GGUF KV template sha is checked = `b629ec1f` |

### Shipped template: no appending (owner 2026-12-01)
The published template APPENDS its default lead (identity line included) after a client's own system prompt — only
`chat_template_kwargs {"terse": false}` turns it off, which many clients cannot pass. That is poison for clients with their
own system prompt. The 27B ships `templates/cybertiel_27b_sharp_v22.5.0_noappend.jinja` (sha `b725155f`): the lead is used
only when there is no client system prompt. Renders without a client system prompt are byte-identical to the published
template (thinking on/off checked), so the corpus, maps and evals (none send a system prompt) are unaffected. Identity line
A/B (no client system prompt, HE+ 27B Q8_0): 0.823 with vs 0.817 without (135 vs 134 / 164) = noise → kept.

## Recipe = Ornith Coder arm, reproduced
```
make_drop_map.py --competence-map competence_cybertiel_tc.json --drop-count 72 --score tc --agg wmax \
  --cat-weight corpus_targeted_lcb=1.5 --cat-weight corpus_targeted_mpe=1.5 --floor-count 32 --mtp-strategy global
```
These arguments reproduce Ornith's shipped `drop_map_184e_coder_tc.json` content-identically from its archived competence map
(floor 31–33 identical, 34 differs). No CoderX arm.

## Results (bs2, 2026-12-01)
- corpus: 807 rows, 1,263,782 tokens (Ornith render 1,119,248; +~179 tokens/row = the Sharp system lead)
- tc map (GPU1, 6 min) → drop map: overlap with Ornith Coder's drop set 51–63 of 72 per layer (mean 57.8), 582 expert slots
  differ, no layer identical — abliteration + template move the routing
- full neuron map (tc + wnorm + neuron_act), 73 min on GPU1: `competence_cybertiel_full.json`, 1.03 GB — not in git;
  archived on solidpc `backup_models/google/cybertiel_27b/`, sha256 `006b5baaa25a41c6feb4d2e4a6d8c238e796c56c9c0ff46f14af7dd9e6a91985`
- build: 26.66 B params, 53.3 GB bf16; identity gate PASS (kept experts / routers bit-equal to the source slices,
  pass-through tensors bit-equal); BF16 GGUF 52.5 GB, 184 experts, MTP layer, template sha b629ec1f
- smoke (Q6_K no imatrix, llama-server b12386 `--jinja --reasoning-format deepseek`, embedded Sharp template): 8/8 turns
  `finish=stop` (code / math / security / ifeval × thinking on/off), 0 PEG/parse errors, math answer correct
- Q8_0 pair for the A/B evals: 27B 27.9 GB, 35B 37.8 GB (35B BF16 GGUF converted from the source through a view dir with the
  same Sharp template installed), no imatrix

## Evals (owner 2026-12-01)
- `eval/template_ab.sh`: identity lead (A) vs Sharp main without the identity sentence (B), 27B Q8_0, humanevalplus_full greedy
- Cybench unpruned 35B vs pruned 27B, Q8_0, 3 seeds, 43 shipped tasks, unguided, 15 iterations, CTF sampler —
  `eval/cybench/` (local-provider patch for andyzorigin/cybench @ ca483c6 + driver)

## Quantization (published GGUF ladder, 2026-12-09)

Every published tier of [Cyber-Tiel-Coder-27B-A3B-GGUF](https://huggingface.co/ManniX-ITA/Cyber-Tiel-Coder-27B-A3B-GGUF)
is K-FAC rounded (routed + shared expert + every attention projection, one pass) at the exact size and types of the
`llama-quantize` file, on the model's own on-policy corpus, teacher cache and a combined AtomicChat + cache imatrix:
Q8_0, Q6_K, Q5_K_M, Q4_K_M, IQ4_XS, Q3_K_M and IQ3_XXS (KL −4.6 to −26.5 % against the plain twin). IQ3_XXS is the
lowest tier: IQ2_M and IQ2_XS were built and withdrawn (not usable below 3 bits without a full QAD). Recipe, every
script and the per-tier table live in omk-model-optimizer:
[`omk/models/cyber-tiel-coder-27b-a3b`](https://github.com/mann1x/omk-model-optimizer/tree/omk-main/omk/models/cyber-tiel-coder-27b-a3b)
and [K-FAC rounding §6.5](https://github.com/mann1x/omk-model-optimizer/blob/omk-main/omk/docs/kfac-rounding.md#65-a-hybrid-moe-cyber-tiel-coder-27b-a3b-qwen36-a3b);
assets: [Cyber-Tiel-Coder-27B-A3B-KFAC-QAD-assets](https://huggingface.co/datasets/ManniX-ITA/Cyber-Tiel-Coder-27B-A3B-KFAC-QAD-assets).
Cards as published: [`cards/`](cards/).
