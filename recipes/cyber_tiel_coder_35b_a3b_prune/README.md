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
- full neuron map (tc + wnorm + neuron_act): `competence_cybertiel_full.json`
- build: 26.66 B params, 53.3 GB bf16; identity gate PASS (kept experts / routers bit-equal to the source slices,
  pass-through tensors bit-equal); BF16 GGUF 52.5 GB, 184 experts, MTP layer, template sha b629ec1f
