# Loop cuts for QAD windows (corpus_27b_razor, bm-926, 2026-12-18)

`qad_cuts.auto.json`: `loop_cuts.py --min-run 200 --max-period 4000` (omnimergekit recipes/qwen4_35b_a3b_prune, tree
e12daa9): 22 turns that end in an exact loop (one or two repeated tokens, or an exact cycle of up to 4,000 tokens),
3 eval + 19 train (v1: 16). Log: `qad_cuts.auto.log` (61 CAPPED turns listed with bytes/token per quarter).

Capped turns read by hand (`../qad_corpus_27b/read_turns.py`, `read_onset.py`; the five with a low quarter in the CAPPED list):
- CUT `p3_train/code_rust/4f5c933d2723` keep 5120 of 24,576: starts quoting a commit hash, then emits hex digits to the
  cap (16 distinct ids per 128 tokens from 5120). Same kind as v1's two runaway-hash cuts.
- CUT `p1_train/ifchat_v2/690b32c9ccc9` keep 19,200 of 24,576: the thinking cycles through the same list of
  half-remembered place names ("I recall 'Húka'? ... 'Snöi'?") to the cap, writes "I'm clearly stuck in a loop".
  Not an exact cycle (entries permute). Same kind as v1's `7f84db290c11` "Name? no" cut.
- KEPT `p1_train/agentic/df0386574777`: long-hand arithmetic (72^14 - 62^14 digit by digit), not repetitive. The same
  prompt and the same verdict as v1.
- KEPT `p3_train/code_csharp/36b97c7d5676` (C# design + code to the cap) and `p1_train/hermes/b8aa37eb9318`
  (astronomy computation): real work.

`qad_cuts.json` = auto + the 2 manual cuts = 24 turns.
