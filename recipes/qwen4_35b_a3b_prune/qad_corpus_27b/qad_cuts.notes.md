# Loop cuts for QAD windows (corpus_27b_v1)

`qad_cuts.auto.json`: `loop_cuts.py --min-run 200 --max-period 4000` (omnimergekit recipes/qwen4_35b_a3b_prune): 16
turns that end in an exact loop (one or two repeated tokens, or an exact cycle of up to 4,000 tokens), 14 train + 2 eval.

Three more train turns, read by hand 2026-12-16 (`ternary_v1/read_turns.py`, `read_onset.py`), added in `qad_cuts.json`:
- `p1_train/ifchat_v1/7f84db290c11` keep 2048 of 13,360: the thinking cycles through a list of "**Name? no**" entries
  for about 10,400 tokens, then recovers and answers (finish stop). Not an exact cycle (entries permute).
- `p1_train/ifchat_v2/1dfefd66d851` keep 464 of 24,576: a commit hash runs away into digits to the cap.
- `p1_train/ifchat_v2/5c824edc9a59` keep 2576 of 24,576: a native hash runs away into hex to the cap.

Read and kept whole: `p1_train/agentic/df0386574777` (24,576 tokens of long-hand arithmetic, not repetitive).
