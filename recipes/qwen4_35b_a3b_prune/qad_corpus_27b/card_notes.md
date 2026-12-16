# Notes to the corpus card (corpus_27b_v1, 2026-12-16)

- **Model and serving:** pruned `ManniX-ITA/Qwen4-27B-A3B-Coder` BF16 (the published release), served by vLLM with the
  Qwen4 chat encoding; same prompt files, held-out split and sampler as the stock-35B corpus of bm-919 (card thinking
  sampler: temperature 1.0, top_p 0.95, top_k 20, no penalties; 24,576 max tokens per replay turn; 64k context).
  Recipe: omnimergekit `recipes/qwen4_35b_a3b_prune/runhost/corpus27.sh` + `after_corpus27.sh` (runhost 3f1f53d).
  The card generator's title said "Qwen4-35B-A3B" (fixed text); corrected in this copy.
- **Token ids:** replay parts carry the server's own ids. Agentic turns are re-rendered and kept only when prompt and
  completion token counts match the server's (4,464 of 4,618 train requests kept; 154 not kept are context only).
- **Agentic part:** 162 runs finished, 155 PASS (149 train, 6 held out), 58 tasks with a PASS. Only PASS runs are used.
- **Loops: 19 of 16,586 generated turns end in (or pass through) a degenerate loop**, all in replay parts (17 train,
  2 eval), none in the agentic runs. The stock 35B had 2 of 14,345 on the same prompts and sampler, so the pruned model
  loops about 8 times as often under the vendor sampler without penalties. `qad_cuts.json` cuts each at the loop:
  16 found by `loop_cuts.py --max-period 4000` (exact repetition), 3 read by hand (`qad_cuts.notes.md`). Removed from
  training: 331,257 generated tokens (1.8 % of the train split's generated tokens); from eval: 36,413.
- **Capped turns (24,576 tokens) that are not loops:** 55 train turns. Their compressed size per quarter stays between
  0.86 and 1.59 bytes per token (the loops are at 0.05-0.2), except `agentic/df0386574777` (0.42-0.50), read: long-hand
  arithmetic on 20-digit numbers, not repetitive. All kept whole, as in the stock corpus. Not each of the 55 was read.
- **Images:** the 420 image rows (2 % of generated tokens) are in the corpus but not in the training windows: the
  trainer's forward is text only. Vision check of the served model: reference found in 191 of 210 scored train
  answers, 22 of 24 held out.
- **Training windows** (`omk_qad.ids_windows --seq 16384 --cuts qad_cuts.json`, bs2
  `/mnt/sdc/ml/qwen4/ternary_v1/windows_27b_v1_16384`): 5,475 train windows (89.7M tokens: 72.1M context, 17.58M
  scored), sha256 015b72c9…; 316 eval windows (1.14M scored), sha256 53372b3b…. 668 of 11,323 train sequences are
  longer than 16,384 tokens and are split (at 8,192 it would be 2,782).
- **Where the scored tokens come from (train):** replay chat/agentic prompts 40 %, code prompts 38 %, agentic runs 19 %
  (image rows 2 %, not trained).
