# Notes to the corpus card (corpus_27b_razor, 2026-12-18)

- **Model and serving:** `ManniX-ITA/Qwen4-27B-A3B-Coder` BF16 with the Razor drop map (drop_map sha d2ce15c4), vLLM
  on both bs2 GPUs; same prompt files, held-out split, sampler (temperature 1.0, top_p 0.95, top_k 20) and token
  limits as `corpus_27b_v1`. Generated 2026-12-18 03:24-08:56 CET (with a 30-min pause for another job).
- **Structure:** identical to v1 part by part: replay rows 522 / 7,999 (chat), 120 / 2,400 (code), 20 / 400 (Python),
  48 / 420 (images), eval / train. Owner approval 2026-12-18 09:19 CET ("approved if no changes").
- **Agentic part (P2):** 155 PASS runs (149 train, 6 held out), as v1. The Razor model needed fewer turns and tokens:

| | previous map (v1) | Razor map |
|---|---|---|
| attempts for 155 passes | 161 | 157 |
| tasks with a pass / dropped after timeouts | 58 / 1 | 59 / 0 |
| train sequences (per session) | 524 (3.52) | 451 (3.03) |
| train tokens | 26.0 M | 21.6 M (-17 %) |
| eval sequences (per session) | 29 (4.83) | 18 (3.00) |
| eval tokens | 1.42 M | 0.82 M (-42 %) |
| P2 wall time | 5.66 h | 4.46 h |

- **Replay parts, generated tokens vs v1:** chat train -2 %, chat eval +9 %, code train +4 %, code eval +7 %,
  Python train +3 %, images train +26 % (longer thinking). Capped turns 81 vs 74; loop cuts 24 vs 19 (15,989 turns).
- **Training windows:** 5,318 train / 305 eval (v1: 5,475 / 316); image sequences are dropped from the text windows,
  as in v1.
