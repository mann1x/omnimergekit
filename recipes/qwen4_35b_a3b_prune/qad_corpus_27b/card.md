# Qwen4-27B-A3B-Coder on-policy corpus (corpus_27b_v1; title corrected from the generator's fixed "Qwen4-35B-A3B")

Built from `/mnt/sdc/ml/qwen4/corpus_27b_v1`.

## Replay parts (exact token ids)

| Part | Rows | Answered | Missing or error | Prompt tokens | Generated | Thinking | Answer | Tool | Empty thinking | Capped | No end token | Loop suspects |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| p1_train | 7999 | 7999 | 0 | 22.85M | 7.38M | 57% | 35% | 7% | 2188 | 30 | 0 | 19 |
| p1_eval | 522 | 522 | 0 | 1.35M | 709.9k | 61% | 35% | 5% | 139 | 2 | 0 | 2 |
| p3_train | 2400 | 2400 | 0 | 13.45M | 5.51M | 68% | 29% | 3% | 49 | 37 | 0 | 17 |
| p3_eval | 120 | 120 | 0 | 635.6k | 261.6k | 67% | 28% | 5% | 3 | 1 | 0 | 0 |
| p3py_train | 400 | 400 | 0 | 120.2k | 1.47M | 66% | 34% | 0% | 0 | 4 | 0 | 4 |
| p3py_eval | 20 | 20 | 0 | 5.9k | 66.2k | 63% | 37% | 0% | 0 | 0 | 0 | 0 |
| pimg_train | 420 | 420 | 0 | 503.2k | 341.7k | 79% | 21% | 0% | 0 | 0 | 0 | 0 |
| pimg_eval | 48 | 48 | 0 | 55.5k | 45.7k | 80% | 20% | 0% | 0 | 0 | 0 | 0 |

### p1_train by category

| Category | Rows | Answered | Missing or error | Prompt tokens | Generated | Thinking | Answer | Tool | Empty thinking | Capped | No end token | Loop suspects |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| agentic | 2664 | 2664 | 0 | 6.82M | 939.0k | 35% | 50% | 14% | 669 | 3 | 0 | 5 |
| cp | 31 | 31 | 0 | 27.5k | 42.4k | 66% | 34% | 0% | 0 | 0 | 0 | 0 |
| hermes | 1902 | 1902 | 0 | 1.41M | 475.0k | 51% | 38% | 11% | 290 | 2 | 0 | 1 |
| ifchat_v1 | 710 | 710 | 0 | 1.57M | 2.45M | 70% | 30% | 0% | 0 | 7 | 0 | 5 |
| ifchat_v2 | 707 | 707 | 0 | 296.1k | 2.39M | 66% | 34% | 0% | 0 | 16 | 0 | 6 |
| kimi31b | 340 | 340 | 0 | 1.24M | 83.0k | 6% | 51% | 42% | 235 | 0 | 0 | 0 |
| math | 37 | 37 | 0 | 77.3k | 61.7k | 77% | 4% | 19% | 25 | 0 | 0 | 0 |
| multilingual | 110 | 110 | 0 | 33.2k | 243.0k | 54% | 46% | 0% | 0 | 1 | 0 | 1 |
| opencode | 1361 | 1361 | 0 | 10.95M | 572.7k | 6% | 38% | 56% | 929 | 1 | 0 | 1 |
| science | 63 | 63 | 0 | 14.3k | 37.6k | 54% | 45% | 0% | 0 | 0 | 0 | 0 |
| swe | 74 | 74 | 0 | 400.3k | 89.3k | 82% | 15% | 3% | 40 | 0 | 0 | 0 |

### p1_eval by category

| Category | Rows | Answered | Missing or error | Prompt tokens | Generated | Thinking | Answer | Tool | Empty thinking | Capped | No end token | Loop suspects |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| agentic | 65 | 65 | 0 | 141.6k | 16.8k | 34% | 48% | 18% | 18 | 0 | 0 | 0 |
| cp | 12 | 12 | 0 | 10.6k | 18.5k | 70% | 30% | 0% | 0 | 0 | 0 | 0 |
| hermes | 51 | 51 | 0 | 26.0k | 6.6k | 38% | 42% | 20% | 5 | 0 | 0 | 0 |
| ifchat_v1 | 64 | 64 | 0 | 158.3k | 236.1k | 72% | 28% | 0% | 0 | 0 | 0 | 0 |
| ifchat_v2 | 64 | 64 | 0 | 23.5k | 189.1k | 63% | 37% | 0% | 0 | 0 | 0 | 0 |
| kimi31b | 28 | 28 | 0 | 107.2k | 10.1k | 4% | 52% | 44% | 22 | 0 | 0 | 0 |
| math | 24 | 24 | 0 | 70.0k | 40.5k | 79% | 2% | 19% | 15 | 1 | 0 | 1 |
| multilingual | 64 | 64 | 0 | 16.3k | 141.4k | 53% | 46% | 0% | 0 | 1 | 0 | 1 |
| opencode | 62 | 62 | 0 | 489.3k | 26.2k | 4% | 41% | 55% | 51 | 0 | 0 | 0 |
| science | 42 | 42 | 0 | 10.3k | 13.5k | 28% | 72% | 0% | 0 | 0 | 0 | 0 |
| swe | 46 | 46 | 0 | 294.8k | 11.0k | 73% | 9% | 17% | 28 | 0 | 0 | 0 |

### p3_train by category

| Category | Rows | Answered | Missing or error | Prompt tokens | Generated | Thinking | Answer | Tool | Empty thinking | Capped | No end token | Loop suspects |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| code_cpp | 400 | 400 | 0 | 2.57M | 943.5k | 69% | 27% | 3% | 5 | 7 | 0 | 2 |
| code_csharp | 400 | 400 | 0 | 269.5k | 1.57M | 63% | 37% | 0% | 0 | 10 | 0 | 7 |
| code_go | 400 | 400 | 0 | 1.82M | 727.5k | 67% | 29% | 3% | 6 | 0 | 0 | 7 |
| code_java | 400 | 400 | 0 | 4.09M | 208.7k | 50% | 19% | 31% | 13 | 0 | 0 | 0 |
| code_rust | 400 | 400 | 0 | 866.2k | 1.92M | 76% | 23% | 0% | 7 | 20 | 0 | 1 |
| code_typescript | 400 | 400 | 0 | 3.83M | 133.8k | 51% | 20% | 29% | 18 | 0 | 0 | 0 |

### p3_eval by category

| Category | Rows | Answered | Missing or error | Prompt tokens | Generated | Thinking | Answer | Tool | Empty thinking | Capped | No end token | Loop suspects |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| code_cpp | 20 | 20 | 0 | 115.4k | 75.1k | 82% | 16% | 2% | 0 | 1 | 0 | 0 |
| code_csharp | 20 | 20 | 0 | 24.1k | 42.7k | 56% | 43% | 1% | 0 | 0 | 0 | 0 |
| code_go | 20 | 20 | 0 | 72.0k | 44.3k | 72% | 25% | 3% | 1 | 0 | 0 | 0 |
| code_java | 20 | 20 | 0 | 193.9k | 9.5k | 33% | 2% | 65% | 1 | 0 | 0 | 0 |
| code_rust | 20 | 20 | 0 | 41.0k | 82.9k | 63% | 37% | 0% | 0 | 0 | 0 | 0 |
| code_typescript | 20 | 20 | 0 | 189.3k | 7.1k | 25% | 14% | 61% | 1 | 0 | 0 | 0 |

### pimg_train by category

| Category | Rows | Answered | Missing or error | Prompt tokens | Generated | Thinking | Answer | Tool | Empty thinking | Capped | No end token | Loop suspects |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| img_chart | 70 | 70 | 0 | 28.5k | 18.5k | 83% | 17% | 0% | 0 | 0 | 0 | 0 |
| img_document | 70 | 70 | 0 | 216.6k | 6.4k | 86% | 13% | 0% | 0 | 0 | 0 | 0 |
| img_photo | 70 | 70 | 0 | 21.1k | 29.6k | 58% | 42% | 0% | 0 | 0 | 0 | 0 |
| img_scene_text | 70 | 70 | 0 | 52.1k | 12.4k | 86% | 14% | 0% | 0 | 0 | 0 | 0 |
| img_ui | 70 | 70 | 0 | 111.7k | 18.4k | 66% | 33% | 0% | 0 | 0 | 0 | 0 |
| img_webpage | 70 | 70 | 0 | 73.4k | 256.4k | 81% | 19% | 0% | 0 | 0 | 0 | 0 |

### pimg_eval by category

| Category | Rows | Answered | Missing or error | Prompt tokens | Generated | Thinking | Answer | Tool | Empty thinking | Capped | No end token | Loop suspects |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| img_chart | 8 | 8 | 0 | 3.2k | 1.9k | 78% | 21% | 0% | 0 | 0 | 0 | 0 |
| img_document | 8 | 8 | 0 | 23.7k | 772 | 84% | 15% | 0% | 0 | 0 | 0 | 0 |
| img_photo | 8 | 8 | 0 | 2.3k | 3.9k | 63% | 36% | 0% | 0 | 0 | 0 | 0 |
| img_scene_text | 8 | 8 | 0 | 5.7k | 1.0k | 87% | 12% | 0% | 0 | 0 | 0 | 0 |
| img_ui | 8 | 8 | 0 | 12.4k | 1.8k | 65% | 35% | 0% | 0 | 0 | 0 | 0 |
| img_webpage | 8 | 8 | 0 | 8.2k | 36.3k | 83% | 17% | 0% | 0 | 0 | 0 | 0 |

## Agentic runs, train (re-rendered, checked against the server's token counts)

| Runs | Sequences | Requests | Turns kept | Capped turns kept | Not kept | Tokens | Generated | Thinking | Answer | Tool | Empty thinking | Tool-call turns | Loop suspects |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 149 | 524 | 4618 | 4464 | 128 | 154 | 26.03M | 3.55M | 62% | 12% | 26% | 1526 | 3918 | 1 |

Turns not kept, by reason: completion_tokens_differ 125, finish_length 21, response_incomplete 6, turn_not_renderable 2.

## Agentic runs, eval (re-rendered, checked against the server's token counts)

| Runs | Sequences | Requests | Turns kept | Capped turns kept | Not kept | Tokens | Generated | Thinking | Answer | Tool | Empty thinking | Tool-call turns | Loop suspects |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 6 | 29 | 198 | 193 | 2 | 5 | 1.42M | 141.6k | 49% | 12% | 39% | 59 | 168 | 0 |

Turns not kept, by reason: completion_tokens_differ 4, turn_not_renderable 1.

Runs of arm `qwen4-27b-coder-bf16-vllm-onpolicy`: 162 finished, verdicts {'PASS': 155, 'FAIL': 1, 'TIMEOUT': 5, 'ABORTED': 1}; 58 tasks with a PASS (per task: min 1, median 3, max 3); held out (HARD=1,MEDIUM=2,EASY=3, seed 0): `20261216-040726-4c2966` (train-wf/wf_ts_markdown_subset), `20261216-022632-cf0c52` (train-c3/rust_json_pointer_patch), `20261216-035721-29a2f7` (train-wf/wf_rust_port_trie_py), `20261216-021406-8fafb0` (train-c2/html_a11y_repair), `20261216-021304-150b07` (train-c2/ts_form_validation), `20261216-025446-d3b35b` (train-ml/cpp_matrix_feature).

## Where the generated tokens of the train split come from

| Source | Generated tokens | Share |
|---|---|---|
| Agentic runs (P2) | 3.55M | 19% |
| p1_train | 7.38M | 40% |
| p3_train | 5.51M | 30% |
| p3py_train | 1.47M | 8% |
| pimg_train | 341.7k | 2% |

## Loop suspects (43)

- p1_train `agentic/2b637fede841` agentic: answer repeat20 0.4914 repeat50 0.4664 tool 0.0, 669 generated tokens
- p1_train `agentic/377c35b27c5a` agentic: answer repeat20 0.9657 repeat50 0.9594 tool 0.0, 24576 generated tokens
- p1_train `agentic/7a41bbf83908` agentic: answer repeat20 0.3479 repeat50 0.2668 tool 0.0, 662 generated tokens
- p1_train `agentic/b79028a03f5b` agentic: answer repeat20 0.4268 repeat50 0.3691 tool 0.0, 349 generated tokens
- p1_train `agentic/db10599c21bb` agentic: answer repeat20 0.9487 repeat50 0.9405 tool 0.0, 24576 generated tokens
- p1_train `hermes/e1161b02c6e1` hermes: thinking repeat20 0.8528 repeat50 0.8451 tool 0.0, 24576 generated tokens
- p1_train `ifchat_v1/5d641a360f72` ifchat_v1: thinking repeat20 0.6528 repeat50 0.6044 tool 0.0, 24576 generated tokens
- p1_train `ifchat_v1/758d5f1f271d` ifchat_v1: thinking repeat20 0.8688 repeat50 0.8662 tool 0.0, 24576 generated tokens
- p1_train `ifchat_v1/7f84db290c11` ifchat_v1: thinking repeat20 0.8273 repeat50 0.8232 tool 0.0, 13360 generated tokens
- p1_train `ifchat_v1/9de78eb0674c` ifchat_v1: answer repeat20 0.9801 repeat50 0.9786 tool 0.0, 24576 generated tokens
- p1_train `ifchat_v1/de26e7740ddd` ifchat_v1: thinking repeat20 0.3474 repeat50 0.3387 tool 0.0, 6956 generated tokens
- p1_train `ifchat_v2/0837f448f614` ifchat_v2: answer repeat20 0.9889 repeat50 0.9884 tool 0.0, 24576 generated tokens
- p1_train `ifchat_v2/106c1e45cd64` ifchat_v2: thinking repeat20 0.9674 repeat50 0.966 tool 0.0, 24576 generated tokens
- p1_train `ifchat_v2/3429a26a7a29` ifchat_v2: thinking repeat20 0.2885 repeat50 0.2509 tool 0.0, 15046 generated tokens
- p1_train `ifchat_v2/5c824edc9a59` ifchat_v2: thinking repeat20 0.8922 repeat50 0.89 tool 0.0, 24576 generated tokens
- p1_train `ifchat_v2/a6444892b0ea` ifchat_v2: thinking repeat20 0.8685 repeat50 0.8634 tool 0.0, 24576 generated tokens
- p1_train `ifchat_v2/fb64c0cfec72` ifchat_v2: answer repeat20 0.9982 repeat50 0.9982 tool 0.0, 24576 generated tokens
- p1_train `multilingual/7f71847f5fd9` multilingual: answer repeat20 0.9919 repeat50 0.9919 tool 0.0, 24576 generated tokens
- p1_train `opencode/0c8bccc2bebe` opencode: answer repeat20 0.9213 repeat50 0.9162 tool 0.0, 24576 generated tokens
- p1_eval `math/2f9ebf7c931e` math: thinking repeat20 0.5431 repeat50 0.5284 tool 0.0, 24576 generated tokens
- p1_eval `multilingual/75e9066c705c` multilingual: answer repeat20 0.9893 repeat50 0.9893 tool 0.0, 24576 generated tokens
- p3_train `code_cpp/5be7dd82b983` code_cpp: thinking repeat20 0.2137 repeat50 0.1751 tool 0.0, 2190 generated tokens
- p3_train `code_cpp/8f8f8444267f` code_cpp: answer repeat20 0.2541 repeat50 0.1912 tool 0.0, 1271 generated tokens
- p3_train `code_csharp/2a245f4d4760` code_csharp: thinking repeat20 0.197 repeat50 0.1033 tool 0.0, 5240 generated tokens
- p3_train `code_csharp/4b39983a1e94` code_csharp: answer repeat20 0.303 repeat50 0.2463 tool 0.0, 858 generated tokens
- p3_train `code_csharp/6dae2e7e5f30` code_csharp: answer repeat20 0.1858 repeat50 0.1111 tool 0.0, 1623 generated tokens
- p3_train `code_csharp/73f310d3cc7d` code_csharp: answer repeat20 0.9793 repeat50 0.9793 tool 0.0, 24576 generated tokens
- p3_train `code_csharp/97b33da6dc1c` code_csharp: answer repeat20 0.363 repeat50 0.2868 tool 0.0, 736 generated tokens
- p3_train `code_csharp/99a7120327e6` code_csharp: answer repeat20 0.3723 repeat50 0.3172 tool 0.0, 1147 generated tokens
- p3_train `code_csharp/de887a49bb1d` code_csharp: answer repeat20 0.9754 repeat50 0.9754 tool 0.0, 24576 generated tokens
- p3_train `code_go/1cdd6411d582` code_go: answer repeat20 0.2898 repeat50 0.1831 tool 0.0, 868 generated tokens
- p3_train `code_go/2b17e7974743` code_go: answer repeat20 0.2679 repeat50 0.1691 tool 0.0, 691 generated tokens
- p3_train `code_go/2b8d4b67c4b8` code_go: answer repeat20 0.3859 repeat50 0.3406 tool 0.0, 1261 generated tokens
- p3_train `code_go/2c261484b85b` code_go: answer repeat20 0.1494 repeat50 0.1136 tool 0.0, 1403 generated tokens
- p3_train `code_go/4ea35d207dae` code_go: answer repeat20 0.2375 repeat50 0.1809 tool 0.0, 2257 generated tokens
- p3_train `code_go/883fd6a48bff` code_go: thinking repeat20 0.1327 repeat50 0.1142 tool 0.0, 2464 generated tokens
- p3_train `code_go/d8a9b3d7ce27` code_go: answer repeat20 0.2416 repeat50 0.2111 tool 0.0, 4920 generated tokens
- p3_train `code_rust/42d74da075f0` code_rust: thinking repeat20 0.2504 repeat50 0.122 tool 0.0, 5976 generated tokens
- p3py_train `code_python/7c0f50924f83` code_python: thinking repeat20 0.1895 repeat50 0.1305 tool 0.0, 3875 generated tokens
- p3py_train `code_python/a31a2b9f3e58` code_python: thinking repeat20 0.199 repeat50 0.1324 tool 0.0, 1972 generated tokens
- p3py_train `code_python/cedbeee4d0c5` code_python: answer repeat20 0.3206 repeat50 0.2926 tool 0.0, 1403 generated tokens
- p3py_train `code_python/faa0ade25224` code_python: thinking repeat20 0.1667 repeat50 0.1141 tool 0.0, 15802 generated tokens
- p2_train `run-20261216-021419-9329da` train-c3/cs_expense_policy_rules: thinking repeat20 0.3433 repeat50 0.2234 tool 0.0, 3500 generated tokens

## Vision check, held-out images (reference found in the answer)

| Kind | Answered | Reference found |
|---|---|---|
| chart | 8/8 | 6/8 |
| document | 8/8 | 8/8 |
| photo | 8/8 | not scored |
| scene_text | 8/8 | 8/8 |
| ui | 8/8 | not scored |
| webpage | 8/8 | not scored |

## Vision check, train images (reference found in the answer)

| Kind | Answered | Reference found |
|---|---|---|
| chart | 70/70 | 64/70 |
| document | 70/70 | 65/70 |
| photo | 70/70 | not scored |
| scene_text | 70/70 | 62/70 |
| ui | 70/70 | not scored |
| webpage | 70/70 | not scored |
