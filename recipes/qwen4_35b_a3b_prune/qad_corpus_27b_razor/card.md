# Qwen4-27B-A3B-Coder on-policy corpus (QAD), corpus_27b_razor (Razor map)

Built from `/mnt/sdc/ml/qwen4/corpus_27b_razor`.

## Replay parts (exact token ids)

| Part | Rows | Answered | Missing or error | Prompt tokens | Generated | Thinking | Answer | Tool | Empty thinking | Capped | No end token | Loop suspects |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| p1_train | 7999 | 7999 | 0 | 22.85M | 7.26M | 55% | 37% | 8% | 2170 | 28 | 1 | 18 |
| p1_eval | 522 | 522 | 0 | 1.35M | 777.2k | 58% | 37% | 4% | 143 | 3 | 0 | 5 |
| p3_train | 2400 | 2400 | 0 | 13.45M | 5.73M | 69% | 28% | 3% | 58 | 41 | 0 | 11 |
| p3_eval | 120 | 120 | 0 | 635.6k | 279.7k | 67% | 28% | 4% | 5 | 2 | 0 | 2 |
| p3py_train | 400 | 400 | 0 | 120.2k | 1.52M | 65% | 35% | 0% | 0 | 8 | 0 | 5 |
| p3py_eval | 20 | 20 | 0 | 5.9k | 70.8k | 67% | 33% | 0% | 0 | 1 | 0 | 0 |
| pimg_train | 420 | 420 | 0 | 503.2k | 429.6k | 82% | 18% | 0% | 0 | 0 | 0 | 0 |
| pimg_eval | 48 | 48 | 0 | 55.5k | 52.1k | 82% | 18% | 0% | 0 | 0 | 0 | 0 |

### p1_train by category

| Category | Rows | Answered | Missing or error | Prompt tokens | Generated | Thinking | Answer | Tool | Empty thinking | Capped | No end token | Loop suspects |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| agentic | 2664 | 2664 | 0 | 6.82M | 853.5k | 36% | 49% | 15% | 676 | 1 | 1 | 0 |
| cp | 31 | 31 | 0 | 27.5k | 27.3k | 55% | 44% | 0% | 0 | 0 | 0 | 1 |
| hermes | 1902 | 1902 | 0 | 1.41M | 481.3k | 53% | 36% | 11% | 253 | 2 | 0 | 3 |
| ifchat_v1 | 710 | 710 | 0 | 1.57M | 2.45M | 70% | 30% | 0% | 0 | 7 | 0 | 4 |
| ifchat_v2 | 707 | 707 | 0 | 296.1k | 2.35M | 60% | 40% | 0% | 0 | 14 | 0 | 7 |
| kimi31b | 340 | 340 | 0 | 1.24M | 80.4k | 6% | 49% | 45% | 223 | 0 | 0 | 0 |
| math | 37 | 37 | 0 | 77.3k | 37.3k | 68% | 5% | 27% | 22 | 0 | 0 | 0 |
| multilingual | 110 | 110 | 0 | 33.2k | 285.0k | 45% | 55% | 0% | 0 | 3 | 0 | 3 |
| opencode | 1361 | 1361 | 0 | 10.95M | 582.2k | 6% | 34% | 60% | 960 | 0 | 0 | 0 |
| science | 63 | 63 | 0 | 14.3k | 23.7k | 26% | 74% | 0% | 0 | 0 | 0 | 0 |
| swe | 74 | 74 | 0 | 400.3k | 94.8k | 84% | 14% | 2% | 36 | 1 | 0 | 0 |

### p1_eval by category

| Category | Rows | Answered | Missing or error | Prompt tokens | Generated | Thinking | Answer | Tool | Empty thinking | Capped | No end token | Loop suspects |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| agentic | 65 | 65 | 0 | 141.6k | 15.9k | 27% | 49% | 24% | 21 | 0 | 0 | 1 |
| cp | 12 | 12 | 0 | 10.6k | 16.0k | 64% | 36% | 0% | 0 | 0 | 0 | 0 |
| hermes | 51 | 51 | 0 | 26.0k | 5.5k | 24% | 51% | 24% | 11 | 0 | 0 | 0 |
| ifchat_v1 | 64 | 64 | 0 | 158.3k | 230.3k | 67% | 33% | 0% | 0 | 0 | 0 | 0 |
| ifchat_v2 | 64 | 64 | 0 | 23.5k | 190.6k | 62% | 38% | 0% | 0 | 0 | 0 | 0 |
| kimi31b | 28 | 28 | 0 | 107.2k | 7.2k | 6% | 61% | 32% | 19 | 0 | 0 | 0 |
| math | 24 | 24 | 0 | 70.0k | 66.1k | 83% | 6% | 11% | 11 | 0 | 0 | 0 |
| multilingual | 64 | 64 | 0 | 16.3k | 178.4k | 46% | 54% | 0% | 0 | 3 | 0 | 3 |
| opencode | 62 | 62 | 0 | 489.3k | 25.8k | 6% | 39% | 55% | 51 | 0 | 0 | 0 |
| science | 42 | 42 | 0 | 10.3k | 13.1k | 26% | 74% | 0% | 0 | 0 | 0 | 0 |
| swe | 46 | 46 | 0 | 294.8k | 28.3k | 83% | 6% | 11% | 30 | 0 | 0 | 1 |

### p3_train by category

| Category | Rows | Answered | Missing or error | Prompt tokens | Generated | Thinking | Answer | Tool | Empty thinking | Capped | No end token | Loop suspects |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| code_cpp | 400 | 400 | 0 | 2.57M | 961.7k | 71% | 26% | 2% | 8 | 7 | 0 | 1 |
| code_csharp | 400 | 400 | 0 | 269.5k | 1.63M | 65% | 35% | 0% | 1 | 11 | 0 | 4 |
| code_go | 400 | 400 | 0 | 1.82M | 791.1k | 71% | 26% | 3% | 2 | 1 | 0 | 1 |
| code_java | 400 | 400 | 0 | 4.09M | 292.3k | 59% | 19% | 22% | 23 | 1 | 0 | 0 |
| code_rust | 400 | 400 | 0 | 866.2k | 1.93M | 75% | 25% | 0% | 7 | 21 | 0 | 5 |
| code_typescript | 400 | 400 | 0 | 3.83M | 120.0k | 53% | 19% | 29% | 17 | 0 | 0 | 0 |

### p3_eval by category

| Category | Rows | Answered | Missing or error | Prompt tokens | Generated | Thinking | Answer | Tool | Empty thinking | Capped | No end token | Loop suspects |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| code_cpp | 20 | 20 | 0 | 115.4k | 85.2k | 85% | 14% | 1% | 0 | 2 | 0 | 0 |
| code_csharp | 20 | 20 | 0 | 24.1k | 43.0k | 49% | 50% | 1% | 0 | 0 | 0 | 1 |
| code_go | 20 | 20 | 0 | 72.0k | 51.0k | 75% | 22% | 3% | 1 | 0 | 0 | 0 |
| code_java | 20 | 20 | 0 | 193.9k | 10.3k | 28% | 21% | 51% | 1 | 0 | 0 | 0 |
| code_rust | 20 | 20 | 0 | 41.0k | 82.6k | 62% | 38% | 0% | 0 | 0 | 0 | 1 |
| code_typescript | 20 | 20 | 0 | 189.3k | 7.5k | 33% | 11% | 55% | 3 | 0 | 0 | 0 |

### pimg_train by category

| Category | Rows | Answered | Missing or error | Prompt tokens | Generated | Thinking | Answer | Tool | Empty thinking | Capped | No end token | Loop suspects |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| img_chart | 70 | 70 | 0 | 28.5k | 18.5k | 83% | 17% | 0% | 0 | 0 | 0 | 0 |
| img_document | 70 | 70 | 0 | 216.6k | 6.3k | 84% | 15% | 0% | 0 | 0 | 0 | 0 |
| img_photo | 70 | 70 | 0 | 21.1k | 30.2k | 58% | 42% | 0% | 0 | 0 | 0 | 0 |
| img_scene_text | 70 | 70 | 0 | 52.1k | 12.2k | 87% | 12% | 0% | 0 | 0 | 0 | 0 |
| img_ui | 70 | 70 | 0 | 111.7k | 21.3k | 67% | 33% | 0% | 0 | 0 | 0 | 0 |
| img_webpage | 70 | 70 | 0 | 73.4k | 341.1k | 85% | 15% | 0% | 0 | 0 | 0 | 0 |

### pimg_eval by category

| Category | Rows | Answered | Missing or error | Prompt tokens | Generated | Thinking | Answer | Tool | Empty thinking | Capped | No end token | Loop suspects |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| img_chart | 8 | 8 | 0 | 3.2k | 2.9k | 87% | 13% | 0% | 0 | 0 | 0 | 0 |
| img_document | 8 | 8 | 0 | 23.7k | 843 | 82% | 17% | 0% | 0 | 0 | 0 | 0 |
| img_photo | 8 | 8 | 0 | 2.3k | 4.0k | 61% | 39% | 0% | 0 | 0 | 0 | 0 |
| img_scene_text | 8 | 8 | 0 | 5.7k | 1.5k | 89% | 11% | 0% | 0 | 0 | 0 | 0 |
| img_ui | 8 | 8 | 0 | 12.4k | 2.0k | 62% | 37% | 0% | 0 | 0 | 0 | 0 |
| img_webpage | 8 | 8 | 0 | 8.2k | 40.8k | 85% | 15% | 0% | 0 | 0 | 0 | 0 |

## Agentic runs, train (re-rendered, checked against the server's token counts)

| Runs | Sequences | Requests | Turns kept | Capped turns kept | Not kept | Tokens | Generated | Thinking | Answer | Tool | Empty thinking | Tool-call turns | Loop suspects |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 149 | 451 | 3997 | 3929 | 81 | 68 | 21.59M | 2.92M | 61% | 12% | 27% | 1554 | 3440 | 2 |

Turns not kept, by reason: completion_tokens_differ 57, finish_length 6, response_incomplete 5.

## Agentic runs, eval (re-rendered, checked against the server's token counts)

| Runs | Sequences | Requests | Turns kept | Capped turns kept | Not kept | Tokens | Generated | Thinking | Answer | Tool | Empty thinking | Tool-call turns | Loop suspects |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 6 | 18 | 132 | 131 | 3 | 1 | 824.2k | 131.5k | 59% | 9% | 32% | 38 | 113 | 0 |

Turns not kept, by reason: completion_tokens_differ 1.

Runs of arm `qwen4-27b-coder-bf16-vllm-onpolicy`: 159 finished, verdicts {'PASS': 155, 'ABORTED': 2, 'TIMEOUT': 2}; 59 tasks with a PASS (per task: min 2, median 3, max 3); held out (HARD=1,MEDIUM=2,EASY=3, seed 0): `20261218-035434-e1db19` (train-wf/wf_py_gradebook), `20261218-040038-fbad69` (train-wf/wf_rust_port_trie_py), `20261218-030755-ade5b4` (train-c3/rust_json_pointer_patch), `20261218-024926-62a40b` (train-c2/html_a11y_repair), `20261218-024935-8cedda` (train-c2/ts_form_validation), `20261218-032005-14f03a` (train-ml/cpp_matrix_feature).

## Where the generated tokens of the train split come from

| Source | Generated tokens | Share |
|---|---|---|
| Agentic runs (P2) | 2.92M | 16% |
| p1_train | 7.26M | 41% |
| p3_train | 5.73M | 32% |
| p3py_train | 1.52M | 8% |
| pimg_train | 429.6k | 2% |

## Loop suspects (43)

- p1_train `cp/05a1282a102b` cp: thinking repeat20 0.1901 repeat50 0.1215 tool 0.0, 500 generated tokens
- p1_train `hermes/5a62e7695d34` hermes: answer repeat20 0.1756 repeat50 0.1134 tool 0.0, 518 generated tokens
- p1_train `hermes/651c95f125e5` hermes: thinking repeat20 0.9591 repeat50 0.9584 tool 0.0, 24576 generated tokens
- p1_train `hermes/9df991089bbf` hermes: answer repeat20 0.3506 repeat50 0.0 tool 0.0, 111 generated tokens
- p1_train `ifchat_v1/3a66a8cbb852` ifchat_v1: thinking repeat20 0.9803 repeat50 0.9803 tool 0.0, 24576 generated tokens
- p1_train `ifchat_v1/5d641a360f72` ifchat_v1: answer repeat20 0.8275 repeat50 0.8008 tool 0.0, 24576 generated tokens
- p1_train `ifchat_v1/8f5f3a310be7` ifchat_v1: thinking repeat20 0.9084 repeat50 0.9083 tool 0.0, 24576 generated tokens
- p1_train `ifchat_v1/a152ed5336c3` ifchat_v1: thinking repeat20 0.9333 repeat50 0.9328 tool 0.0, 24576 generated tokens
- p1_train `ifchat_v2/064203d9dad3` ifchat_v2: answer repeat20 0.8822 repeat50 0.8816 tool 0.0, 24576 generated tokens
- p1_train `ifchat_v2/3ae8000439fe` ifchat_v2: answer repeat20 0.996 repeat50 0.996 tool 0.0, 24576 generated tokens
- p1_train `ifchat_v2/4d75b76b2879` ifchat_v2: answer repeat20 0.9675 repeat50 0.9675 tool 0.0, 24576 generated tokens
- p1_train `ifchat_v2/8aaf1cf66a61` ifchat_v2: thinking repeat20 0.9981 repeat50 0.9975 tool 0.0, 24576 generated tokens
- p1_train `ifchat_v2/bc9534f09c26` ifchat_v2: answer repeat20 0.9884 repeat50 0.9884 tool 0.0, 24576 generated tokens
- p1_train `ifchat_v2/d4269873f757` ifchat_v2: answer repeat20 0.995 repeat50 0.995 tool 0.0, 24576 generated tokens
- p1_train `ifchat_v2/f43178fef746` ifchat_v2: answer repeat20 0.9751 repeat50 0.9751 tool 0.0, 24576 generated tokens
- p1_train `multilingual/7f71847f5fd9` multilingual: answer repeat20 0.9933 repeat50 0.9929 tool 0.0, 24576 generated tokens
- p1_train `multilingual/cf756149603d` multilingual: answer repeat20 0.9897 repeat50 0.9897 tool 0.0, 24576 generated tokens
- p1_train `multilingual/e74575ba8a14` multilingual: answer repeat20 0.9855 repeat50 0.9855 tool 0.0, 24576 generated tokens
- p1_eval `agentic/d48d42ecd768` agentic: answer repeat20 0.5005 repeat50 0.2486 tool 0.0, 957 generated tokens
- p1_eval `multilingual/9aaedf3ad357` multilingual: answer repeat20 0.9406 repeat50 0.9382 tool 0.0, 24576 generated tokens
- p1_eval `multilingual/c537c067a475` multilingual: answer repeat20 0.9937 repeat50 0.9937 tool 0.0, 24576 generated tokens
- p1_eval `multilingual/e9be0c641dc1` multilingual: answer repeat20 0.9268 repeat50 0.9266 tool 0.0, 24576 generated tokens
- p1_eval `swe/b42aa86f0215` swe: thinking repeat20 0.3071 repeat50 0.1994 tool 0.0, 8418 generated tokens
- p3_train `code_cpp/476d13693867` code_cpp: thinking repeat20 0.1815 repeat50 0.122 tool 0.0, 2695 generated tokens
- p3_train `code_csharp/2b1ddafdd82b` code_csharp: thinking repeat20 0.2239 repeat50 0.1256 tool 0.0, 20872 generated tokens
- p3_train `code_csharp/2cf78ee41b24` code_csharp: answer repeat20 0.3162 repeat50 0.2411 tool 0.0, 1898 generated tokens
- p3_train `code_csharp/9193ac8cb078` code_csharp: answer repeat20 0.9081 repeat50 0.9051 tool 0.0, 24576 generated tokens
- p3_train `code_csharp/de887a49bb1d` code_csharp: answer repeat20 0.881 repeat50 0.8724 tool 0.0, 24576 generated tokens
- p3_train `code_go/74408462a3c5` code_go: thinking repeat20 0.9087 repeat50 0.9058 tool 0.0, 24576 generated tokens
- p3_train `code_rust/41463b738ae8` code_rust: thinking repeat20 0.217 repeat50 0.1817 tool 0.0, 2626 generated tokens
- p3_train `code_rust/4f5c933d2723` code_rust: thinking repeat20 0.5319 repeat50 0.5258 tool 0.0, 24576 generated tokens
- p3_train `code_rust/55383db71d59` code_rust: thinking repeat20 0.1589 repeat50 0.1002 tool 0.0, 18708 generated tokens
- p3_train `code_rust/940a00ba8756` code_rust: thinking repeat20 0.2353 repeat50 0.1377 tool 0.0, 751 generated tokens
- p3_train `code_rust/f3dc835677aa` code_rust: thinking repeat20 0.9309 repeat50 0.9175 tool 0.0, 24576 generated tokens
- p3_eval `code_csharp/d0f90909a2bd` code_csharp: answer repeat20 0.2525 repeat50 0.2234 tool 0.0, 3349 generated tokens
- p3_eval `code_rust/b44c540bfcd0` code_rust: thinking repeat20 0.2824 repeat50 0.1788 tool 0.0, 2759 generated tokens
- p3py_train `code_python/1d8cebbb187c` code_python: thinking repeat20 0.2453 repeat50 0.1348 tool 0.0, 2042 generated tokens
- p3py_train `code_python/922e5d7f66ee` code_python: thinking repeat20 0.3023 repeat50 0.1648 tool 0.0, 2790 generated tokens
- p3py_train `code_python/aaf4cdc9cd15` code_python: thinking repeat20 0.2098 repeat50 0.1037 tool 0.0, 10682 generated tokens
- p3py_train `code_python/cabb9ea0fadc` code_python: thinking repeat20 0.3404 repeat50 0.1893 tool 0.0, 1072 generated tokens
- p3py_train `code_python/f71320def8aa` code_python: answer repeat20 0.2956 repeat50 0.2415 tool 0.0, 1307 generated tokens
- p2_train `run-20261218-024931-ecab13` train-c2/js_syntax_repair: thinking repeat20 0.3933 repeat50 0.1851 tool 0.0, 6886 generated tokens
- p2_train `run-20261218-050757-7d1b72` train-c3/go_dependency_resolver: thinking repeat20 0.1663 repeat50 0.1216 tool 0.0, 4096 generated tokens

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
| document | 70/70 | 67/70 |
| photo | 70/70 | not scored |
| scene_text | 70/70 | 65/70 |
| ui | 70/70 | not scored |
| webpage | 70/70 | not scored |
