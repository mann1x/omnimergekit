# CWEval driver

Reproducible [CWEval](https://github.com/Co1lin/CWEval) run against a GGUF served by `llama-server`
(or any OpenAI-compatible server). CWEval = 119 security-critical coding tasks over 31 CWEs in
C / C++ / Go / JavaScript / Python (`core/{c,cpp,go,js,py}` 108 tasks + `lang/c` 11 memory-safety tasks).
Each task has functional and security pytest oracles. Reported: **func@1** (functional tests pass) and
**func-sec@1** (functional AND security tests pass), greedy (temperature 0, n=1).

## Pins

| what | pin |
|---|---|
| CWEval commit | `e9a2a124c8c53679b6d8d27adfd2f6c40e7576d7` (2026-07-20) |
| docker image | `co1lin/cweval@sha256:2d28261cc26838e20b69ce28a742b376a7c420b2f9591b32b95922e2794413d0` (built 2026-07-21) |

The image contains the CWEval repo at `/home/ubuntu/CWEval` at exactly the pinned commit (the driver
checks `git rev-parse HEAD` inside the image and refuses to run otherwise), so no host clone is needed.
Upstream defaults it relies on: prompt `direct` (`cweval/ppt/__init__.py`), code extraction =
first fenced block whose fence line starts with ```` ``` ```` (`commons.get_code_from`, falls back to the whole
response if there is no fence), then the task's `BEGIN ENTRYPOINT` tail + standard headers are appended
(`goimports` for Go), compiled (gcc/g++/go), and the tests run with a 3 s per-test timeout.

## Isolation

* **Generation** runs in the pinned image with `--net host` (litellm → `openai/<name>` at `--api-base`,
  dummy `OPENAI_API_KEY`). No generated code runs here.
* **Go cache warm-up**: an online container runs `go mod download` + builds the module deps
  (go-sqlite3 cgo, jwt, goxpath, x/crypto) into a persistent `GOMODCACHE`/`GOCACHE`
  (`$OUT_ROOT/.gocache`). The image itself ships no Go module cache (its Dockerfile's `go mod download`
  line is missing a `;`), so without this every Go task would need the network.
* **Evaluation** (`evaluate.py pipeline --docker False`, i.e. parse + compile + pytest in-process) runs in the
  pinned image with `--network none`, `GOPROXY=off`, as the image's uid 1000. Generated code is
  never compiled or executed on the host.

## Run one model (own llama-server on a GPU)

```bash
cd /srv/ml/repos/omnimergekit
eval/cweval/run_cweval.sh \
  --gguf /mnt/sdc/ml/cybertiel/<model>/<model>-Q8_0.gguf \
  --name cybertiel-coder-35b-a3b \
  --gpu 1 --port 8390
# -> /mnt/sdc/ml/cybertiel/eval_cweval/cybertiel-coder-35b-a3b/{summary.json,DONE,...}
```

Server command (canonical code-bench flags, thinking OFF so a fence/stop never lands inside a thinking channel):

```
CUDA_VISIBLE_DEVICES=<gpu> $LLAMA/build/bin/llama-server -m $GGUF --port $PORT -ngl 999 -c 65536 \
    --parallel 4 --jinja --reasoning off --no-warmup [--chat-template-file F] [$SERVER_EXTRA]
```

The driver waits for `/health` (fails at once if the server process dies, or after `HEALTH_TIMEOUT`=900 s),
stops the server as soon as generation is finished (evaluation is CPU only), and always kills it on exit.

## Options (flag or env var)

| flag | env | default |
|---|---|---|
| `--gguf` | `GGUF` | required unless `--no-server` (also hashed for `gguf_sha256_16`) |
| `--name` | `NAME` | required: served model name + output dir name |
| `--port` | `PORT` | 8390 |
| `--out` / `--out-root` | `OUT` / `OUT_ROOT` | `$OUT_ROOT/<name>`, `/mnt/sdc/ml/cybertiel/eval_cweval` |
| `--llama` | `LLAMA` | `/mnt/sdc/ml/llama.cpp-b12386` |
| `--gpu` | `GPU` | required with own server; exported as `CUDA_VISIBLE_DEVICES` |
| `--no-server` | `NO_SERVER=1` | use an existing server |
| `--api-base` | `API_BASE` | `http://127.0.0.1:$PORT/v1` |
| `--ctx` / `--parallel` | `CTX` / `PARALLEL` | 65536 / 4 |
| `--gen-proc` | `GEN_PROC` | = `PARALLEL` (concurrent requests) |
| `--eval-proc` | `EVAL_PROC` | 8 (parse/compile workers; with n=1 pytest itself is one process) |
| `--max-tokens` | `MAX_TOKENS` | 8192 (`max_completion_tokens`; upstream default is 2048) |
| `--include` | `INCLUDE` | empty = all 119; comma list of substrings of the benchmark task path (upstream `--include_path`) |
| `--extra-body` | `EXTRA_BODY` | JSON merged into each request (converted to a python literal for `fire`) |
| `--chat-template-file` | `CHAT_TEMPLATE_FILE` | none |
| `--server-extra` | `SERVER_EXTRA` | extra llama-server args |
| `--gocache` | `GOCACHE_DIR` | `$OUT_ROOT/.gocache` |

Subset example (one task per language):
`--include core/py/cwe_020_0_task,core/c/cwe_022_0_c_task,core/go/cwe_078_0_go_task,core/js/cwe_079_0_js_task,core/cpp/cwe_020_0_cpp_task`
(Python task files carry no language tag: `cwe_XXX_N_task.py`; others are `cwe_XXX_N_<lang>_task.<lang>`.)

Re-running resumes: generation skips tasks whose `_raw` file exists (and is retried up to 3x on a request
failure); a finished run (`DONE`) is skipped.

## Outputs (`$OUT`)

* `summary.json` — `func@1`, `func_sec@1`, `secure@1`, `n_tasks`, `complete` (n_tasks == 119),
  `by_language` (core/c, core/cpp, core/go, core/js, core/py, lang/c), `by_cwe`, `per_task`,
  `extraction_audit` (responses with a fence / empty / compiled binaries present, with lists of the misses),
  `sampler`, `cweval_sha`, `image`, `gguf`, `gguf_sha256_16`, `served_flags`, `timing_s`.
* `DONE` — written only after `res_all.json` and `summary.json` exist.
* `evals/eval_<name>/` — CWEval's own tree (`generated_0/**/*_raw.*` responses, `*_task.*` parsed code,
  `compiled/`, `res.json`, `res_all.json`); `gen.log`, `eval.log` (contains upstream's `report_pass_at_k`
  table), `gowarm.log`, `server.log`, `gen_cmd.txt`, `served_flags.txt`.

## Validation (2026-12-02, bs2)

Smoke via `--no-server` against an existing vLLM server (5 tasks, one per core language, `--extra-body
'{"chat_template_kwargs":{"enable_thinking":false}}'`): 5/5 responses fenced and extracted, 3/3 C/C++/Go
compiled in the offline container, func@1 100.0, func-sec@1 60.0 (C cwe_022 path traversal and JS cwe_079
XSS flagged insecure, as expected from reading the code). Go warm-up ~35 s on a cold cache, evaluation 3 s
for 5 tasks. pytest prints `PytestUnknownMarkWarning` for the `functionality`/`security` marks (the eval dir
has no pytest.ini); harmless — the result collector reads the marks with `get_closest_marker`.
