#!/usr/bin/env python3
"""omk_eval — omnimergekit unified eval runner.

One tool runs any benchmark template against any model on any backend.
Owns server lifecycle (vllm or llama.cpp), template resolution, eval
dispatch (lm-eval or the validated lcb_helpers shim), token-stats logging,
and resumable SQLite caching.

Backends:
  vllm        — `python -m vllm.entrypoints.openai.api_server ...`
                Prefers unquantized (BF16/FP16) for models that fit VRAM;
                falls back to NVFP4A16 / AWQ / GPTQ when it doesn't.
  llama       — `llama-server` over `--port N`. For Q-quants (Q6_K etc.).

Templates: see `templates/README.md`. Pass `--template <name|path>`.
Token stats: always logged as part of the protocol (prompt + completion
tokens, finish_reason distribution, p10/p50/p90 generation lengths).

Usage:
  omk_eval.py \\
    --model <path-or-hf-id> \\
    --template <name|path> \\
    --backend vllm|llama \\
    [--quant auto|bf16|fp16|nvfp4a16|awq|gptq|q6_k|q4_k_m|...] \\
    [--port 8195] \\
    [--results-dir eval_results] \\
    [--max-vram-gb 24] \\
    [--remote user@host] \\
    [--no-server]                # use an already-running server on --port

Outputs:
  <results-dir>/<bench>/<model-tag>/
    summary.json         # headline score + token stats
    samples.jsonl        # per-question dump (cleaned, passed, reason, tokens)
    sqlite_cache.sqlite  # lm-eval cache (resumable)
    server.log           # backend stdout/stderr

Documented exit codes:
  0   eval completed
  10  template not found / invalid
  20  backend failed to start
  30  eval crashed mid-run; sqlite cache preserved for resume
  40  post-run sanity check failed (empty samples, fence drift, ...)
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
TEMPLATES_DIR = REPO_ROOT / "eval" / "templates"
LCB_DIR = REPO_ROOT / "eval" / "lcb"
MPE_DIR = REPO_ROOT / "eval" / "multipl_e"
NOLIMA_DIR = REPO_ROOT / "eval" / "nolima"
RULER_DIR = REPO_ROOT / "eval" / "ruler_native"
MRCR_DIR = REPO_ROOT / "eval" / "mrcr"
AGENTIC_DIR = REPO_ROOT / "eval" / "agentic"


def log(msg: str) -> None:
    # Full ISO-8601 timestamp (date + time + tz) on EVERY line — the per-bench
    # logs are the canonical record used to recover per-template wall time, so a
    # bare HH:MM:SS (no date) is a protocol violation on multi-hour / cross-midnight
    # runs. Origin: 2026-05-24 — summary.json had no duration and logs weren't
    # date-stamped, so a dual-GPU split couldn't be planned from prior runtime.
    print(f"[omk_eval {time.strftime('%Y-%m-%dT%H:%M:%S%z')}] {msg}", flush=True)


def fatal(code: int, msg: str) -> "None":
    print(f"[omk_eval {time.strftime('%Y-%m-%dT%H:%M:%S%z')} FATAL exit={code}] {msg}",
          file=sys.stderr, flush=True)
    sys.exit(code)


def _enforce_gpu_plan(plan, backend: str) -> None:
    """Abort (exit 8) when the GPU planner refused under contention.

    gpu_planner returns source="contended" when GPUs exist but none meets the
    free-VRAM + util THRESHOLD, AND the operator did NOT opt into an unpinned
    launch. Launching anyway inherits whatever GPUs are visible and OOMs/crashes
    under a co-tenant — the 2026-06-08 T87 mk1_256k unpinned-TP=2 exit=20. Fail
    loudly here instead of feeding the broken plan into launch_{vllm,llama}.
    """
    if getattr(plan, "source", None) == "contended":
        fatal(8, f"GPU contention: gpu_planner found no free GPU for the {backend} "
                 "launch and refused an unpinned fallback (which OOMs under "
                 "contention). Free a GPU, set OMK_GPU_WAIT_S=<seconds> to wait "
                 "for one, or OMK_ALLOW_UNPINNED=1 to force the legacy unpinned "
                 "launch.")


# ── Quant detection ───────────────────────────────────────────────────────


def detect_native_quant(model_path: str) -> str:
    """Read the model's config.json (if local) to detect its quant format.
    Returns one of: 'bf16', 'fp16', 'nvfp4a16', 'awq', 'gptq', 'gguf', 'unknown'."""
    p = Path(model_path)
    if p.is_file() and p.suffix == ".gguf":
        return "gguf"
    cfg = p / "config.json"
    if not cfg.is_file():
        return "unknown"
    try:
        d = json.loads(cfg.read_text())
    except Exception:
        return "unknown"
    qc = d.get("quantization_config", {})
    qm = qc.get("quant_method", "")
    if qm == "modelopt":
        return "nvfp4a16"
    if qm == "awq":
        return "awq"
    if qm in ("gptq", "gptqmodel"):
        return "gptq"
    # No quant_config — assume native dtype
    td = d.get("torch_dtype", "")
    if "bfloat16" in td:
        return "bf16"
    if "float16" in td:
        return "fp16"
    return "unknown"


# ── Backend launchers ─────────────────────────────────────────────────────


_LIVE_SERVERS: list["ServerHandle"] = []


def _atexit_kill_all() -> None:
    """Make sure no server outlives the interpreter, even on crash."""
    for s in list(_LIVE_SERVERS):
        try:
            s.kill()
        except Exception:
            pass


import atexit as _atexit  # noqa: E402 (late import to keep top tidy)
import signal as _signal  # noqa: E402
_atexit.register(_atexit_kill_all)


def _install_signal_handlers() -> None:
    def _handler(signum, frame):
        log(f"caught signal {signum} — killing servers")
        _atexit_kill_all()
        # Re-raise default behavior
        _signal.signal(signum, _signal.SIG_DFL)
        os.kill(os.getpid(), signum)
    for sig in (_signal.SIGINT, _signal.SIGTERM, _signal.SIGHUP):
        try:
            _signal.signal(sig, _handler)
        except Exception:
            pass


_install_signal_handlers()


def kill_port(port: int, label: str = "") -> None:
    """Kill any process holding `port` before we try to bind it.

    We've hit this in prod: vllm api_server crashed but the EngineCore
    child kept GPU and port. New launch on the same port fails or, worse,
    succeeds but the engine is the old corrupt one.

    Uses `fuser` first (cleanest), falls back to `lsof`, both via
    SIGTERM then SIGKILL with a small grace.
    """
    import shutil
    try:
        subprocess.run(["fuser", "-k", "-TERM", f"{port}/tcp"],
                       stderr=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                       timeout=5, check=False)
        time.sleep(2)
        subprocess.run(["fuser", "-k", "-KILL", f"{port}/tcp"],
                       stderr=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                       timeout=5, check=False)
    except subprocess.TimeoutExpired:
        # best-effort cleanup: a slow /proc scan (seen 2026-12-21, bm-934 MPE, after generation finished) must not
        # abort the bench; the later bind / readiness check still catches a port that is really held.
        log(f"kill_port {port}{(' ' + label) if label else ''}: fuser timed out after 5 s, continuing")
    except FileNotFoundError:
        if shutil.which("lsof"):
            try:
                out = subprocess.run(["lsof", "-tiTCP:" + str(port), "-sTCP:LISTEN"],
                                     capture_output=True, text=True, timeout=5)
                for pid in out.stdout.split():
                    try:
                        os.kill(int(pid), _signal.SIGTERM)
                    except Exception:
                        pass
            except Exception:
                pass
    # Also nuke orphan vllm/llama-server processes matching the port — this
    # catches EngineCore children whose parent died.
    try:
        out = subprocess.run(["pgrep", "-f", f"--port {port}|--port={port}"],
                             capture_output=True, text=True, timeout=5)
        for pid in out.stdout.split():
            try:
                os.killpg(os.getpgid(int(pid)), _signal.SIGTERM)
            except Exception:
                try:
                    os.kill(int(pid), _signal.SIGTERM)
                except Exception:
                    pass
        time.sleep(2)
        for pid in out.stdout.split():
            try:
                os.kill(int(pid), _signal.SIGKILL)
            except Exception:
                pass
    except Exception:
        pass
    if label:
        log(f"cleared port {port} ({label})")


@dataclass
class ServerHandle:
    # proc is None for a fleet FRONT (a round-robin proxy over N backend
    # ServerHandles stored in extra["backends"]); see launch_llama_fleet.
    proc: subprocess.Popen | None
    port: int
    base_url: str
    log_path: Path
    backend: str
    extra: dict[str, Any] = field(default_factory=dict)

    def alive(self) -> bool:
        if self.proc is not None:
            return self.proc.poll() is None
        backends = self.extra.get("backends")
        if backends is not None:  # fleet front: alive while all backends are
            return bool(backends) and all(b.alive() for b in backends)
        return False

    def kill(self) -> None:
        """Kill the server AND its process group so EngineCore / llama-server
        children don't outlive the parent. Two waves: SIGTERM with 10s
        grace, then SIGKILL. Finally a port sweep in case anything orphaned.
        """
        # Drop from registry first so atexit doesn't loop
        try:
            _LIVE_SERVERS.remove(self)
        except ValueError:
            pass
        # Fleet front: shut the proxy, then tear down each backend server.
        backends = self.extra.get("backends")
        if self.proc is None and backends is not None:
            httpd = self.extra.get("httpd")
            if httpd is not None:
                try:
                    httpd.shutdown()
                    httpd.server_close()
                except Exception:
                    pass
            for b in backends:
                try:
                    b.kill()
                except Exception:
                    pass
            kill_port(self.port, label=f"post-kill {self.backend}")
            return
        if self.alive():
            log(f"stopping {self.backend} pid={self.proc.pid} (pgid={os.getpgid(self.proc.pid)})")
            try:
                os.killpg(os.getpgid(self.proc.pid), _signal.SIGTERM)
            except Exception:
                self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(os.getpgid(self.proc.pid), _signal.SIGKILL)
                except Exception:
                    self.proc.kill()
                try:
                    self.proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass
        # Final port sweep — catches orphaned EngineCore that survived the pgid kill
        kill_port(self.port, label=f"post-kill {self.backend}")


def launch_vllm(model: str, port: int, quant: str, log_path: Path,
                served_name: str, max_model_len: int = 32768,
                gpu_mem_util: float = 0.92,
                enforce_eager: bool = False,
                max_num_batched_tokens: int = 4096,
                reasoning_parser: str | None = None,
                default_chat_template_kwargs: dict | str | None = None,
                gpu_ids: list[int] | None = None,
                data_parallel_size: int = 1,
                tensor_parallel_size: int = 1,
                extra: list[str] | None = None) -> ServerHandle:
    """Launch vllm OpenAI-compatible api server. Quant 'bf16'/'fp16' →
    unquantized; 'nvfp4a16'/'awq'/'gptq' → loaded as-is from config; 'auto'
    lets vllm infer.

    CUDA-graph capture is ENABLED by default (enforce_eager=False) — the
    LCB-55 v4 NVFP4A16 run on 3090 sustained ~86 tok/s with graphs vs
    ~22 tok/s with `--enforce-eager`, a ~4× throughput win and no
    correctness regression on the 90.91% baseline. Set enforce_eager=True
    only when debugging a vLLM crash or when graph capture fails on a
    weird model/quant combo. See `feedback_backend_decision.md` and the
    LCB-55 results table for context.
    """
    cmd = [
        os.environ.get("VLLM_PYTHON", "/root/anaconda3/envs/vllm/bin/python"),
        "-m", "vllm.entrypoints.openai.api_server",
        "--model", model,
        "--served-model-name", served_name,
        "--port", str(port),
        "--gpu-memory-utilization", str(gpu_mem_util),
        "--max-model-len", str(max_model_len),
        "--max-num-batched-tokens", str(max_num_batched_tokens),
        "--trust-remote-code",
    ]
    # Replicas (data-parallel) and/or split (tensor-parallel). DP gives one
    # full model copy per GPU behind a single endpoint (the vLLM analogue of
    # the llama fleet) — the right choice when the model fits one GPU. TP>1 is
    # only for a model that must span GPUs. The planner sets these.
    if data_parallel_size and data_parallel_size > 1:
        cmd += ["--data-parallel-size", str(data_parallel_size)]
    if tensor_parallel_size and tensor_parallel_size > 1:
        cmd += ["--tensor-parallel-size", str(tensor_parallel_size)]
    if enforce_eager:
        cmd += ["--enforce-eager"]
    if reasoning_parser:
        cmd += ["--reasoning-parser", reasoning_parser]
    if default_chat_template_kwargs:
        # Accept dict (preferred — let json.dumps quote correctly) or pre-formatted
        # JSON string. Server-side default-on for kwargs like
        # `{"enable_thinking": true}` so per-request bodies don't have to repeat it.
        if isinstance(default_chat_template_kwargs, dict):
            ctk_json = json.dumps(default_chat_template_kwargs)
        else:
            ctk_json = str(default_chat_template_kwargs)
        cmd += ["--default-chat-template-kwargs", ctk_json]
    if quant in ("bf16", "auto"):
        cmd += ["--dtype", "bfloat16"]
    elif quant == "fp16":
        cmd += ["--dtype", "float16"]
    # nvfp4a16/awq/gptq: rely on config.json's quantization_config
    if extra:
        cmd += extra
    env = dict(os.environ)
    env["LD_PRELOAD"] = env.get(
        "LD_PRELOAD",
        "/root/anaconda3/envs/vllm/lib/libstdc++.so.6",
    )
    if gpu_ids:
        # Restrict vLLM to the planner-chosen GPUs. DP/TP sizes index into this
        # set, so e.g. gpu_ids=[1] + DP=1 runs entirely on physical GPU1.
        env["CUDA_VISIBLE_DEVICES"] = ",".join(str(i) for i in gpu_ids)
    # Pre-flight: clear any orphan/zombie on the port (EngineCore survivors)
    kill_port(port, label="pre-vllm")
    log(f"vllm cmd: {' '.join(shlex.quote(c) for c in cmd)}"
        + (f" [CUDA_VISIBLE_DEVICES={env['CUDA_VISIBLE_DEVICES']}]" if gpu_ids else ""))
    log_path.parent.mkdir(parents=True, exist_ok=True)
    f = open(log_path, "a")
    proc = subprocess.Popen(cmd, stdout=f, stderr=f, env=env, preexec_fn=os.setpgrp)
    h = ServerHandle(proc=proc, port=port,
                     base_url=f"http://localhost:{port}/v1",
                     log_path=log_path, backend="vllm")
    _LIVE_SERVERS.append(h)
    return h


def llama_bench_defaults(task: str) -> list[str]:
    """Per-bench mandatory llama-server flags for Gemma 4 family.

    Coding (HE/MBPP/LCB): suppress reasoning traces so the scorer sees
    answer-only output.

    Reasoning (GPQA/AIME/MMLU-Pro): deepseek-format separation + a
    reasoning budget. The budget's PRESENCE is load-bearing per the
    project rule in CLAUDE.md — without the flag Gemma 4 enters re-read
    loops on hard questions and times out. Its VALUE below is only a
    placeholder: the caller overwrites it with the template's
    thinking_token_budget (see the sync at the llama launch site), so
    the template is the authority and this number is what a template
    that declares no budget would get.

    These are applied automatically when the template's `task` matches
    a known family; a template can still override via
    `backend_args.llama_extra`.
    """
    t = (task or "").lower()
    if any(s in t for s in ("humaneval", "mbpp", "livecodebench", "lcb", "multipl")):
        return ["--jinja", "--reasoning", "off"]
    # Reasoning + IFEval + arithmetic + classification: Gemma 4 always emits
    # CoT on these, and without --reasoning-format deepseek the chat parser
    # returns content="" (the silent-empty bug). The budget is then synced
    # to the template's thinking_token_budget by the caller.
    if any(s in t for s in (
            "gpqa", "aime", "mmlu_pro", "mmlu-pro",
            "ifeval", "gsm8k", "math500", "math_500", "arc_challenge",
            "arc-challenge", "anchor")):
        return ["--reasoning-format", "deepseek",
                "--reasoning-budget", "12288"]   # placeholder; template value wins
    return []


def llamafile_bench_defaults(task: str) -> list[str]:
    """Per-bench serve flags for the first-tier `opencoti-llamafile` backend.

    Differs from `llama_bench_defaults` in ONE load-bearing way: code benches
    (HE/MBPP/LCB/MultiPL-E) use the SAME think-then-answer structure as the
    reasoning benches — `--reasoning-format deepseek` (thoughts → parsed into
    `reasoning_content`, clean answer/code left in `content`) with a budget —
    rather than `--jinja --reasoning off`.

    Why: `--reasoning off` is not broken (it correctly suppresses the <think>
    block), but on the opencoti-llamafile stack a WEAK model (e.g. Gemma-4 E2B,
    2B-effective) without the think scaffold answers a complex coding prompt
    with explanatory prose / pseudocode instead of a fenced function, so the
    code extractor finds nothing and pass@1 collapses. Strong models (128e 26B)
    emit clean code directly and are fine with reasoning-off, which is why the
    plain `llama` backend keeps it. Validated 2026-07-20 on E2B F16 + MTP:
    HumanEval 0.6% (`--reasoning off`) → 83.5% (`deepseek` + budget 12288).
    The budget here is a fallback; the caller syncs it to the template's
    `generation.thinking_token_budget` (12288 for code, 8192/24576 for
    reasoning) via the existing --reasoning-budget sync.
    """
    t = (task or "").lower()
    code = any(s in t for s in
               ("humaneval", "mbpp", "livecodebench", "lcb", "multipl"))
    return ["--jinja", "--reasoning-format", "deepseek",
            "--reasoning-budget", "12288" if code else "8192"]


def llamafile_mtp_extra(mtp_head: str, spec_n: int) -> list[str]:
    """MTP speculative-decoding serve flags for the llamafile backend.

    Lossless self-speculation via a draft-assistant head: the target verifies
    every drafted token, so output is identical to non-speculative decoding —
    only faster. `spec_n` = max draft tokens per step (`--spec-draft-n-max`).
    """
    return ["--flash-attn", "on", "--mtp-head", mtp_head,
            "--spec-type", "draft-assistant", "-ngld", "99",
            "--spec-draft-n-max", str(spec_n)]


def launch_llama(gguf: str, port: int, log_path: Path,
                 ctx: int = 32768, ngl: int = 99, parallel: int = 2,
                 extra: list[str] | None = None,
                 gpu_id: int | None = None,
                 server_bin: str | None = None,
                 server_prefix: list[str] | None = None,
                 raw_args: bool = False) -> ServerHandle:
    """Launch llama-server. For Q-quants (Q4_K_M, Q6_K, ...).

    `extra` is appended after the mandatory args; pass bench-typed flags
    via `llama_bench_defaults(template['task'])` from the caller, or set
    per-template `backend_args.llama_extra: [--flag, value, ...]`.

    `gpu_id` pins this server to a single physical GPU via CUDA_VISIBLE_DEVICES
    so it loads the FULL model there (no -ngl layer-split). None = inherit the
    caller's env unchanged (today's behavior; -ngl 99 splits across whatever is
    visible). The planner (gpu_planner.build_plan) decides the pin.

    DCA-serve / custom-binary mode (T87.pD): `server_bin` overrides the default
    `LLAMA_BIN/llama-server` (e.g. the opencoti DCA llamafile); `server_prefix`
    is inserted right after the binary (the llamafile needs `["--server"]`);
    `raw_args=True` means `extra` fully specifies the serve flags (ngl /
    parallel / fa / cache-type / --dca …) so the opinionated defaults
    (-ngl/--parallel/--no-warmup/q8_0 KV) are NOT injected — the validated DCA
    recipe is carried verbatim by the template. Set all three from
    `backend_args.{server_bin,server_prefix_args,llama_raw_serve}`.
    """
    bin_path = server_bin or (
        os.environ.get("LLAMA_BIN", "/opt/llama.cpp/build/bin") + "/llama-server")
    # Cosmopolitan APE binaries (the opencoti DCA llamafile) carry an MZ-DOS /
    # shell-script polyglot header, not ELF magic. A bare execve() of an APE
    # returns ENOEXEC ("Exec format error") when no binfmt_misc handler is
    # registered; bash silently retries via /bin/sh, but subprocess.Popen(argv)
    # does not. Prepend /bin/sh so the APE shell-stub trampolines into the real
    # binary. A normal ELF llama-server has \x7fELF magic → prefix stays empty.
    launch_prefix: list[str] = []
    try:
        with open(bin_path, "rb") as _bf:
            if _bf.read(4) != b"\x7fELF":
                launch_prefix = ["/bin/sh"]
    except OSError:
        pass
    cmd = [*launch_prefix, bin_path]
    if server_prefix:
        cmd += list(server_prefix)
    cmd += ["-m", gguf, "--port", str(port), "-c", str(ctx)]
    if not raw_args:
        cmd += [
            "-ngl", str(ngl), "--parallel", str(parallel),
            "--no-warmup",
            "--cache-type-k", "q8_0", "--cache-type-v", "q8_0",
        ]
    if extra:
        cmd += extra
    env = dict(os.environ)
    if gpu_id is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    kill_port(port, label="pre-llama")
    log(f"llama cmd: {' '.join(shlex.quote(c) for c in cmd)}"
        + (f" [CUDA_VISIBLE_DEVICES={gpu_id}]" if gpu_id is not None else ""))
    log_path.parent.mkdir(parents=True, exist_ok=True)
    f = open(log_path, "a")
    proc = subprocess.Popen(cmd, stdout=f, stderr=f, env=env, preexec_fn=os.setpgrp)
    h = ServerHandle(proc=proc, port=port,
                     base_url=f"http://localhost:{port}/v1",
                     log_path=log_path, backend="llama")
    _LIVE_SERVERS.append(h)
    return h


def _make_llama_proxy(front_port: int, backend_ports: list[int],
                      request_timeout: int = 1800):
    """A stdlib round-robin reverse proxy over N llama-server backends.

    One full-model server per GPU + this proxy = a single endpoint on
    `front_port` that fans concurrent eval requests across all GPUs (the
    implementation of the dual-server win — see feedback_dual_llama_server_per_gpu).

    stdlib-only (http.server + urllib) on purpose: omk_eval is launched with
    bare python3 by the suite shells / pod bootstrap, so aiohttp is not
    guaranteed. lm-eval issues NON-streaming chat/completions, so we buffer the
    full backend response (Content-Length set) — no chunked/streaming needed.
    Each POST is dispatched to the next backend round-robin; GETs (/v1/models)
    go to the first backend.
    """
    import http.server
    import itertools
    import threading
    import urllib.error
    import urllib.request

    rr = itertools.cycle(backend_ports)
    rr_lock = threading.Lock()

    def _next_port() -> int:
        with rr_lock:
            return next(rr)

    def _relay(handler, status: int, ctype: str, data: bytes) -> None:
        handler.send_response(status)
        handler.send_header("Content-Type", ctype)
        handler.send_header("Content-Length", str(len(data)))
        handler.end_headers()
        handler.wfile.write(data)

    class _Proxy(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):  # silence per-request stderr spam
            return

        def _forward(self, port: int, method: str, body: bytes | None) -> None:
            url = f"http://127.0.0.1:{port}{self.path}"
            headers = {"Content-Type": self.headers.get("Content-Type",
                                                         "application/json")}
            req = urllib.request.Request(url, data=body, method=method,
                                         headers=headers)
            try:
                with urllib.request.urlopen(req, timeout=request_timeout) as resp:
                    data = resp.read()
                    _relay(self, resp.status,
                           resp.headers.get("Content-Type", "application/json"),
                           data)
            except urllib.error.HTTPError as e:           # backend 4xx/5xx
                data = e.read()
                _relay(self, e.code,
                       e.headers.get("Content-Type", "application/json"), data)
            except Exception as e:                        # connect/timeout
                _relay(self, 502, "application/json",
                       json.dumps({"error": f"proxy: {e}"}).encode())

        def do_POST(self):
            length = int(self.headers.get("Content-Length", 0) or 0)
            body = self.rfile.read(length) if length else b""
            self._forward(_next_port(), "POST", body)

        def do_GET(self):
            self._forward(backend_ports[0], "GET", None)

    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", front_port), _Proxy)
    httpd.daemon_threads = True
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    return httpd, thread


def assert_external_slots_fit(port: int, template: dict, log) -> None:
    """REFUSE to eval against an already-running server whose PER-SLOT ctx cannot
    hold the template's generation budget.  Hard failure, never a warning.

    ── How llama.cpp / llamafile actually divide context ──────────────────────
        per_slot_ctx = n_ctx / n_parallel          (-c / --parallel)
    A request can NEVER generate past its own slot.  So `-c 32768 --parallel 8`
    caps every completion at 4096 tokens, and `--parallel 4` at 8192 — no matter
    what max_gen_toks the client asks for.  The server logs no error: it just
    stops early with finish_reason=length.

    ── Why this is a hard gate ────────────────────────────────────────────────
    The cut lands ONLY on the variants that think long, so it is indistinguishable
    from a real quality regression, and it silently makes cells incomparable when
    two runs used different --parallel.  It has now burned two multi-day
    investigations:
      · 2026-05  T172.4 — IFEval sweep, per-slot < reasoning_budget (SAT_COLLAPSE)
      · 2026-07-25 — the AN aime_30/ifeval_full matrix: 4093-token pins
        (= 32768/8 − 3) in v16 20/30, v19 25/30, v23 18/30, v21 16/30 while
        v9/grpo-v2 reached 15–16k and v17 never passed 1869.  Because serve logs
        are truncated on every re-serve, per-cell attribution was IMPOSSIBLE and
        all 51 cells had to be thrown away.
    omk's own launch path has been safe since P1 (gpu_planner.plan_ctx bumps ctx
    UP to fit parallel × (budget + headroom)) — but EVERY external launcher
    (`--no-server`) bypassed that.  This closes that hole for all of them.

    ── How to size a server by hand ──────────────────────────────────────────
        required_gen_per_slot = max(max_gen_toks, thinking_token_budget + 4096)
        -c  >=  parallel × required_gen_per_slot
    BOTH terms matter. They are coincidentally equal for the canonical 9-bench
    templates (12288 + 4096 = 16384 = max_gen_toks), so a thinking-only formula
    looks right and is not: `*_reeval24k` asks max_gen_toks 49152 with budget
    24576, where max_gen_toks dominates. Hence the max() below.
    e.g. `-c 131072 --parallel 8` = 128k per slot on a model whose n_ctx_train
    is 131072 — VRAM for KV is cheap, do not economise here.

    Scope: GENERATION only, deliberately. A slot must hold prompt + generation,
    but a prompt that overflows fails LOUDLY (HTTP 400 / context error) while
    generation overflow truncates SILENTLY — this gate covers the silent half.
    Long-context templates (mrcr_*, ruler_*, nolima_*) must size -c from their
    context length, not from max_gen_toks.

    /props is the source of truth: `total_slots` and
    `default_generation_settings.n_ctx` (which is ALREADY per-slot), so the real
    serving geometry is checked rather than the launcher's intent.
    """
    import urllib.request

    gen = template.get("generation", {}) or {}
    ba = template.get("backend_args", {}) or {}
    budget = int(gen.get("thinking_token_budget", 0) or 0)
    max_gen = int(gen.get("max_gen_toks", 0) or 0)
    headroom = int(ba.get("llama_content_headroom", 4096))
    required = max(budget + headroom, max_gen)
    if required <= 0:
        return
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/props", timeout=30) as r:
            props = json.loads(r.read().decode("utf-8", "replace"))
    except Exception as e:                                  # noqa: BLE001
        log(f"WARNING: could not read /props on :{port} ({e}) — cannot verify "
            f"per-slot ctx >= {required}. Proceeding UNVERIFIED.")
        return
    slots = int(props.get("total_slots") or 0)
    per_slot = int((props.get("default_generation_settings") or {}).get("n_ctx") or 0)
    if per_slot <= 0:
        log(f"WARNING: /props on :{port} exposed no per-slot n_ctx — proceeding "
            f"UNVERIFIED (need >= {required}).")
        return
    log(f"[slot-gate] external server :{port} total_slots={slots} "
        f"per_slot_ctx={per_slot} required={required} "
        f"(thinking_budget={budget} + headroom={headroom}, max_gen_toks={max_gen})")
    # ── The OTHER half of the geometry, which /props does not expose ──────────
    # The slot check above only proves the request has ROOM. It cannot see
    # --reasoning-budget, which is what actually decides how much of that room
    # the ANSWER gets: the server forces the model out of the thinking block at
    # its own budget, leaving max_gen_toks - served_budget for the answer. There
    # is no /props field for it, so an external launcher must DECLARE what it
    # served. This exists because the declaration and the template silently
    # disagreed for months: run_v9_omk.sh hardcoded RBUDGET=12288 while the
    # template asked for 8192 (gpqa) -- per-request thinking_token_budget is
    # ignored, the serve flag wins, and GPQA never once ran at its declared
    # budget. Unset = unverified (warn, proceed); set and mismatched = STOP.
    served_budget = os.environ.get("OMK_SERVED_REASONING_BUDGET", "").strip()
    if not served_budget:
        log(f"WARNING: OMK_SERVED_REASONING_BUDGET not declared by the launcher — "
            f"cannot verify the server's --reasoning-budget matches the template's "
            f"thinking_token_budget={budget}. /props does not expose it. Proceeding "
            f"UNVERIFIED; export it from the launcher to close this hole.")
    elif int(served_budget) != budget:
        raise SystemExit(
            f"\nREFUSING TO EVAL: served reasoning budget != template budget.\n"
            f"  launcher declares OMK_SERVED_REASONING_BUDGET={served_budget}\n"
            f"  template '{template.get('name')}' asks thinking_token_budget={budget}\n"
            f"  The SERVER flag wins -- the per-request value is ignored -- so the answer\n"
            f"  channel would get max_gen_toks({max_gen}) - {served_budget} = "
            f"{max_gen - int(served_budget)} tokens,\n"
            f"  not the {max_gen - budget} the template intends. Rows that spend the budget\n"
            f"  get cut mid-answer and score 0, ONLY on the variants that ruminate.\n"
            f"  FIX the launcher: serve --reasoning-budget {budget} for this template,\n"
            f"  or group templates by budget and serve once per group.\n")
    if per_slot < required:
        raise SystemExit(
            f"\nREFUSING TO EVAL: per-slot ctx {per_slot} < required {required}.\n"
            f"  server on :{port} reports total_slots={slots}, per-slot n_ctx={per_slot}\n"
            f"  template '{template.get('name')}' needs thinking_token_budget="
            f"{budget} + headroom {headroom} (max_gen_toks={max_gen})\n"
            f"  Completions would be silently truncated at ~{per_slot} tokens ONLY for\n"
            f"  the long-thinking variants — a fake quality regression.\n"
            f"  FIX the launcher: -c >= parallel x {required}"
            f"  (e.g. -c {slots * required if slots else required} --parallel {slots or 1}).\n"
            f"  Do NOT lower the template budget to make this pass.\n")


def launch_llama_fleet(gguf: str, front_port: int, gpu_ids: list[int],
                       log_path: Path, ctx: int = 32768, ngl: int = 99,
                       parallel: int = 2, extra: list[str] | None = None,
                       served_name: str = "", request_timeout: int = 1800,
                       ready_timeout: int = 720) -> ServerHandle:
    """One full-model llama-server per GPU + a round-robin proxy on front_port.

    Backends bind front_port+1..+N, each pinned to one GPU (full model, no
    -ngl split). They're removed from _LIVE_SERVERS so the returned FRONT handle
    solely owns teardown (front.kill() shuts the proxy + kills every backend).
    """
    backends: list[ServerHandle] = []
    backend_ports: list[int] = []
    for i, gid in enumerate(gpu_ids):
        bport = front_port + 1 + i
        blog = log_path.parent / f"server.gpu{gid}.{bport}.log"
        h = launch_llama(gguf, bport, blog, ctx=ctx, ngl=ngl, parallel=parallel,
                         extra=extra, gpu_id=gid)
        backends.append(h)
        backend_ports.append(bport)
    # Block until every backend's /v1/models answers (no per-backend warmup —
    # the front's wait_ready warms through the proxy, proving end-to-end).
    for h in backends:
        wait_ready(h, served_name=served_name, timeout=ready_timeout,
                   warmup=False)
    # Hand teardown ownership to the front: drop backends from the registry.
    for h in backends:
        try:
            _LIVE_SERVERS.remove(h)
        except ValueError:
            pass
    kill_port(front_port, label="pre-fleet-proxy")
    httpd, thread = _make_llama_proxy(front_port, backend_ports, request_timeout)
    log(f"llama fleet: {len(backends)} servers on GPUs {gpu_ids} "
        f"(ports {backend_ports}) behind round-robin proxy :{front_port}")
    front = ServerHandle(proc=None, port=front_port,
                         base_url=f"http://localhost:{front_port}/v1",
                         log_path=log_path, backend="llama_fleet",
                         extra={"backends": backends, "httpd": httpd,
                                "thread": thread, "backend_ports": backend_ports})
    _LIVE_SERVERS.append(front)
    return front


def wait_ready(server: ServerHandle, served_name: str = "",
               timeout: int = 720, warmup: bool = True) -> None:
    """Block until /v1/models responds AND a warmup chat-completion succeeds.

    vLLM's /v1/models can 200 before the engine is actually warm — the very
    first inference then hangs until the client's ReadTimeout. We send a
    tiny warmup request (4 tokens) before declaring ready. Adds ~3-10s,
    saves a 10-minute timeout on the first real eval task.

    Lost the first task of LCB-55 NVFP4A16 128e on 2026-05-12 to this.
    Documented in EVAL_PROTOCOL.md §v2.5.1.
    """
    import urllib.request
    log(f"waiting up to {timeout}s for {server.backend} on {server.port}")
    t0 = time.time()
    ready = False
    while time.time() - t0 < timeout:
        if not server.alive():
            fatal(20, f"{server.backend} died during startup; tail of log:\n"
                  + Path(server.log_path).read_text().splitlines()[-30:].__str__())
        try:
            req = urllib.request.Request(f"http://localhost:{server.port}/v1/models")
            with urllib.request.urlopen(req, timeout=2) as resp:
                if resp.status == 200:
                    log(f"{server.backend} /v1/models ready after {int(time.time()-t0)}s")
                    ready = True
                    break
        except Exception:
            pass
        time.sleep(2)
    if not ready:
        fatal(20, f"{server.backend} not ready after {timeout}s")
    if not warmup:
        return
    # Warmup: tiny chat-completion. Blocks until response or timeout.
    body = json.dumps({
        "model": served_name or "default",
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 4,
        "temperature": 0.0,
    }).encode()
    req = urllib.request.Request(
        f"http://localhost:{server.port}/v1/chat/completions",
        data=body, headers={"Content-Type": "application/json"})
    log("warmup chat-completion ...")
    t1 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            payload = json.loads(resp.read())
            txt = payload.get("choices", [{}])[0].get("message", {}).get("content", "")
            log(f"warmup ok after {int(time.time()-t1)}s, response: {txt!r}")
    except Exception as e:
        fatal(20, f"warmup chat-completion failed after {int(time.time()-t1)}s: {e}")


# ── Eval dispatch ─────────────────────────────────────────────────────────


def _resolve_hf_tokenizer(tokenizer: str) -> str:
    """Guard the GGUF-as-tokenizer footgun. lm-eval's `tokenizer_backend=
    huggingface` needs a real HF tokenizer (a dir with tokenizer.json /
    tokenizer_config.json, or a hub id). When `--tokenizer` is omitted, main()
    defaults it to `--model`; if `--model` is a `.gguf`, lm-eval calls
    `AutoTokenizer.from_pretrained(<binary>)` and dies ~97s in at construction
    ("not a valid JSON file") — AFTER the server booted, leaving a
    0-sample / score=null result. Fail fast here (sub-second, pre-construction)
    with an actionable message, and auto-resolve to a sibling HF dir when one
    sits next to the .gguf."""
    p = Path(tokenizer)
    if p.is_dir() and ((p / "tokenizer.json").is_file()
                       or (p / "tokenizer_config.json").is_file()):
        return tokenizer
    if p.suffix == ".gguf" or p.is_file():
        sib = p.parent
        if (sib / "tokenizer.json").is_file() or (sib / "tokenizer_config.json").is_file():
            log(f"tokenizer: --tokenizer pointed at a GGUF/file ({p.name}); "
                f"auto-resolved to sibling HF tokenizer dir {sib}")
            return str(sib)
        fatal(21,
              f"this template needs an HF tokenizer but --tokenizer resolved to a "
              f"GGUF/file ({tokenizer}). lm-eval cannot load a tokenizer from a .gguf "
              f"and would crash ~97s in at construction. Pass --tokenizer <HF model "
              f"dir or hub id> (e.g. the bf16 source dir, or google/gemma-4-26B-A4B-it). "
              f"Failing now instead of after server boot.")
    # Not a local path → assume a HF hub id (org/name); lm-eval validates it.
    return tokenizer


# Seconds the code scorer lets one program (answer + the problem's test suite) run. HF code_eval's own default is 3.0,
# sized for the original HumanEval; it kills correct HE+ answers (bs2 2026-12-15: the benchmark's reference solutions
# of HumanEval/15 and /139 need 4.5 s and 5.6 s). Owner 2026-12-15: 30 s is the default. Scores before that date: 3.0.
CODE_EVAL_TIMEOUT_DEFAULT = 30.0


def _code_eval_timeout(template: dict) -> float:
    v = (template.get("scoring") or {}).get("code_eval_timeout")
    return float(v) if v is not None else CODE_EVAL_TIMEOUT_DEFAULT


def dispatch_lm_eval(template: dict, model_tag: str, base_url: str,
                     out_dir: Path, tokenizer: str,
                     limit: int | None = None) -> int:
    """Run lm-eval against a chat-completions endpoint. Always uses
    `--use_cache <sqlite>` per project rule, always `--log_samples` for
    post-run sanity checks.

    `limit`: if set, passes `--limit N` to lm-eval (used by smoke runs).

    The function injects `thinking_token_budget=<int>` into gen_kwargs when
    the template's `generation` block carries one. vLLM's payload builder
    in lm-eval (`LocalChatCompletion._create_payload`) forwards any unknown
    gen_kwargs straight into the request body, so the budget reaches the
    server end-to-end. Activation of channel-format reasoning is done at
    the server level (via `backend_args.vllm_chat_template` +
    `backend_args.vllm_reasoning_parser`), so no per-request
    `chat_template_kwargs` plumbing is required."""
    # Durable guard: this path feeds `tokenizer` to lm-eval's HF tokenizer
    # backend. If --tokenizer was omitted and --model is a GGUF, `tokenizer`
    # is the .gguf path → AutoTokenizer crashes ~97s in at construction.
    # Auto-resolve to a sibling HF dir, or fail fast with the fix.
    tokenizer = _resolve_hf_tokenizer(tokenizer)
    cache_dir = out_dir / "sqlite_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_prefix = template["cache"]["sqlite_prefix"]
    g = template["generation"]
    ba = template.get("backend_args", {})
    # num_concurrent is the count of in-flight HTTP requests against vLLM
    # (lm-eval thread pool). It is independent of `batch_size` (which is the
    # per-request lm-eval task batch; we always run that at 1). Default to 2
    # for ~2× wall-clock speedup on reasoning tasks where the model dominates
    # latency — vLLM batches the two requests internally. See
    # memory/feedback_gpqa_parallel_slots.md.
    nconc = int(ba.get("num_concurrent", 2))
    # `max_retries` is lm-eval api_models.AsyncTemplateAPI's per-request retry
    # cap (tenacity stop_after_attempt). Upstream default is 3 — too low for
    # cloud-pod runs where two vLLM servers + two lm-eval clients on the
    # same host hit loopback TCP jitter often enough to exhaust 3 retries on
    # ~5-50 requests per long task. Bumped to 8 (deterministic exponential
    # backoff still bounded; worst-case extra latency per question is small
    # vs the cost of losing a tail-end completion to retry exhaust).
    # `request_timeout` is the per-request HTTP timeout in seconds; default
    # in api_models is 86400, but the actual ceiling we hit is set via the
    # `--http-timeout` CLI flag below (and per-template
    # `generation.http_timeout`). See memory/feedback_lm_eval_retry_tuning.md
    # and memory/feedback_lm_eval_unbound_outputs_bug.md.
    max_retries = int(ba.get("max_retries", 8))
    # `timeout` is lm-eval api_models.AsyncTemplateAPI's per-request aiohttp
    # ClientTimeout.total (seconds). Upstream default is 86400 (24h) so this
    # almost never bites for normal benches, BUT thinking-budgeted Gemma 4
    # at ~22 tok/s on a 3090 with thinking_token_budget=24576 + answer
    # phase ~5k tokens can take ~25 min/request — and we want a hard ceiling
    # so a stuck request doesn't burn an hour silently. Default 1800s
    # (30 min) — overridable per template via backend_args.request_timeout
    # or generation.http_timeout (LCB style).
    request_timeout = int(ba.get("request_timeout",
                                 g.get("http_timeout", 1800)))
    # lm-eval local-chat-completions defaults max_length to 2048-1 and
    # silently truncates long prompts (GPQA prompts hit this). Default 32768
    # matches launch_llama's default `-c 32768`; templates can override via
    # `backend_args.max_length`. See feedback_lm_eval_max_length_default.md.
    max_length = int(ba.get("max_length", 32768))
    model_args = ",".join([
        f"model={model_tag}",
        f"base_url={base_url}/chat/completions",
        f"num_concurrent={nconc}",
        f"max_retries={max_retries}",
        f"timeout={request_timeout}",
        "tokenizer_backend=huggingface",
        f"tokenizer={tokenizer}",
        f"max_length={max_length}",
        f"max_gen_toks={g.get('max_gen_toks', 2048)}",
    ])
    # lm-eval puts `seed` (default 1234) in every request body, overriding any server
    # default, so a profile seed must go through model_args. Absent -> byte-identical args.
    if g.get("seed") is not None:
        model_args += f",seed={int(g['seed'])}"
    # Build --gen_kwargs from the template's generation block plus any
    # extras (e.g. thinking_token_budget). Scalar values pass straight
    # through simple_parse_args_string; dict values do not, so any
    # client-side templating must go through `vllm_chat_template`.
    gen_kw_parts: list[str] = []
    # `thinking_token_budget` is only valid when vLLM was started with a
    # reasoning parser — without one, vLLM rejects the param with HTTP 400.
    # Skip it (and any other parser-coupled kwargs) when the template runs
    # against a vanilla vLLM config.
    has_parser = bool(ba.get("vllm_reasoning_parser") or "")
    for k in ("temperature", "top_p", "top_k", "max_gen_toks",
              "thinking_token_budget"):
        if k in g:
            if k == "thinking_token_budget" and not has_parser:
                continue
            gen_kw_parts.append(f"{k}={g[k]}")
    # vLLM accepts min_p / repeat_penalty as OpenAI-compatible extra sampling
    # params, and lm-eval forwards unknown gen_kwargs straight into the request
    # body. For the llama backend these are server-LAUNCH flags instead
    # (--min-p / --repeat-penalty, injected into llama_extra), so only forward
    # them here for vLLM to avoid llama-server rejecting unknown per-request
    # fields. Populated only when a sampler profile carries them.
    if template.get("_runtime_backend") == "vllm":
        for k in ("min_p", "repeat_penalty", "presence_penalty"):
            if k in g:
                gen_kw_parts.append(f"{k}={g[k]}")
        # vLLM's repetition penalty has no window. Never drop the key quietly:
        # an unrecorded sampler axis is a basis violation.
        if g.get("repeat_last_n") is not None:
            log(f"WARN sampler: repeat_last_n={g['repeat_last_n']} is UNSUPPORTED on vLLM "
                "(repetition penalty spans the whole context); recorded in summary.json.sampler.unsupported")
            template.setdefault("_sampler_meta", {}).setdefault("unsupported", []).append("repeat_last_n")
    cmd = [
        os.environ.get("LM_EVAL_BIN", "lm-eval"),
        "--model", "local-chat-completions",
        "--model_args", model_args,
        "--tasks", template["task"],
        "--batch_size", str(ba.get("batch_size", 1)),
        "--use_cache", str(cache_dir / f"{cache_prefix}_{model_tag}"),
        "--log_samples",
        "--output_path", str(out_dir / "lm_eval_out"),
    ]
    if gen_kw_parts:
        cmd += ["--gen_kwargs", ",".join(gen_kw_parts)]
    if ba.get("apply_chat_template", False):
        cmd += ["--apply_chat_template"]
    if ba.get("num_fewshot") is not None:
        # NB: must be `is not None`, not truthiness — `num_fewshot: 0` (force
        # zero-shot) is falsy and was silently dropped, so tasks with a nonzero
        # default fewshot (e.g. minerva_math500 = 4-shot) ran few-shot anyway.
        # For thinking models that is fatal: the 4 exemplar assistant turns are
        # rendered no-think (fewshot_as_multiturn) and collide with the final
        # <think> prefill, degenerating into early-EOS. Zero-shot CoT is the
        # canonical thinking-model math recipe; forwarding 0 makes it reachable.
        cmd += ["--num_fewshot", str(ba["num_fewshot"])]
    if ba.get("confirm_run_unsafe_code", False):
        cmd += ["--confirm_run_unsafe_code"]
        os.environ["HF_ALLOW_CODE_EVAL"] = "1"
    # Optional task-override directory: lm-eval discovers any task YAMLs under
    # this path and they shadow built-in tasks of the same name. Used for our
    # chat-aware HumanEval/HumanEval+ overrides under eval/lm_eval_tasks/.
    if ba.get("lm_eval_include_path"):
        inc = ba["lm_eval_include_path"]
        # Resolve relative to the omk_eval.py directory so templates can write
        # short paths like "lm_eval_tasks/humaneval_chat".
        if not os.path.isabs(inc):
            inc = str((Path(__file__).parent / inc).resolve())
        cmd += ["--include_path", inc]
    if limit is not None and limit > 0:
        cmd += ["--limit", str(limit)]
    # LM_EVAL_REASONING_LOG-2026-05-29: sidecar per-sample reasoning length
    _rlog = out_dir / "reasoning_log.jsonl"
    os.environ["LM_EVAL_REASONING_LOG"] = str(_rlog)
    # OMK_THINKING_DB-2026-07-26: persist the THINKING TEXT, not just its length.
    # Fix-A drops reasoning_content once content is non-empty, and the sidecar
    # above only kept len() -- so after a run the thinking was unrecoverable and
    # loop-vs-rumination could not be decided without re-running the model.
    # patch_lmeval_thinking_table.py writes it into a `thinking` table in the
    # SAME db lm-eval uses for --use_cache below, joinable by sha256(content).
    # lm-eval appends _rank{rank}.db to the --use_cache prefix; omk is
    # single-process, so rank 0. Harmless when the patch is absent (the env var
    # is simply never read).
    os.environ["OMK_THINKING_DB"] = str(
        cache_dir / f"{cache_prefix}_{model_tag}_rank0.db")
    # Execution limit of the code scorer (lm_eval_tasks/*/utils_chat*.py pass_at_k): the template's
    # `scoring.code_eval_timeout`, else CODE_EVAL_TIMEOUT_DEFAULT. Always exported (a stray caller env cannot change
    # it) and always recorded in summary.json.
    _cet = _code_eval_timeout(template)
    os.environ["OMK_CODE_EVAL_TIMEOUT"] = str(_cet)
    log(f">>> OMK_CODE_EVAL_TIMEOUT {_cet:g} s")
    log(f"lm-eval: {' '.join(shlex.quote(c) for c in cmd)}")
    return subprocess.call(cmd)


def dispatch_lcb(template: dict, model_tag: str, base_url: str,
                 out_dir: Path) -> int:
    """Run the validated lcb_helpers shim against a chat-completions endpoint."""
    g = template["generation"]
    sel = template["selection"]
    ba = template.get("backend_args", {}) or {}
    # Sqlite resume DB (2026-05-23 "all evals resume through sqlite" directive).
    # Same convention as the lm-eval backend's sqlite_cache/ dir.
    cache_dir = out_dir / "sqlite_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_prefix = template.get("cache", {}).get("sqlite_prefix", template["name"])
    cache_db = cache_dir / f"{cache_prefix}_{model_tag}.db"
    # selection.task_ids may be inline OR in a sidecar json (task_ids_file),
    # resolved relative to the repo root. Inline wins if both are present.
    task_ids = sel.get("task_ids")
    if not task_ids and sel.get("task_ids_file"):
        tf = sel["task_ids_file"]
        tf = (REPO_ROOT / tf) if not os.path.isabs(tf) else Path(tf)
        task_ids = json.loads(Path(tf).read_text())
    cmd = [
        os.environ.get("OMK_PYTHON") or (
            "/root/anaconda3/envs/omnimergekit/bin/python"
            if os.path.exists("/root/anaconda3/envs/omnimergekit/bin/python")
            else sys.executable),
        str(LCB_DIR / "lcb_llama_server.py"),
        "--name", model_tag,
        "--base-url", base_url.replace("/v1", ""),
        "--max-tokens", str(g.get("max_gen_toks", 16384)),
        "--http-timeout", str(g.get("http_timeout", 900.0)),
        "--difficulty", sel.get("difficulty", "medium"),
        "--min-date", sel.get("min_date", "2024-10-01"),
        "--cache-db", str(cache_db),
        *(["--task-ids", ",".join(task_ids)] if task_ids else []),
        # For smoke runs (n<=10) honor template `n` exactly; for full runs pad
        # by 50 so the shim's post-filter pool has enough candidates to yield n.
        # Bug 2026-05-16: lcb_medium_1_smoke (n=1) was emitting --limit 51
        # → 51 problems evaluated instead of 1. Sweep wall-time blew up ~10x.
        "--limit", str(int(template["n"]) if int(template["n"]) <= 10
                       else int(template["n"]) + 50),
        "--output", str(out_dir / "lcb_result.json"),
    ]
    # MANDATORY for Gemma 4 thinking-on: forward thinking_token_budget +
    # enable_thinking so vLLM clips thinking and force-emits an answer.
    # Without these, ~75% of problems hit max_tokens during thinking and
    # the parser drops both content+reasoning → empty FAIL.
    tb = g.get("thinking_token_budget")
    if tb is not None and int(tb) > 0:
        cmd += ["--thinking-budget", str(int(tb))]
    ctk = ba.get("vllm_default_chat_template_kwargs") or {}
    if "enable_thinking" in ctk:
        cmd += ["--enable-thinking", "true" if ctk["enable_thinking"] else "false"]
    # Per-model sampler (eval/models/<family>.yaml). Forward ONLY when a profile
    # is active, so greedy LCB runs keep a byte-identical command line (the shim
    # defaults to greedy when these flags are absent). Replaces the ad-hoc env
    # hack previously needed for sampled LCB on bs2.
    _sm = template.get("_sampler_meta") or {}
    if _sm.get("name") and _sm.get("name") != "template_default":
        for _flag, _key in (("--temperature", "temperature"), ("--top-p", "top_p"),
                            ("--top-k", "top_k"), ("--min-p", "min_p"),
                            ("--repeat-penalty", "repeat_penalty"),
                            ("--repeat-last-n", "repeat_last_n"),
                            ("--presence-penalty", "presence_penalty"),
                            ("--seed", "seed")):
            if g.get(_key) is not None:
                cmd += [_flag, str(g[_key])]
    log(f"lcb shim: {' '.join(shlex.quote(c) for c in cmd)}")
    return subprocess.call(cmd)


def dispatch_nolima(template: dict, model_tag: str, base_url: str,
                    out_dir: Path, tokenizer: str | None) -> int:
    """Run the omk-native NoLiMa runner against the chat-completions endpoint.

    Same shape as dispatch_lcb: build a subprocess.call into
    eval/nolima/nolima_runner.py with selection + generation + cache fields
    mapped to its CLI surface. The runner writes nolima_result.json which
    extract_canonical_score reads to populate summary.json. License: Adobe
    Research non-commercial research only; data pulled at runtime from
    amodaresi/NoLiMa, never vendored.
    """
    g = template["generation"]
    sel = template["selection"]
    ba = template.get("backend_args", {}) or {}

    cache_dir = out_dir / "sqlite_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    prefix = template.get("cache", {}).get("sqlite_prefix", template["name"])
    cache_db = cache_dir / f"{prefix}_{model_tag}.db"

    py = os.environ.get("OMK_PYTHON") or (
        "/root/anaconda3/envs/omnimergekit/bin/python"
        if os.path.exists("/root/anaconda3/envs/omnimergekit/bin/python")
        else sys.executable)

    # Tokenizer source: explicit `tokenizer:` field on the template wins
    # (used when the served model dir lacks a tokenizer, e.g. NVFP4A16 quant
    # serving the it tokenizer separately); otherwise fall back to the omk
    # tokenizer arg (--tokenizer or --model). Sized for accurate haystack
    # token counts.
    tok = sel.get("tokenizer") or tokenizer
    if not tok:
        log("ERROR: nolima needs --tokenizer (or selection.tokenizer in template)")
        return 11

    cmd = [
        py, str(NOLIMA_DIR / "nolima_runner.py"),
        "--name", model_tag,
        "--base-url", base_url.replace("/v1", ""),
        "--needle-set", sel.get("needle_set", "needle_set"),
        "--haystack-tier", sel.get("haystack_tier", "rand_shuffle"),
        "--haystack-book", str(sel.get("haystack_book", 1)),
        "--ctx-tokens", str(int(sel["ctx_tokens"])),
        "--depth-intervals", str(int(sel.get("depth_intervals", 26))),
        "--shifts", str(int(sel.get("shifts", 1))),
        "--hop-mode", sel.get("hop_mode", "onehop"),
        "--tests-per-row", str(int(sel.get("tests_per_row", 1))),
        "--row-limit", str(int(sel.get("row_limit", 0))),
        "--metric", ba.get("metric", "contains"),
        "--tokenizer", tok,
        "--num-concurrent", str(int(ba.get("num_concurrent", 2))),
        "--max-tokens", str(int(g.get("max_gen_toks", 192))),
        "--http-timeout", str(float(g.get("http_timeout", 900.0))),
        "--cache-db", str(cache_db),
        "--output", str(out_dir / "nolima_result.json"),
    ]
    log(f"nolima runner: {' '.join(shlex.quote(c) for c in cmd)}")
    return subprocess.call(cmd)


def dispatch_ruler_native(template: dict, model_tag: str, base_url: str,
                          out_dir: Path, tokenizer: str | None) -> int:
    """Run the omk-native RULER runner against the chat-completions endpoint.

    Same shape as dispatch_nolima: build a subprocess.call into
    eval/ruler_native/ruler_runner.py with selection + generation + cache fields
    mapped to its CLI surface. The runner writes ruler_result.json which
    extract_canonical_score reads to populate summary.json. License: NVIDIA/RULER
    Apache-2.0; runtime-cloned at /workspace/RULER (pod) or /shared/dev/RULER
    (solidpc), never vendored. The upstream string_match_all scorer
    (eval/synthetic/constants.py:25) is inlined verbatim into ruler_helpers.py
    — see ruler_helpers.py header for the inline-vs-subprocess RCA.
    """
    g = template["generation"]
    sel = template["selection"]
    ba = template.get("backend_args", {}) or {}

    cache_dir = out_dir / "sqlite_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    prefix = template.get("cache", {}).get("sqlite_prefix", template["name"])
    cache_db = cache_dir / f"{prefix}_{model_tag}.db"

    # Stage dir (upstream prepare.py output). Lives under out_dir so eval-pod
    # purge sweeps it with the rest of the run; idempotent re-launches reuse it.
    stage_dir = out_dir / "ruler_stage"

    py = os.environ.get("OMK_PYTHON") or (
        "/root/anaconda3/envs/omnimergekit/bin/python"
        if os.path.exists("/root/anaconda3/envs/omnimergekit/bin/python")
        else sys.executable)

    # Tokenizer source: same precedence as NoLiMa — explicit template field wins,
    # then the omk tokenizer arg. RULER's prepare.py needs the model's OWN
    # tokenizer so the staged inputs land at the right token count.
    tok = sel.get("tokenizer") or tokenizer
    if not tok:
        log("ERROR: ruler_native needs --tokenizer (or selection.tokenizer in template)")
        return 11

    task = sel.get("ruler_task")
    if not task:
        log("ERROR: ruler_native template missing selection.ruler_task "
            "(e.g. 'vt', 'niah_multikey_1', 'cwe', …)")
        return 11

    cmd = [
        py, str(RULER_DIR / "ruler_runner.py"),
        "--name", model_tag,
        "--base-url", base_url.replace("/v1", ""),
        "--task", task,
        "--ctx-tokens", str(int(sel["ctx_tokens"])),
        "--num-samples", str(int(sel.get("num_samples", template.get("n", 50)))),
        "--tokenizer", tok,
        "--tokenizer-type", ba.get("tokenizer_type", "hf"),
        "--model-template-type", ba.get("model_template_type", "base"),
        "--stage-dir", str(stage_dir),
        "--num-concurrent", str(int(ba.get("num_concurrent", 2))),
        "--max-tokens", str(int(g.get("max_gen_toks", 128))),
        "--http-timeout", str(float(g.get("http_timeout", 1200.0))),
        "--cache-db", str(cache_db),
        "--output", str(out_dir / "ruler_result.json"),
        "--random-seed", str(int(ba.get("random_seed", 42))),
    ]
    if ba.get("ruler_root"):
        cmd += ["--ruler-root", str(ba["ruler_root"])]
    if ba.get("system_prompt"):
        cmd += ["--system-prompt", str(ba["system_prompt"])]
    log(f"ruler_native runner: {' '.join(shlex.quote(c) for c in cmd)}")
    return subprocess.call(cmd)


def dispatch_mrcr(template: dict, model_tag: str, base_url: str,
                  out_dir: Path, tokenizer: str | None,
                  vram_gpu: int | None = None) -> int:
    """Run the omk-native OpenAI MRCR runner against the chat-completions endpoint.

    Same shape as dispatch_nolima: subprocess into eval/mrcr/mrcr_runner.py with
    selection + generation fields mapped to its CLI. The runner writes
    mrcr_result.json which extract_canonical_score reads to populate summary.json.
    License: dataset MIT (openai/mrcr), pulled at runtime, never vendored.

    MRCR is a chat task — the `prompt` IS the multi-turn message list — so thinking
    MUST be served OFF (the graded response must begin with the required hash; a
    leading <think> block fails the prefix gate → 0). `tokenizer` is unused here
    (binning is by o200k_base inside the runner), accepted for dispatch symmetry.
    """
    g = template["generation"]
    sel = template["selection"]
    ba = template.get("backend_args", {}) or {}

    cache_dir = out_dir / "sqlite_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    prefix = template.get("cache", {}).get("sqlite_prefix", template["name"])
    cache_db = cache_dir / f"{prefix}_{model_tag}.db"

    py = os.environ.get("OMK_PYTHON") or (
        "/root/anaconda3/envs/omnimergekit/bin/python"
        if os.path.exists("/root/anaconda3/envs/omnimergekit/bin/python")
        else sys.executable)

    bin_name = sel.get("mrcr_bin")
    if not bin_name:
        log("ERROR: mrcr template missing selection.mrcr_bin "
            "(e.g. '256k', '512k', '768k_synth', '1024k')")
        return 11

    needles = sel.get("needles", "2,4,8")
    if isinstance(needles, (list, tuple)):
        needles = ",".join(str(int(x)) for x in needles)

    cmd = [
        py, str(MRCR_DIR / "mrcr_runner.py"),
        "--name", model_tag,
        "--base-url", base_url.replace("/v1", ""),
        "--bin", str(bin_name),
        "--needles", str(needles),
        "--num-samples", str(int(sel.get("num_samples", template.get("n", 32)))),
        "--max-tokens", str(int(g.get("max_gen_toks", 2048))),
        "--http-timeout", str(float(g.get("http_timeout", 1800.0))),
        "--num-concurrent", str(int(ba.get("num_concurrent", 2))),
        "--enable-thinking", str(ba.get("enable_thinking", "false")).lower(),
        "--random-seed", str(int(ba.get("random_seed", 42))),
        "--cache-db", str(cache_db),
        "--output", str(out_dir / "mrcr_result.json"),
    ]
    # Peak-VRAM capture on the pinned physical GPU (omk passes the serve pin).
    # A template can also force selection.vram_gpu; the explicit pin wins.
    vg = sel.get("vram_gpu", vram_gpu)
    if vg is not None:
        cmd += ["--vram-gpu", str(int(vg))]
    log(f"mrcr runner: {' '.join(shlex.quote(c) for c in cmd)}")
    return subprocess.call(cmd)


def dispatch_agentic(template: dict, model_tag: str, base_url: str,
                     out_dir: Path, tokenizer: str | None) -> int:
    """Run a MULTI-TURN AGENTIC bench against the served chat-completions endpoint.

    Same shape as dispatch_mrcr: subprocess into eval/agentic/agentic_runner.py,
    which writes agentic_result.json for extract_canonical_score().

    `selection.harness` picks the harness:
      bfcl    inspect_evals/bfcl, `selection.dataset` = a BFCL category
              (multi_turn_base / multi_turn_long_context / multi_turn_composite).
              No docker. Deterministic state scorer, no LLM judge.
      harbor  Harbor + `selection.agent` (default terminus-2) on a downloaded
              dataset dir (terminal-bench / compilebench / aider-polyglot).
              Docker per task, DEEP context.

    `scoring.metric` chooses the HEADLINE number and it matters: for a
    degeneration hypothesis use `loop_rate`, because the task pass rate is a
    downstream proxy that only moves when a loop wrecks the task. Both are
    always recorded.

    HARBOR + DOCKER: agents run in containers, so `base_url` must be reachable
    from inside one. Serve on the docker bridge (172.17.0.1) and use
    --no-server, NEVER 0.0.0.0 — llama-server has no auth and bs2 has a public
    interface. `tokenizer` is unused (accepted for dispatch symmetry).
    """
    g = template.get("generation", {}) or {}
    sel = template.get("selection", {}) or {}
    sc = template.get("scoring", {}) or {}

    harness = sel.get("harness")
    if harness not in ("bfcl", "harbor"):
        log("ERROR: agentic template needs selection.harness = bfcl|harbor")
        return 11
    dataset = sel.get("dataset")
    if not dataset:
        log("ERROR: agentic template missing selection.dataset")
        return 11

    py = os.environ.get("OMK_PYTHON") or (
        "/root/anaconda3/envs/omnimergekit/bin/python"
        if os.path.exists("/root/anaconda3/envs/omnimergekit/bin/python")
        else sys.executable)

    cmd = [
        py, str(AGENTIC_DIR / "agentic_runner.py"),
        "--harness", str(harness),
        "--name", model_tag,
        "--base-url", base_url,
        "--out", str(out_dir),
        "--dataset", str(dataset),
        "--limit", str(int(sel.get("limit", template.get("n", 0)) or 0)),
        "--max-tokens", str(int(g.get("max_gen_toks", 32768))),
        "--temperature", str(float(g.get("temperature", 0.0))),
        "--concurrency", str(int(sel.get("concurrency", 4))),
        "--agent", str(sel.get("agent", "terminus-2")),
        "--runaway-chars", str(int(sc.get("runaway_chars", 10000))),
        "--metric", str(sc.get("metric", "pass_at_1")),
    ]
    if sel.get("enable_summarize"):
        cmd.append("--enable-summarize")
    env_dir = sel.get("harness_env") or os.environ.get("OMK_AGENTIC_ENV")
    if env_dir:
        cmd += ["--harness-env", str(env_dir)]

    log("agentic: " + " ".join(cmd))
    return subprocess.run(cmd).returncode


def dispatch_multipl(template: dict, model_tag: str, base_url: str,
                     out_dir: Path) -> int:
    """MultiPL-E backend: per-language generate (against the running
    llama-server /v1/completions) → nuprl Docker eval → aggregate pass@1.

    Resume is sqlite (eval/cache_sqlite.py) per the all-evals-through-sqlite
    rule; the per-problem JSON files the Docker eval consumes are derived from
    that cache. Writes:
      - out_dir/mpe_result.json          aggregate (macro + micro) + per-lang
      - out_dir/mpe_result.samples.jsonl one row/problem (for token-stats/sanity)
      - out_dir/generations/humaneval-<lang>/*.json   (Docker eval inputs)
      - out_dir/results/humaneval-<lang>/*.results.json + _summary.json
    """
    import glob as _glob
    g = template["generation"]
    sel = template["selection"]
    ba = template.get("backend_args", {}) or {}
    # Per-problem allowlist (21q rumination screen): selection.problems is a
    # {lang: [problem_name, ...]} map. When present it overrides langs + first-N,
    # generating ONLY the named problems per language. Falls back to langs+first-N.
    problems_map = sel.get("problems") or None
    if problems_map:
        langs = list(problems_map.keys())
    else:
        langs = sel.get("langs") or ["rs", "java", "js"]
    n = int(template.get("n", 0))
    max_tokens = int(g.get("max_gen_toks", 1024))
    mode = g.get("mode", "completion")  # chat = /v1/chat/completions + code extraction
    concurrency = int(ba.get("num_concurrent", 2))
    completions_url = base_url.replace("/v1", "") + "/v1/completions"
    py = os.environ.get("OMK_PYTHON") or (
        "/root/anaconda3/envs/omnimergekit/bin/python"
        if os.path.exists("/root/anaconda3/envs/omnimergekit/bin/python")
        else sys.executable)

    cache_dir = out_dir / "sqlite_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    prefix = template.get("cache", {}).get("sqlite_prefix", template["name"])
    cache_db = cache_dir / f"{prefix}_{model_tag}.db"

    gen_root = out_dir / "generations"
    res_root = out_dir / "results"
    per_lang: dict[str, dict] = {}
    rc_overall = 0
    # selection.suites (opt-in, default [humaneval]): also run MultiPL-E's translated MBPP split. A humaneval cell
    # keeps its bare `lang` key and dirs, so every existing template is byte-identical; other suites key as
    # `<suite>-<lang>`. Problem names differ per suite (HumanEval_* vs mbpp_*), so one sqlite cache serves both.
    suites = sel.get("suites") or ["humaneval"]
    cells = [(su, lang) for su in suites for lang in langs]
    samples_fp = (out_dir / "mpe_result.samples.jsonl").open("w")
    try:
        for suite, lang in cells:
            key = lang if suite == "humaneval" else f"{suite}-{lang}"
            gen_dir = gen_root / f"{suite}-{lang}"
            res_dir = res_root / f"{suite}-{lang}"
            gen_cmd = [
                py, str(MPE_DIR / "multipl_e_generate.py"),
                "--suite", suite,
                "--lang", lang,
                "--mode", mode,
                "--base-url", completions_url,
                "--model-name", model_tag,
                "--out-dir", str(gen_dir),
                "--max-tokens", str(max_tokens),
                # backend_args.chat_template_kwargs -> sent with every chat request (e.g. reasoning off on a server
                # whose default is thinking on). Absent -> the command line is unchanged.
                *(["--chat-template-kwargs", json.dumps(ba["chat_template_kwargs"])] if ba.get("chat_template_kwargs") else []),
                # Sampler from generation.* — defaults greedy (0.0/1.0/0) so the
                # frozen canonical MPE templates are byte-identical; shadow
                # templates (e.g. multipl_e_sampler_probe) carry the gemma vendor
                # sampler. min_p/repeat_penalty stay server-launch flags
                # (deployment-faithful — the generator never sends them).
                "--temperature", str(g.get("temperature", 0.0)),
                "--top-p", str(g.get("top_p", 1.0)),
                "--top-k", str(g.get("top_k", 0)),
                "--limit", str(0 if problems_map else (n if n > 0 else 0)),
                "--concurrency", str(concurrency),
                "--cache-db", str(cache_db),
            ]
            if problems_map:
                gen_cmd += ["--problems", ",".join(problems_map[lang])]
            log(f"mpe gen [{key}]: {' '.join(shlex.quote(c) for c in gen_cmd)}")
            grc = subprocess.call(gen_cmd)
            if grc != 0:
                log(f"mpe gen [{key}] rc={grc} (continuing to evaluate what landed)")
                rc_overall = rc_overall or grc

            eval_cmd = ["bash", str(MPE_DIR / "multipl_e_evaluate.sh"),
                        str(gen_dir), str(res_dir)]
            log(f"mpe eval [{key}]: {' '.join(shlex.quote(c) for c in eval_cmd)}")
            erc = subprocess.call(eval_cmd)
            sumf = res_dir / "_summary.json"
            if sumf.exists():
                s = json.loads(sumf.read_text())
                per_lang[key] = {"n_pass": s.get("n_pass"), "n_total": s.get("n_total"),
                                  "pass_at_1": s.get("pass_at_1")}
            else:
                per_lang[key] = {"n_pass": 0, "n_total": 0, "pass_at_1": None}
                rc_overall = rc_overall or (erc or 1)

            # Append completions to the samples file for token-stats/sanity.
            for gf in sorted(_glob.glob(str(gen_dir / "*.json"))):
                try:
                    d = json.loads(Path(gf).read_text())
                except Exception:
                    continue
                comp = (d.get("completions") or [""])[0] or ""
                tid = f"{key}::{d.get('name')}"
                samples_fp.write(json.dumps({
                    "doc_id": tid,   # uniform with lm-eval samples; token_stats dedups on this
                    "task_id": tid,
                    "resps": [[comp]],
                    "filtered_resps": [comp],
                    "completion": comp,
                }) + "\n")
    finally:
        samples_fp.close()

    scored = [v["pass_at_1"] for v in per_lang.values() if v.get("pass_at_1") is not None]
    macro = (sum(scored) / len(scored)) if scored else None
    tot_pass = sum((v.get("n_pass") or 0) for v in per_lang.values())
    tot_n = sum((v.get("n_total") or 0) for v in per_lang.values())
    micro = (tot_pass / tot_n) if tot_n else None
    result = {
        "name": model_tag,
        "langs": per_lang,
        "pass_at_1": macro,            # headline: macro mean over languages
        "pass_at_1_micro": micro,
        "n_pass": tot_pass,
        "n_total": tot_n,
        "aggregate": "macro_mean_over_langs",
    }
    (out_dir / "mpe_result.json").write_text(json.dumps(result, indent=2))
    log(f"mpe result: macro pass@1={macro} micro={micro} per_lang={per_lang}")
    return rc_overall


# ── Post-run sanity + token stats ────────────────────────────────────────


# Thinking-token / reasoning-trace patterns we want to count separately
# from "answer" tokens. The matchers cover the three forms we see in the
# wild: <think>…</think> (DeepSeek-R1, Qwen-R1), <|channel|thought…</think>
# (OpenAI o1-style), and `## Reasoning\n…\n## Final Answer` Markdown.
_REASONING_PATTERNS = [
    (r"<think>(.*?)</think>", "think_tag"),
    (r"<\|channel\|>thought(.*?)</think>", "channel_thought"),
    (r"## Reasoning(.*?)(?:## Final Answer|## Answer|$)", "markdown_reasoning"),
]


def estimate_thinking_chars(completion: str) -> tuple[int, str | None]:
    """Returns (char count inside reasoning blocks, marker kind)."""
    import re as _re
    for pat, kind in _REASONING_PATTERNS:
        m = _re.search(pat, completion, _re.DOTALL | _re.IGNORECASE)
        if m:
            return len(m.group(1)), kind
    return 0, None


def cap_report(samples_path: Path, template: dict, tokenizer_id: str | None,
               metric_key: str | None, log) -> dict:
    """Post-run generation-cap audit: did answers / thinking run into their ceiling?

    ── Why this exists ────────────────────────────────────────────────────────
    A generation ceiling does not announce itself. The completion simply stops
    mid-sentence, the scorer marks it wrong, and the cell reports a plausible
    low score. Twice now that has been mistaken for a model property:
      · 2026-05-22  GPQA 22/198 truncated at thinking_token_budget=12288; the
        9pp "regression" was the cap. Diagnosed, written into the template's
        vllm override, and then LOST because nothing checked it per-run.
      · 2026-07-28  AN aime_30/aime_100: answers pinned at 4093 tokens
        (= 16384 max_gen_toks - 12288 thinking_token_budget, minus the
        detokenize->retokenize delta). Found only by re-tokenizing samples
        months later. base 0/30 rows capped vs v27 6/30 -- a 20pp differential
        score tax read as a reasoning gap.

    ── The arithmetic that surprises people ───────────────────────────────────
        answer_allowance = max_gen_toks - thinking_token_budget
    The thinking budget is SUBTRACTED from the total generation allowance, not
    additional to it. At 16384/12288 an answer gets 4096 tokens, and only after
    the model has been forced out of its thinking block. This is independent of
    n_ctx, so a bigger context never fixes it -- the 2026-07-25 geometry
    correction (32768 -> 131072 per slot) left the pile-up exactly unchanged.

    ── Must work whatever the thinking config is ──────────────────────────────
    Reasoning lands in one of two places, and the ceiling differs:
      SPLIT  (`--reasoning-format deepseek`, a vllm reasoning parser): the
             thinking is in `reasoning_content` and never reaches the samples
             file. What we can see is the ANSWER, whose ceiling is
             `max_gen_toks - thinking_token_budget`. The thinking's own cap is
             NOT checkable from samples -- it is not there to measure.
      INLINE (reasoning off, no parser, or `<think>` kept in the text): the
             whole generation is in the content, so the ceiling is the full
             `max_gen_toks` -- and the thinking IS visible, so it is covered by
             the same length check.
    Applying the SPLIT ceiling to an INLINE cell is a false positive: inline
    content routinely runs past `max_gen - budget` with nothing wrong. So the
    regime is DETECTED per cell (sidecar key / inline markers), never assumed
    from the template declaring a budget.

    ── The regime-independent signal ──────────────────────────────────────────
    Budgets can be unset, mis-declared, or overridden by the server (the runner
    hardcoded `--reasoning-budget` for months while templates said otherwise),
    so arithmetic alone is not trustworthy. A cap has a signature that needs no
    configuration at all: **many rows stop at the exact same length**. Free
    generation produces a smooth length distribution; a ceiling produces a
    spike. So ties-at-the-maximum are the primary detector, and the arithmetic
    is used only to LABEL which ceiling was hit (`max_gen_toks`,
    `answer_allowance`, or `unexplained` when it matches neither -- which is
    itself worth surfacing, since that is what an undeclared server-side cap
    looks like).

    Returns a dict for summary.json['generation_caps'] and emits one
    `>>> OMK_CAP_CHECK` line so a grep over logs answers "was this cell capped?"
    without re-tokenizing anything.
    """
    gen = template.get("generation", {}) or {}
    max_gen = int(gen.get("max_gen_toks", 0) or 0)
    budget = int(gen.get("thinking_token_budget", 0) or 0)
    name = template.get("name")
    if max_gen <= 0 or not samples_path.exists():
        return {"status": "not_applicable",
                "reason": "no max_gen_toks in template" if max_gen <= 0 else "no samples file"}
    allowance = max_gen - budget if budget > 0 else max_gen
    # Tokenizer round-trip is not exact: the server counts tokens it generated, we count
    # tokens of the detokenized text. The observed delta is a few tokens (4093 vs 4096), so
    # a row within TOL of a ceiling is treated as sitting ON it. Without TOL the 2026-07-28
    # pile-up would have been missed entirely -- it never once landed on 4096 exactly.
    TOL = 16
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(tokenizer_id) if tokenizer_id else None
    except Exception as e:                                          # noqa: BLE001
        log(f"[cap-check] tokenizer unavailable ({e}) — cap audit SKIPPED for {name}")
        return {"status": "unverified", "reason": f"tokenizer unavailable: {e}",
                "max_gen_toks": max_gen, "thinking_token_budget": budget,
                "answer_allowance": allowance}
    if tok is None:
        return {"status": "unverified", "reason": "no tokenizer_id",
                "max_gen_toks": max_gen, "thinking_token_budget": budget,
                "answer_allowance": allowance}

    def _text(s: dict) -> str:
        """Raw generation, NOT the post-filter text.

        A generation cap applies to what the MODEL emitted, so the length has to be measured
        on that. `filtered_resps` is post-processed and on code tasks is not even a superset
        of the generation: HumanEval assembles prompt-scaffold + completion into a runnable
        program, so it is LONGER than what was generated (measured 2026-07-28: resps 242
        chars vs filtered_resps 590 on the same row). Ranking `filtered_resps` first inflated
        every code row and would eventually manufacture a false CAPPED. `resps` first fixes
        it, and is a no-op wherever the filter is pass-through -- verified on AIME, where
        resps == filtered_resps on 130/130 rows across v27 aime_30 and base aime_100, so the
        AIME cap measurements are unaffected by this change.
        """
        if isinstance(s.get("completion"), str) and s["completion"]:
            return s["completion"]
        for key in ("resps", "filtered_resps"):
            v = s.get(key)
            while isinstance(v, list) and v:
                v = v[0]
            if isinstance(v, str):
                return v
        return ""

    def _correct(s: dict) -> float | None:
        keys = [metric_key] if metric_key else []
        keys += ["exact_match", "acc", "pass_at_1", "pass@1", "score"]
        for k in keys:
            if not k or k not in s:
                continue
            v = s[k]
            if isinstance(v, dict):
                v = next(iter(v.values()), None)
            if isinstance(v, list):
                v = v[0] if v else None
            try:
                return float(v)
            except (TypeError, ValueError):
                continue
        return None

    # Markers that mean the reasoning is IN the content (so max_gen_toks is the real ceiling).
    INLINE = ("<think", "</think", "<|channel", "analysis<|message|>", "◁think▷")
    SIDECAR_KEYS = ("reasoning_content", "reasoning", "resps_reasoning", "thinking")
    seen: set = set()
    lens: list[int] = []
    corrects: list[float | None] = []
    sidecar_seen = inline_seen = False
    for i, line in enumerate(samples_path.read_text().split("\n")):
        if not line.strip():
            continue
        try:
            s = json.loads(line)
        except Exception:                                           # noqa: BLE001
            continue
        did = s.get("doc_id", s.get("task_id", f"__idx_{i}"))
        if did in seen:
            continue
        seen.add(did)
        txt = _text(s)
        if any(k in s and s[k] for k in SIDECAR_KEYS):
            sidecar_seen = True
        if any(m in txt for m in INLINE):
            inline_seen = True
        try:
            lens.append(len(tok(txt, add_special_tokens=False).input_ids))
        except Exception:                                           # noqa: BLE001
            lens.append(0)
        corrects.append(_correct(s))

    n_rows = len(lens)
    if not n_rows:
        return {"status": "unverified", "reason": "no rows parsed"}
    # Regime decides WHICH ceiling is real. Inline reasoning legitimately exceeds the answer
    # allowance, so applying that ceiling there would be a false positive.
    if inline_seen:
        regime = "inline"
    elif sidecar_seen or budget > 0:
        regime = "split"
    else:
        regime = "unknown"
    ceilings: dict[str, int] = {"max_gen_toks": max_gen}
    # A budget >= max_gen_toks leaves no answer room at all, so the "allowance" is zero or
    # negative and is not a ceiling anything can land on -- it is a misconfigured template.
    # Templates do carry vestigial budgets (humaneval_full declares 12288 while running
    # reasoning-off), so this is a real case, not a hypothetical.
    if regime != "inline" and 0 < budget < max_gen:
        ceilings["answer_allowance"] = max_gen - budget
    elif budget >= max_gen > 0:
        log(f"[cap-check] template '{name}' declares thinking_token_budget={budget} >= "
            f"max_gen_toks={max_gen}: no answer room. Treating max_gen_toks as the only "
            f"ceiling; fix the template if the budget was meant to apply.")

    longest = max(lens)
    ties_at_max = sum(1 for x in lens if x >= longest - TOL)
    # The two ceilings need DIFFERENT tests.
    #   max_gen_toks is a hard stop: nothing can exceed it, so ">= cap - TOL" is correct.
    #   answer_allowance is NOT a hard stop: it is what remains AFTER a fully-spent thinking
    #     budget, so a row that thought less legitimately writes a longer answer. Testing it
    #     as a lower bound would flag every long-answer row on a low-rumination model -- the
    #     mirror image of the bug being hunted. It is a narrow BAND: |len - allowance| <= TOL.
    hits: dict[str, list[int]] = {}
    for lbl, c in ceilings.items():
        if lbl == "max_gen_toks":
            idx = [i for i, x in enumerate(lens) if x >= c - TOL]
        else:
            idx = [i for i, x in enumerate(lens) if abs(x - c) <= TOL]
        if idx:
            hits[lbl] = idx
    matched = ",".join(hits) if hits else None
    # Primary detector: a spike at the top. Free generation does not put several independent
    # completions within a few tokens of one another at the maximum -- a ceiling does. This
    # needs no budget, no parser, and no template correctness, which is the point: the config
    # has already been wrong once (server overrode the template for months) and the samples
    # still told the truth.
    # ...but only on a sample big enough for a spike to MEAN anything. The declared ceilings
    # above are backed by arithmetic and are trustworthy at any n; this branch is pure shape,
    # so on a handful of rows "two completions within TOL of the longest" is as likely to be a
    # coincidence as a cap -- three same-format short answers land on the same length by chance.
    # Below the floor the pile-up is REPORTED but not asserted (see the log line), so a small
    # smoke can still show it without a fabricated CAPPED verdict. n=3 tripped this in the unit
    # smoke on 2026-07-28.
    MIN_PILEUP_ROWS = 10
    # ...and only when the pile-up is actually a SPIKE. The row-count floor guards against a
    # coincidence on few rows; it does nothing about the far commoner case — many rows that
    # are all SHORT. TOL is an absolute ±16-token band, so on a bench whose whole answer
    # distribution is narrower than 16 tokens ("\boxed{42}") the band swallows the entire
    # population and `ties_at_max` counts nearly every row by construction. Measured on
    # v34ab1/math500_100_wide (2026-08-07): all 100 completions were 32..63 CHARS, and the
    # branch reported "43/100 capped at an undeclared 28-token ceiling, up to 20pp of
    # truncation tax" against a 20480-token allowance. Nothing was truncated. Seven of the
    # eight `unexplained` cells in the V34 cohort are this shape (longest 28..222 tokens).
    #
    # Two independent conditions, both of which a genuine undeclared cap passes easily:
    #   ABS   a wall below MIN_ABS_CAP_TOKENS is not a wall. No serving stack silently stops
    #         generation after ~200 tokens; that length is an ANSWER, not a truncation.
    #   SPIKE a ceiling stands above the BODY — the rows that were NOT truncated. Require the
    #         bottom of the tie band to clear SPIKE_OVER_MEDIAN x the body median, so
    #         "everything is this long" cannot register as "everything stopped here". The
    #         median must exclude the tied rows: they are the suspected cap, and leaving them
    #         in lets a big pile-up drag the median up to meet itself (with them included, the
    #         genuine 4-at-2000-in-a-150..1290-body case scores median 1100 instead of 720 and
    #         is wrongly rejected).
    # Both only ever REMOVE verdicts, and the shape they remove is the one that cannot be a
    # cap — so the undeclared-cap detection this branch exists for is untouched (test CASE 6:
    # 4 rows dead at 2000 among a 150..1290 body, still CAPPED).
    MIN_ABS_CAP_TOKENS = 256
    SPIKE_OVER_MEDIAN = 2.0
    body = sorted(x for x in lens if x < longest - TOL)
    # Every row inside the tie band => no body to stand above, so the spike test has nothing
    # to say and only the absolute floor applies.
    body_median = body[len(body) // 2] if body else None
    spike = body_median is None or (longest - TOL) >= SPIKE_OVER_MEDIAN * body_median
    plausible = longest >= MIN_ABS_CAP_TOKENS and spike
    pileup = ties_at_max >= 2 and n_rows >= MIN_PILEUP_ROWS and plausible
    if not plausible and ties_at_max >= 2 and n_rows >= MIN_PILEUP_ROWS:
        why = ("below the %d-token floor for a plausible cap" % MIN_ABS_CAP_TOKENS
               if longest < MIN_ABS_CAP_TOKENS else
               "not a spike: the tie band starts at %d, under %.1fx the median of the %d "
               "un-tied rows (%d)"
               % (longest - TOL, SPIKE_OVER_MEDIAN, len(body), body_median))
        log(f"[cap-check] {ties_at_max}/{n_rows} completions tie at the longest ({longest} "
            f"tok) but that is {why}. Answers of similar length, not a cap. NOT asserting "
            "CAPPED.")
    if hits:
        capped_idx = sorted({i for idx in hits.values() for i in idx})
    elif pileup:
        # No declared ceiling explains it, yet several rows stop at the same length. That is
        # the shape of a cap nobody declared -- an undeclared server flag, a client-side
        # max_tokens, a stop condition. Surface it rather than silently pass.
        matched = "unexplained"
        capped_idx = [i for i, x in enumerate(lens) if x >= longest - TOL]
    else:
        capped_idx = []
        # Only the row-count reason belongs here now. Without the n_rows bound this message
        # also fired on the implausible-pile-up path above and blamed the sample size for a
        # rejection that had nothing to do with it ("n=100 is below the 10-row floor").
        if ties_at_max >= 2 and 3 <= n_rows < MIN_PILEUP_ROWS:
            log(f"[cap-check] {ties_at_max}/{n_rows} completions sit within {TOL} tokens of the "
                f"longest ({longest}) and no declared ceiling explains it, but n={n_rows} is "
                f"below the {MIN_PILEUP_ROWS}-row floor for calling an undeclared cap. NOT "
                f"asserting CAPPED; re-check on a full-size run if this looks like a wall.")
    capped = len(capped_idx)
    scored = [corrects[i] for i in capped_idx if corrects[i] is not None]
    capped_correct = sum(1 for c in scored if c > 0)
    pct = round(100.0 * capped / n_rows, 2) if n_rows else 0.0
    rep = {
        "status": "checked",
        "reasoning_regime": regime,   # inline | split | unknown — decides the ceiling
        "max_gen_toks": max_gen,
        "thinking_token_budget": budget,
        "answer_allowance": ceilings.get("answer_allowance"),
        "ceiling_hit": matched,       # max_gen_toks | answer_allowance | unexplained | None
        "tolerance_tokens": TOL,
        "n": n_rows,
        "max_completion_tokens": longest,
        "ties_at_max": ties_at_max,
        "capped_total": capped,
        "capped_pct": pct,
        "capped_correct": capped_correct,
        "capped_scored": len(scored),
        # Only meaningful in the split regime: reaching the answer allowance is only possible
        # once the thinking budget was spent. In inline/unknown we cannot say, and don't.
        "thinking_exhausted_inferred": (
            capped if (regime == "split" and matched == "answer_allowance") else None),
        "verdict": "CAPPED" if capped else "CLEAN",
    }
    if capped:
        # Ceiling if every capped row had instead been answered correctly. An UPPER bound,
        # generous to the capped model -- it assumes more tokens would have meant a right
        # answer, which is exactly the assumption a reader should see stated rather than
        # silently make.
        rep["score_upper_bound_note"] = (
            f"{capped}/{n_rows} rows stopped at the '{matched}' ceiling; of those, "
            f"{capped_correct}/{len(scored)} scored. Score is truncation-taxed by up to "
            f"{round(100.0 * (capped - capped_correct) / n_rows, 2)}pp.")
    log(f">>> OMK_CAP_CHECK template={name} verdict={rep['verdict']} regime={regime} "
        f"ceiling_hit={matched} max_gen_toks={max_gen} thinking_budget={budget} "
        f"answer_allowance={ceilings.get('answer_allowance')} "
        f"capped={capped}/{n_rows} ({pct}%) ties_at_max={ties_at_max} "
        f"capped_correct={capped_correct}/{len(scored)} max_completion_tokens={longest}")
    return rep


def compute_token_stats(samples_path: Path, tokenizer_id: str | None = None) -> dict:
    """Aggregate prompt/completion/thinking tokens + finish_reasons from a
    samples.jsonl file. Per protocol v2 §2.4, this block is mandatory in
    every run's summary.json — including thinking-token tracking.

    Token-count provenance (added stack@2, 2026-05-21):
    vLLM /v1/chat/completions returns usage.{prompt,completion}_tokens, but
    lm-eval's local-chat-completions adapter (`parse_generations` returns
    List[str]) discards the usage block at the API-adapter level. Both the
    SQLite cache (pickled completion string) and samples.jsonl carry the
    parsed text only. So neither source has the counts; we recover them
    here by re-tokenizing the completion text with the same tokenizer
    vLLM used (`tokenizer_id`). When `tokenizer_id` is None or the load
    raises, we soft-fail back to 0s with a 'tokenizer_unavailable' note
    — the bench's score is unaffected, only token telemetry degrades.

    Thinking tokens are estimated from the reasoning-block char count
    (~4 chars/token) — exact thinking_tokens would need parser state
    we don't preserve in the sample row.
    """
    import statistics
    if not samples_path.exists():
        return {"error": f"no samples at {samples_path}"}
    # Use split('\n'), NOT splitlines(): JSON-escaped strings can contain unicode
    # line separators (U+2028/U+2029) which splitlines() splits but json.loads
    # rejects, producing spurious half-lines. Always feed actual `\n` boundaries.
    samples = [json.loads(line) for line in samples_path.read_text().split("\n") if line.strip()]
    if not samples:
        return {"error": "samples file empty"}
    # lm-eval emits one row per (doc, filter). Collapse to unique doc_ids so the
    # n / empty / p10 stats reflect what the user actually requested.
    # NOTE (2026-05-25): the native LCB/MPE runners write one row per problem keyed
    # on `task_id` with NO `doc_id` field. Deduping on a missing key made every row
    # alias to doc_id=None, collapsing 55/100/300 problems to a single record (n=1)
    # and reporting record-0's length as the whole distribution. Fall back to
    # `task_id`, then to the row index, so non-lm-eval samples are never collapsed.
    seen_docs: set = set()
    uniq_samples = []
    for i, s in enumerate(samples):
        did = s.get("doc_id")
        if did is None:
            did = s.get("task_id")
        if did is None:
            did = f"__idx_{i}"        # no id at all → unique per row, never dedup
        if did in seen_docs:
            continue
        seen_docs.add(did)
        uniq_samples.append(s)
    samples = uniq_samples

    def _completion_text(s: dict) -> str:
        # Direct field (set by our own adapters).
        if isinstance(s.get("completion"), str) and s["completion"]:
            return s["completion"]
        # lm-eval API path: resps = [[text]] or filtered_resps = [text]
        for key in ("resps", "filtered_resps"):
            v = s.get(key)
            while isinstance(v, list) and v:
                v = v[0]
            if isinstance(v, str):
                return v
        return ""

    # Try to recover token counts by re-tokenizing the completion text
    # with the same tokenizer vLLM served. Soft-fail: on any error
    # (missing transformers, bad path, OOM) we leave the per-sample
    # zeros lm-eval emits and record the reason in the stats dict.
    tok = None
    tok_note: str | None = None
    if tokenizer_id:
        try:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(
                tokenizer_id, trust_remote_code=True, use_fast=True
            )
        except Exception as e:  # pragma: no cover — soft-fail telemetry
            tok = None
            tok_note = f"tokenizer_unavailable: {type(e).__name__}: {e}"

    def _ct_count(s: dict) -> int:
        raw = s.get("completion_tokens")
        if isinstance(raw, int) and raw > 0:
            return raw
        if tok is None:
            return 0
        text = _completion_text(s)
        if not text:
            return 0
        try:
            return len(tok(text, add_special_tokens=False).input_ids)
        except Exception:
            return 0

    pt = [s.get("prompt_tokens") or 0 for s in samples]
    ct = [_ct_count(s) for s in samples]
    cl = [len(_completion_text(s)) for s in samples]
    fr: dict[str, int] = {}
    thinking_chars = []
    thinking_kinds: dict[str, int] = {}
    for s in samples:
        k = str(s.get("finish_reason"))
        fr[k] = fr.get(k, 0) + 1
        tk_chars, kind = estimate_thinking_chars(_completion_text(s))
        thinking_chars.append(tk_chars)
        if kind:
            thinking_kinds[kind] = thinking_kinds.get(kind, 0) + 1
    empty = sum(1 for s in samples if not _completion_text(s).strip())
    # ~4 chars/token estimate
    thinking_tokens_est = [c // 4 for c in thinking_chars]
    if tok is not None:
        ct_method = f"tokenizer:{tokenizer_id}"
    elif tokenizer_id is None:
        ct_method = "usage_field_only"
    else:
        ct_method = "fallback_zero"
    ct_block: dict = {
        "sum": sum(ct),
        "p10": sorted(ct)[len(ct) // 10] if ct else 0,
        "p50": int(statistics.median(ct)) if ct else 0,
        "p90": sorted(ct)[len(ct) * 9 // 10] if ct else 0,
        "max": max(ct) if ct else 0,
        "method": ct_method,
    }
    if tok_note:
        ct_block["note"] = tok_note
    return {
        "n": len(samples),
        "prompt_tokens": {
            "sum": sum(pt),
            "p10": sorted(pt)[len(pt) // 10] if pt else 0,
            "p50": int(statistics.median(pt)) if pt else 0,
            "p90": sorted(pt)[len(pt) * 9 // 10] if pt else 0,
            "max": max(pt) if pt else 0,
        },
        "completion_tokens": ct_block,
        "thinking_tokens_est": {
            "method": "len(reasoning_block) // 4",
            "sum": sum(thinking_tokens_est),
            "p50": int(statistics.median(thinking_tokens_est)) if thinking_tokens_est else 0,
            "p90": sorted(thinking_tokens_est)[len(thinking_tokens_est) * 9 // 10] if thinking_tokens_est else 0,
            "max": max(thinking_tokens_est) if thinking_tokens_est else 0,
            "kinds": thinking_kinds,
            "ratio_of_completion": (
                round(sum(thinking_tokens_est) / max(sum(ct), 1), 3)
            ),
        },
        "completion_chars": {
            "p10": sorted(cl)[len(cl) // 10] if cl else 0,
            "p50": int(statistics.median(cl)) if cl else 0,
            "p90": sorted(cl)[len(cl) * 9 // 10] if cl else 0,
            "max": max(cl) if cl else 0,
        },
        "finish_reasons": fr,
        "empty_completions": empty,
    }


def sanity_check(stats: dict, expected_n: int, sanity_cfg: dict | None = None) -> list[str]:
    """Post-run gating. Returns a list of warnings; non-empty = fail.

    `sanity_cfg` is the optional `sanity:` block from the template. Supported keys:
      - `min_p10_chars` (int, default 60) — minimum p10 completion length in chars.
        Lower this for short-answer benches (MCQ, IFEval one-liners, ARC letters).

    Defensive against `stats == {"error": "..."}` (compute_token_stats returns
    that when the samples file is missing or empty — typically because lm-eval
    crashed before producing any samples). In that case we surface the error
    as a single warning rather than KeyError'ing on a missing 'n'/'completion_chars'."""
    cfg = sanity_cfg or {}
    min_p10 = int(cfg.get("min_p10_chars", 60))
    warns: list[str] = []
    if "error" in stats:
        warns.append(f"stats error: {stats['error']}")
        return warns
    if stats.get("n") != expected_n:
        warns.append(f"sample count {stats.get('n')} != expected {expected_n}")
    if stats.get("empty_completions", 0) > max(expected_n // 20, 0):
        warns.append(f"too many empty completions: {stats.get('empty_completions')}")
    p10 = (stats.get("completion_chars") or {}).get("p10", 0)
    if p10 < min_p10:
        warns.append(f"p10 completion length {p10} < {min_p10} chars")
    return warns


# ── Score extraction ─────────────────────────────────────────────────────


def extract_canonical_score(template: dict, out_dir: Path) -> tuple[float | None, dict]:
    """Pull the canonical headline score for a finished bench, plus the
    full metric dict for the row.

    Strategy:
      - lm-eval backend: load the latest results_*.json under
        out_dir/**/lm_eval_out/**/results_*.json. The task name comes from
        template['task']; pick the metric specified by
        template['scoring']['metric'] (default "exact_match") and the
        filter under template['scoring']['filter'] (default "flexible-extract"
        or "none"). Fall back to the first numeric metric on that task.
      - lcb_custom backend: load out_dir/lcb_result.json and return
        `pass_at_1` as the score.

    Returns (score, score_dict). score may be None if no result file was
    written (eval crashed early).
    """
    backend = template.get("backend", "lm-eval")
    scoring = template.get("scoring") or {}
    if backend == "lcb_custom":
        rj = out_dir / "lcb_result.json"
        if not rj.exists():
            return None, {}
        try:
            d = json.loads(rj.read_text())
        except Exception as e:  # pragma: no cover
            return None, {"error": f"lcb_result.json parse: {e}"}
        score = d.get("pass_at_1")
        score_dict = {
            "pass_at_1": d.get("pass_at_1"),
            "n_pass": d.get("n_pass"),
            "n": d.get("n"),
        }
        return (float(score) if score is not None else None), score_dict

    if backend == "nolima":
        rj = out_dir / "nolima_result.json"
        if not rj.exists():
            return None, {}
        try:
            d = json.loads(rj.read_text())
        except Exception as e:  # pragma: no cover
            return None, {"error": f"nolima_result.json parse: {e}"}
        score = d.get("pass_at_1") if d.get("pass_at_1") is not None else d.get("accuracy")
        score_dict = {
            "pass_at_1": d.get("pass_at_1"),
            "accuracy": d.get("accuracy"),
            "n_pass": d.get("n_pass"),
            "n": d.get("n"),
            "ctx_tokens": d.get("ctx_tokens"),
            "metric": d.get("metric"),
            "needle_set": d.get("needle_set"),
            "hop_mode": d.get("hop_mode"),
        }
        return (float(score) if score is not None else None), score_dict

    if backend == "ruler_native":
        rj = out_dir / "ruler_result.json"
        if not rj.exists():
            return None, {}
        try:
            d = json.loads(rj.read_text())
        except Exception as e:  # pragma: no cover
            return None, {"error": f"ruler_result.json parse: {e}"}
        # Headline = pass_at_1 (omk canonical 0-1 scale). RULER also records
        # the raw 0-100 `score` under that key — keep both in the dict for
        # provenance against published RULER numbers.
        score = d.get("pass_at_1") if d.get("pass_at_1") is not None else d.get("accuracy")
        score_dict = {
            "pass_at_1": d.get("pass_at_1"),
            "accuracy": d.get("accuracy"),
            "score": d.get("score"),           # 0-100 (RULER convention)
            "n": d.get("n"),
            "missing": d.get("missing"),
            "task": d.get("task"),
            "ctx_tokens": d.get("ctx_tokens"),
            "num_samples": d.get("num_samples"),
            "metric": d.get("metric"),         # "string_match_all"/"string_match_part"
            "fresh_empty": d.get("fresh_empty"),
            "fresh_lenhit": d.get("fresh_lenhit"),
        }
        return (float(score) if score is not None else None), score_dict

    if backend == "mrcr":
        rj = out_dir / "mrcr_result.json"
        if not rj.exists():
            return None, {}
        try:
            d = json.loads(rj.read_text())
        except Exception as e:  # pragma: no cover
            return None, {"error": f"mrcr_result.json parse: {e}"}
        # Headline = pass_at_1 = mean SequenceMatcher ratio over samples (0-1).
        score = d.get("pass_at_1")
        score_dict = {
            "pass_at_1": d.get("pass_at_1"),
            "accuracy": d.get("accuracy"),
            "metric": d.get("metric"),             # sequence_matcher_ratio
            "bin": d.get("bin"),
            "ctx_tokens": d.get("ctx_tokens"),
            "n": d.get("n"),
            "num_samples": d.get("num_samples"),
            "needles": d.get("needles"),
            "per_needle_mean": d.get("per_needle_mean"),
            "o200k_tokens_median": d.get("o200k_tokens_median"),
            "prompt_tokens_median": d.get("prompt_tokens_median"),
            "content_empty": d.get("content_empty"),
            "prefix_miss": d.get("prefix_miss"),
            "errors": d.get("errors"),
            # T87.pD perf overview: server-reported prefill/gen tok/s + peak VRAM.
            "prefill_tok_s": d.get("prefill_tok_s"),
            "gen_tok_s": d.get("gen_tok_s"),
            "wall_s_median": d.get("wall_s_median"),
            "vram_peak_mib": d.get("vram_peak_mib"),
        }
        return (float(score) if score is not None else None), score_dict

    if backend == "agentic":
        rj = out_dir / "agentic_result.json"
        if not rj.exists():
            return None, {}
        try:
            d = json.loads(rj.read_text())
        except Exception as e:  # pragma: no cover
            return None, {"error": f"agentic_result.json parse: {e}"}
        # Headline is whatever the template declared (pass_at_1 or loop_rate);
        # the runner already resolved it into "score". Keep BOTH plus the
        # degeneration detail, because a pass-rate null on a degeneration
        # hypothesis is not evidence of absence.
        score = d.get("score")
        score_dict = {
            "pass_at_1": d.get("pass_at_1"),
            "loop_rate": d.get("loop_rate"),
            "n_looped": d.get("n_looped"),
            "n_pass": d.get("n_pass"),
            "n": d.get("n"),
            "rep_turns": d.get("rep_turns"),
            "runchar_turns": d.get("runchar_turns"),
            "runaway_turns": d.get("runaway_turns"),
            "runaway_chars": d.get("runaway_chars"),
            "reasoning_turns": d.get("reasoning_turns"),
            "reasoning_p50": d.get("reasoning_p50"),
            "reasoning_p90": d.get("reasoning_p90"),
            "reasoning_max": d.get("reasoning_max"),
            "cap_hits": d.get("cap_hits"),
            "errors": d.get("errors"),
            "out_tokens": d.get("out_tokens"),
            "cache_read_frac": d.get("cache_read_frac"),
            "harness": d.get("harness"),
            "agent": d.get("agent"),
            "dataset": d.get("dataset"),
            "enable_summarize": d.get("enable_summarize"),
            "metric": d.get("metric"),
        }
        return (float(score) if score is not None else None), score_dict

    if backend == "multipl_e":
        rj = out_dir / "mpe_result.json"
        if not rj.exists():
            return None, {}
        try:
            d = json.loads(rj.read_text())
        except Exception as e:  # pragma: no cover
            return None, {"error": f"mpe_result.json parse: {e}"}
        # Headline = macro-average pass@1 across languages (each lang weighted
        # equally); also surface micro + per-lang for the score dict / card.
        score = d.get("pass_at_1")
        score_dict = {
            "pass_at_1": d.get("pass_at_1"),            # macro mean over langs
            "pass_at_1_micro": d.get("pass_at_1_micro"),
            "n_pass": d.get("n_pass"),
            "n_total": d.get("n_total"),
            "aggregate": d.get("aggregate"),
        }
        for lang, v in (d.get("langs") or {}).items():
            score_dict[f"{lang}_pass_at_1"] = v.get("pass_at_1")
        return (float(score) if score is not None else None), score_dict

    # lm-eval path
    results = list(out_dir.glob("**/lm_eval_out/**/results_*.json"))
    if not results:
        return None, {}
    results.sort()
    rj = results[-1]
    try:
        d = json.loads(rj.read_text())
    except Exception as e:  # pragma: no cover
        return None, {"error": f"results.json parse: {e}"}
    task_results = (d.get("results") or {})
    # Pick the task block: prefer template['task'] exactly; else any single task.
    want_task = template.get("task", "")
    if want_task in task_results:
        block = task_results[want_task]
    elif len(task_results) == 1:
        block = next(iter(task_results.values()))
    else:
        # Try fuzzy match (e.g. "gpqa_diamond_cot_zeroshot" when template says "gpqa_diamond")
        block = None
        for k, v in task_results.items():
            if want_task and (k.startswith(want_task) or want_task.startswith(k)):
                block = v
                break
        if block is None:
            return None, {"error": f"no matching task block; have {list(task_results)}"}
    # Build a {metric: value} dict — only numeric, non-stderr, non-alias keys.
    score_dict = {}
    for k, v in block.items():
        if k == "alias" or "_stderr" in k:
            continue
        if isinstance(v, (int, float)):
            score_dict[k] = float(v)
    if not score_dict:
        return None, {"error": "no numeric metrics in result block"}
    # Choose the headline metric using template['scoring']:
    #   prefer "<metric>,<filter>" exact match; else first key starting with <metric>
    want_metric = scoring.get("metric", "exact_match")
    want_filter = scoring.get("filter", "")

    # Metric-name ALIASES. The same quantity is spelled differently by different
    # lm-eval task variants: stock `humaneval` emits "pass_at_1,build_predictions"
    # while our `humaneval_chat` custom task emits "pass@1,extract_chat". A
    # template declaring one spelling must still match the other, or the lookup
    # falls through to the last resort below. (2026-09-08: it did exactly that
    # and reported humaneval = 164.0 -- the sample COUNT -- for a run whose real
    # pass@1 was 0.8963.)
    _ALIASES = {
        "pass_at_1": ["pass_at_1", "pass@1"],
        "pass@1": ["pass@1", "pass_at_1"],
    }
    cand_metrics = _ALIASES.get(want_metric, [want_metric])

    for wm in cand_metrics:
        fk = f"{wm},{want_filter}" if want_filter else None
        if fk and fk in score_dict:
            return score_dict[fk], score_dict
    preferred_filters = ["flexible-extract", "math_verify", "extract_chat",
                         "remove_whitespace", "none", "strict-match"]
    for wm in cand_metrics:
        matches = [k for k in score_dict if k.startswith(f"{wm},")]
        if not matches:
            continue
        # Prefer canonical extractors over generic "none" / "strict-match".
        for pf in preferred_filters:
            ck = f"{wm},{pf}"
            if ck in score_dict:
                return score_dict[ck], score_dict
        return score_dict[matches[0]], score_dict

    # LAST RESORT. Never hand back an arbitrary key: lm-eval mixes bookkeeping
    # entries ("sample_len" = row count) into the same dict, and returning the
    # first one produces a number that LOOKS like a score and is not. A wrong
    # plausible score is far worse than a missing one -- it lands in a table.
    _NON_SCORE = {"sample_len", "samples", "n", "alias", "num_samples"}
    usable = {k: v for k, v in score_dict.items()
              if k.split(",")[0] not in _NON_SCORE
              and isinstance(v, (int, float)) and 0.0 <= float(v) <= 1.0}
    if not usable:
        return None, {"error": "no score-like metric found "
                               f"(declared metric={want_metric!r} filter={want_filter!r}; "
                               f"available={sorted(score_dict)})",
                      **score_dict}
    fk = next(iter(usable))
    log(f"WARNING: declared metric {want_metric!r} not found; "
        f"falling back to {fk!r} (available: {sorted(score_dict)})")
    return usable[fk], score_dict


# ── CLI ──────────────────────────────────────────────────────────────────


_TASK_DEPS: dict[str, list[str]] = {
    # lm-eval task name (or prefix-match) → required importable modules
    "minerva_math": ["sympy", "math_verify", "antlr4"],
    "math500": ["sympy", "math_verify", "antlr4"],
    "math_500": ["sympy", "math_verify", "antlr4"],
    "aime": ["sympy", "math_verify", "antlr4"],
    "ifeval": ["langdetect", "immutabledict", "nltk"],
    "livecodebench": ["datasets"],
    "lcb": ["datasets"],
    "multipl": ["datasets"],   # MultiPL-E: HF dataset load + nuprl Docker eval
    "humaneval": [],
    "mbpp": [],
    "gpqa": [],
    "arc": [],
    "gsm8k": [],
}


def _resolve_required_deps(template: dict) -> list[str]:
    needs: set[str] = set()
    # Template-declared explicit deps (highest authority)
    deps = template.get("dependencies") or {}
    for m in deps.get("python_modules") or []:
        needs.add(str(m))
    # Implicit per-task knowledge
    task = (template.get("task") or "").lower()
    for key, mods in _TASK_DEPS.items():
        if key in task:
            needs.update(mods)
    # Always-required core
    needs.update({"lm_eval"})
    return sorted(needs)


def _check_dependencies(template: dict) -> None:
    """Pre-flight: verify required Python modules are importable.

    Aborts (exit 6) before launching any server if anything's missing,
    so a chain-runner fails fast at the broken template instead of
    losing hours to a half-done suite.
    """
    import importlib.util
    required = _resolve_required_deps(template)
    missing = [m for m in required if importlib.util.find_spec(m) is None]
    if missing:
        log(f"DEP CHECK FAIL: template={template.get('name')} task={template.get('task')}")
        log(f"  missing modules: {missing}")
        log(f"  required: {required}")
        # Best-effort install hint based on known mappings
        # ALWAYS spell the interpreter. A bare `pip` is how the 2026-09-08 pod
        # incident happened: `pip install lm-eval[api,ifeval,math]==0.4.11` ran
        # the SYSTEM pip, so lm_eval+extras landed in
        # /usr/local/lib/python3.10/dist-packages while omk_eval ran from
        # /workspace/venv-omk (built without --system-site-packages) and saw
        # none of it. The command was right; the interpreter was not.
        PIP = f"{sys.executable} -m pip"
        hints = []
        if any(m in missing for m in ("sympy", "math_verify", "antlr4")):
            hints.append(f"{PIP} install 'lm-eval[math]' sympy math_verify antlr4-python3-runtime==4.11")
        if any(m in missing for m in ("langdetect", "immutabledict", "nltk")):
            hints.append(f"{PIP} install 'lm-eval[ifeval]' langdetect immutabledict nltk")
        if "lm_eval" in missing:
            hints.append(f"{PIP} install -r <omk>/requirements-eval.txt")
        for h in hints:
            log(f"  hint: {h}")
        fatal(6, f"dependency pre-flight failed: missing {missing}")
    log(f"dep check OK ({len(required)} modules) on {sys.executable}: {required}")


def _check_ruler_native(template: dict) -> None:
    """Pre-flight for the ruler_native backend: RULER clone + synthetic-generator
    python modules + nltk punkt corpora + the selected task's haystack/qa corpus.

    Aborts (exit 6) BEFORE serving a model so a chain fails fast at the broken
    bench instead of losing the whole run to prepare.py's exit-0-masked child
    crash or a deep FileNotFoundError. The generic `_check_dependencies` can't
    catch these — ruler_native templates carry `task: ruler`, which maps to no
    `_TASK_DEPS` entry, and the haystack corpus is a data file, not a module.
    Origin: 2026-06-08 T87 niah_multikey_1 → missing PaulGrahamEssays.json.
    """
    if (template.get("backend") or "") != "ruler_native":
        return
    task = ((template.get("selection") or {}).get("ruler_task") or "").strip()
    if not task:
        return  # dispatch_ruler_native already errors clearly on a missing task
    sys.path.insert(0, str(RULER_DIR))
    try:
        from ruler_helpers import ruler_native_readiness
    except Exception as e:
        fatal(6, f"ruler_native preflight: cannot import ruler_helpers from "
                 f"{RULER_DIR}: {e}")
    problems = ruler_native_readiness(task)
    if problems:
        log(f"RULER NATIVE PREFLIGHT FAIL: template={template.get('name')} task={task}")
        for p in problems:
            log(f"  - {p}")
        fatal(6, f"ruler_native preflight failed for task '{task}': "
                 f"{len(problems)} problem(s) — see log above for fix commands")
    log(f"ruler_native preflight OK (task={task})")


def _check_mrcr(template: dict) -> None:
    """Pre-flight for the mrcr backend: tiktoken/pandas/pyarrow/hf_hub imports +
    the o200k_base encoding (first-run BPE fetch) + a known bin name. Aborts
    (exit 6) BEFORE serving so a chain fails fast at the broken bench instead of
    losing the whole run. No-op for every other backend."""
    if (template.get("backend") or "") != "mrcr":
        return
    bin_name = ((template.get("selection") or {}).get("mrcr_bin") or "").strip() or None
    sys.path.insert(0, str(MRCR_DIR))
    try:
        from mrcr_helpers import mrcr_native_readiness
    except Exception as e:
        fatal(6, f"mrcr preflight: cannot import mrcr_helpers from {MRCR_DIR}: {e}")
    problems = mrcr_native_readiness(bin_name)
    if problems:
        log(f"MRCR PREFLIGHT FAIL: template={template.get('name')} bin={bin_name}")
        for p in problems:
            log(f"  - {p}")
        fatal(6, f"mrcr preflight failed: {len(problems)} problem(s) — see log above")
    log(f"mrcr preflight OK (bin={bin_name})")


# Tasks whose HF dataset is GATED → an authenticated token is mandatory.
# Map the task-name substring to the gated dataset id (for a precise message).
# Add new gated datasets here as the cohort grows.
_GATED_TASK_DATASETS = {
    "gpqa": "Idavidrein/gpqa",
}


def _hf_token_present() -> bool:
    """True if an HF token is reachable via env or the huggingface_hub cache."""
    for v in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN", "HF_HUB_TOKEN"):
        if os.environ.get(v):
            return True
    try:
        from huggingface_hub import get_token
        if get_token():
            return True
    except Exception:
        pass
    return False


def _check_hf_token(template: dict) -> None:
    """Pre-flight: gated-dataset benches need an authenticated HF token.

    Aborts (exit 7) BEFORE launching any server when the template needs a token
    and none is reachable — so a chain fails fast at the gated bench with a clear
    message instead of silently scoring 0 / empty on an unauthenticated dataset
    load (the 2026-05-27 gpqa `Idavidrein/gpqa` DatasetNotFoundError trap).
    A template may also force this via `requires_hf_token: true`.
    """
    task = (template.get("task") or "").lower()
    declared = bool(template.get("requires_hf_token"))
    gated_ds = next((ds for key, ds in _GATED_TASK_DATASETS.items() if key in task), None)
    if not (declared or gated_ds):
        return
    if _hf_token_present():
        log(f"hf-token check OK (template={template.get('name')} "
            f"gated_dataset={gated_ds or 'declared'})")
        return
    log(f"HF-TOKEN CHECK FAIL: template={template.get('name')} task={template.get('task')}")
    if gated_ds:
        log(f"  dataset '{gated_ds}' is GATED on the HF Hub — an authenticated token is required.")
    log("  no token in env (HF_TOKEN / HUGGING_FACE_HUB_TOKEN / HF_HUB_TOKEN) "
        "or the huggingface_hub cache.")
    log("  fix: export HF_TOKEN=<token>  (or: hf auth login)  before launching this bench.")
    fatal(7, f"hf-token pre-flight failed: template '{template.get('name')}' "
             f"needs an authenticated HF token (gated dataset {gated_ds or 'declared'})")


def _read_max_position_embeddings(model_dir: str, fallback: int = 262144) -> int:
    """The model's max_position_embeddings — the hard ceiling vLLM enforces on
    --max-model-len. Read from config.json (Gemma 4 nests it under text_config).
    Falls back to 262144 if the field is missing/unreadable, which is also the
    historical default cap, so behaviour is unchanged for older models."""
    try:
        cfg = json.loads((Path(model_dir) / "config.json").read_text())
    except Exception:
        return fallback
    tc = cfg.get("text_config", cfg)
    val = tc.get("max_position_embeddings", cfg.get("max_position_embeddings"))
    try:
        return int(val) if val else fallback
    except (TypeError, ValueError):
        return fallback


def _parse_metadata(items: list[str]) -> dict[str, dict]:
    """Parse --metadata into a {section: {key: value}} runtime override map.

    Accepts repeatable ``KEY=VALUE`` pairs and/or a single JSON object. Values
    are JSON-coerced (so ``261120`` is an int, ``true`` a bool, ``base`` a str).
    Unprefixed keys target the ``selection`` section (the common case); use a
    dotted ``section.key`` to reach another section, e.g.
    ``generation.max_gen_toks=200`` or ``backend_args.num_concurrent=1``.
    ``ctx`` is an alias for ``ctx_tokens``.

    This lets ONE canonical template serve multiple operating points without a
    clone — e.g. RULER vt_256k at ctx_tokens=261120 for the base (native 262144
    ceiling, needs answer headroom) vs 262144 for the YaRN-extended model.
    """
    out: dict[str, dict] = {}

    def _put(section: str, key: str, val: Any) -> None:
        if key == "ctx":
            key = "ctx_tokens"
        out.setdefault(section, {})[key] = val

    def _route(flat_key: str, val: Any) -> None:
        section, dot, key = flat_key.partition(".")
        if dot:
            _put(section, key, val)
        else:
            _put("selection", section, val)

    for raw in items:
        it = raw.strip()
        if not it:
            continue
        if it.startswith("{"):
            try:
                obj = json.loads(it)
            except json.JSONDecodeError as e:
                raise SystemExit(f"--metadata: invalid JSON object {it!r}: {e}")
            if not isinstance(obj, dict):
                raise SystemExit(f"--metadata JSON must be an object, got {type(obj).__name__}")
            for k, v in obj.items():
                _route(str(k), v)
            continue
        if "=" not in it:
            raise SystemExit(f"--metadata expects KEY=VALUE or a JSON object, got: {it!r}")
        k, v = it.split("=", 1)
        k = k.strip()
        v = v.strip()
        try:
            val = json.loads(v)
        except json.JSONDecodeError:
            val = v  # bare string (e.g. ruler_task=vt)
        _route(k, val)
    return out


def main() -> None:
    _t_start = time.time()  # wall-clock start; recorded as duration_s in summary.json
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="path or HF id")
    ap.add_argument("--template", required=True, help="template name or path")
    ap.add_argument("--backend", choices=("vllm", "llama", "llamafile"),
                    required=True,
                    help="Serve engine. 'llama' = llama.cpp/llama-server; "
                         "'llamafile' = opencoti-llamafile (first-tier: auto "
                         "binary, deepseek think-then-answer for code benches, "
                         "optional MTP drafter via --mtp-head/--spec-n); "
                         "'vllm' = vLLM.")
    ap.add_argument("--quant", default="auto",
                    help="auto|bf16|fp16|nvfp4a16|awq|gptq|q6_k|q4_k_m|...")
    ap.add_argument("--port", type=int, default=8195)
    ap.add_argument("--results-dir", default="eval_results")
    ap.add_argument("--tokenizer", default="",
                    help="tokenizer for lm-eval (defaults to --model)")
    ap.add_argument("--served-name", default="",
                    help="vllm served-model-name (defaults to derived from path)")
    # ── Per-model sampling profile (eval/models/<family>.yaml via
    #    sampler_profiles.py). Layered over the template generation block.
    #    With NEITHER flag, no overlay is applied → frozen greedy templates stay
    #    byte-identical (cross-cohort anchor). See EVAL_PROTOCOL.md §1.0. ───────
    ap.add_argument("--sampler-profile", default="",
                    help="Per-model sampler profile: <family>|<path>|auto. "
                         "'auto' (or a bare --sampler) matches eval/models/*.yaml "
                         "by served-name/model-dir glob. Empty = no profile.")
    ap.add_argument("--sampler", default="",
                    help="Named sampler from the profile (greedy|recommended|"
                         "deployment|...). Overrides the profile's bench_policy "
                         "for this run. Requires a profile (explicit or auto).")
    ap.add_argument("--no-server", action="store_true",
                    help="use an already-running server on --port")
    ap.add_argument("--max-model-len", type=int, default=32768)
    ap.add_argument("--metadata", action="append", default=[], metavar="KEY=VALUE",
                    help="Runtime template override (repeatable), KEY=VALUE or a JSON "
                         "object. Unprefixed keys target template['selection'] (ctx is "
                         "an alias for ctx_tokens); use 'generation.KEY' / "
                         "'backend_args.KEY' to reach other sections. Applied AFTER "
                         "backend_overrides, so it wins. E.g. "
                         "--metadata ctx_tokens=261120 lets one RULER template serve "
                         "multiple ctx points (base vs YaRN-extended) without a clone. "
                         "NOTE: this overrides the eval prompt's token target only; the "
                         "vLLM serve window is still --max-model-len.")
    ap.add_argument("--gpu-mem-util", type=float, default=None,
                    help="Override vLLM --gpu-memory-utilization. Takes precedence over "
                    "template backend_args.vllm_gpu_memory_utilization.")
    ap.add_argument("--max-num-seqs", type=int, default=None,
                    help="Override vLLM --max-num-seqs. Reduces the cudagraph capture set "
                    "(default captures 51 sizes 1..512, ~5 GiB graph buffer). Set to 4 to "
                    "fit 128e (full) Gemma 4 26B-A4B NVFP4A16 + 32k KV cache on a 24 GiB "
                    "3090. Takes precedence over template backend_args.vllm_max_num_seqs.")
    ap.add_argument("--limit", type=int, default=0,
                    help="Pass --limit N to lm-eval (smoke runs). 0 = full set.")
    # ── Native GPU selection + parallelism (gpu_planner). Templates stay
    #    parallel-agnostic; the runner decides at launch. Precedence for each
    #    knob: CLI flag > OMK_* env var > template hint > auto. ───────────────
    ap.add_argument("--gpus", default="auto",
                    help="GPU selection: auto|free|<ids csv>. auto/free pick all "
                    "usable GPUs under the THRESHOLD policy (free VRAM >= model "
                    "need AND util < --gpu-util-thresh); '0,1' restricts to those "
                    "(busy ones are dropped with a logged reason). A preset "
                    "CUDA_VISIBLE_DEVICES is only narrowed, never widened. "
                    "Env: OMK_GPUS. nvidia-smi absent → today's single-GPU path.")
    ap.add_argument("--parallel", default="auto",
                    help="Per-server request slots: auto|<n>. auto = derive from "
                    "free VRAM (capped by --max-parallel). Overrides the template "
                    "llama_parallel hint. Env: OMK_PARALLEL.")
    ap.add_argument("--replicas", default="auto",
                    help="Model copies across free GPUs: auto|<n>. auto = one per "
                    "usable GPU. Env: OMK_REPLICAS. (Fleet launch lands in P4; "
                    "P2/P3 launch a single server on the first chosen GPU.)")
    ap.add_argument("--gpu-util-thresh", type=float, default=None,
                    help="A GPU counts as free when utilization < this fraction "
                    "(default 0.15). Env: OMK_GPU_UTIL_THRESH.")
    ap.add_argument("--max-parallel", type=int, default=None,
                    help="Upper cap on per-server parallel slots (default 8). "
                    "Env: OMK_MAX_PARALLEL.")
    # ── First-tier opencoti-llamafile backend (--backend llamafile) ──────────
    ap.add_argument("--llamafile-bin",
                    default=os.environ.get("OMK_LLAMAFILE_BIN",
                                           "/srv/ml/opencoti-llamafile/llamafile"),
                    help="Path to the opencoti-llamafile binary (--backend "
                         "llamafile). Env: OMK_LLAMAFILE_BIN. A template's "
                         "backend_args.server_bin still overrides this.")
    ap.add_argument("--mtp-head", default="",
                    help="llamafile MTP: draft-assistant GGUF for lossless "
                         "speculative decoding. Empty = no MTP.")
    ap.add_argument("--spec-n", type=int, default=2,
                    help="llamafile MTP: max draft tokens per step "
                         "(--spec-draft-n-max). Only used with --mtp-head.")
    ap.add_argument("--preflight-only", action="store_true",
                    help="Resolve the template, run the dependency pre-flight, then exit "
                         "(0 = runnable, 6 = missing modules). Launches no server and "
                         "touches no GPU, so a suite driver can validate EVERY template "
                         "up front instead of discovering a broken one hours in.")
    ap.add_argument("--print-serve-plan", action="store_true",
                    help="Resolve the template for --backend (+ any --sampler overlay "
                    "and --metadata) and print the serving budget it needs as shell "
                    "KEY=VALUE lines, then exit 0 without touching a server. Lets an "
                    "external runner size --reasoning-budget/-c from the SAME resolution "
                    "the cell will use, instead of hardcoding a number that silently "
                    "disagrees with the template (see the 2026-07-28 RBUDGET defect).")
    args = ap.parse_args()

    # Resolve template
    sys.path.insert(0, str(TEMPLATES_DIR))
    sys.path.insert(0, str(REPO_ROOT / "eval"))
    import gpu_planner  # type: ignore
    from template_loader import load as load_template  # type: ignore
    template = load_template(args.template)
    log(f"loaded template {template['name']} (n={template['n']}, backend={template['backend']})")
    # Machine-parseable START marker (grep '>>> OMK_BENCH_START' to bracket a
    # template's wall time even when omk_eval is invoked directly, not via the suite).
    log(f">>> OMK_BENCH_START template={template['name']} backend={args.backend} "
        f"quant={args.quant} port={args.port}")

    # Apply per-engine overrides. vLLM and llama.cpp need different
    # max_gen_toks / thinking_token_budget tuning (vLLM Fix-A truncation
    # at 12k vs a per-engine budget on Gemma 4). A template can
    # carry a `backend_overrides:` section keyed by --backend value:
    #   backend_overrides:
    #     vllm:
    #       generation: {max_gen_toks: 32768, thinking_token_budget: 24576}
    #     llama:
    #       backend_args: {llama_parallel: 2}
    # The override dict is deep-merged into the template top-level after load.
    _bo = template.pop("backend_overrides", None) or {}
    _engine_override = _bo.get(args.backend)
    if _engine_override:
        def _deep_merge(base: dict, override: dict) -> None:
            for k, v in override.items():
                if isinstance(v, dict) and isinstance(base.get(k), dict):
                    _deep_merge(base[k], v)
                else:
                    base[k] = v
        _deep_merge(template, _engine_override)
        log(f"applied backend_overrides[{args.backend}]: {_engine_override}")

    # ── Per-model sampler overlay (eval/models/<family>.yaml). Layered ON TOP of
    #    backend_overrides and BELOW --metadata (so --metadata stays the final
    #    authoritative word — a single knob can still be forced). With neither
    #    --sampler nor --sampler-profile this is a STRICT no-op: the frozen greedy
    #    templates stay byte-identical, preserving the cross-cohort greedy anchor
    #    (EVAL_PROTOCOL.md §1.0). See sampler_profiles.py.
    template["_runtime_backend"] = args.backend
    import sampler_profiles  # type: ignore
    _served_for_match = args.served_name or Path(args.model).name
    _sprofile = None
    if args.sampler_profile and args.sampler_profile != "auto":
        _sprofile = sampler_profiles.load(args.sampler_profile)
    elif args.sampler_profile == "auto" or args.sampler:
        _sprofile = sampler_profiles.match_profile(_served_for_match, args.model)
    else:
        # A profile may declare `require_profile: true` (e.g. gemma-4-v9-agentic: its eval
        # basis is greedy + the shipped penalties). Running such a model with no profile flag
        # would silently fall back to the frozen template sampler, so refuse instead.
        _req = sampler_profiles.match_profile(_served_for_match, args.model)
        if _req and _req.get("require_profile"):
            sys.exit(f"REFUSING: {_served_for_match!r} matches {_req['__source__']} which sets "
                     f"require_profile (bench_policy default="
                     f"{(_req.get('bench_policy') or {}).get('default')!r}). Pass "
                     f"--sampler-profile auto, or --sampler-profile auto --sampler <name>.")
    _samp_name, _samp, _samp_src = sampler_profiles.resolve(
        _sprofile, template["name"], args.sampler or None)
    _gen = template.setdefault("generation", {})
    if _samp:
        # temperature/top_p/top_k/do_sample overlay the generation block; min_p/
        # repeat_penalty are written here too and routed per-backend downstream
        # (vLLM → gen_kwargs; llama-server → --min-p/--repeat-penalty launch
        # flags; the LCB shim → per-request payload).
        for _k in sampler_profiles.SAMPLER_KEYS:
            if _k in _samp:
                _gen[_k] = _samp[_k]
    template["_sampler_meta"] = {
        "profile": sampler_profiles.family(_sprofile) if _sprofile else None,
        "name": _samp_name or "template_default",
        "source": _samp_src,
    }
    # Grep-able, always-emitted record of the EFFECTIVE sampler (in every logfile).
    log(">>> OMK_SAMPLER template={} name={} source={} profile={} "
        "temp={} top_p={} top_k={} min_p={} rep={} rep_last_n={} presence={} seed={} do_sample={}".format(
            template["name"], _samp_name or "template_default", _samp_src,
            template["_sampler_meta"]["profile"],
            _gen.get("temperature", 0.0), _gen.get("top_p", 1.0),
            _gen.get("top_k", 0), _gen.get("min_p", "-"),
            _gen.get("repeat_penalty", "-"), _gen.get("repeat_last_n", "-"),
            _gen.get("presence_penalty", "-"), _gen.get("seed", "-"), _gen.get("do_sample", False)))

    # Runtime field overrides (--metadata). Applied LAST so the CLI is the most
    # authoritative layer (above template defaults and backend_overrides). Lets
    # one canonical template serve multiple operating points — the motivating
    # case is RULER vt_256k at ctx_tokens=261120 for the base (native 262144
    # ceiling needs answer headroom) vs 262144 for the YaRN-extended model.
    _md = _parse_metadata(args.metadata)
    if _md:
        for _section, _kv in _md.items():
            _dst = template.setdefault(_section, {})
            if not isinstance(_dst, dict):
                fatal(2, f"--metadata section '{_section}' is not a mapping in "
                         f"template '{template['name']}' (found {type(_dst).__name__})")
            _dst.update(_kv)
        log(f"applied --metadata overrides: {_md}")

    # ── Serve-plan emit. Placed HERE, after backend_overrides + sampler overlay +
    #    --metadata, so what a runner reads is exactly what the cell will request --
    #    the whole point is that the served budget and the requested budget come from
    #    one resolution. Prints shell-eval-able KEY=VALUE and exits before any
    #    dependency check or server contact, so it is safe to call with nothing running.
    if args.print_serve_plan:
        _g = template.get("generation", {}) or {}
        _mg = int(_g.get("max_gen_toks", 0) or 0)
        _tb = int(_g.get("thinking_token_budget", 0) or 0)
        print(f"OMK_TEMPLATE={template['name']}")
        print(f"OMK_MAX_GEN_TOKS={_mg}")
        print(f"OMK_THINKING_BUDGET={_tb}")
        print(f"OMK_ANSWER_ALLOWANCE={max(_mg - _tb, 0) if 0 < _tb < _mg else _mg}")
        # What one slot must hold for this cell to be honest: the same rule
        # assert_external_slots_fit() enforces against the live server.
        print(f"OMK_MIN_SLOT_CTX={max(_tb + 4096, _mg)}")
        sys.exit(0)

    # Pre-flight: dependency check BEFORE launching any server.
    _check_dependencies(template)
    if args.preflight_only:
        log(f"preflight OK: template={args.template} interpreter={sys.executable}")
        sys.exit(0)
    # ruler_native needs its own preflight (RULER clone + synthetic-generator
    # modules + nltk punkt + the task's haystack/qa corpus) — the generic check
    # above can't see data-file deps. No-op for every other backend.
    _check_ruler_native(template)
    # mrcr needs its own preflight (tiktoken/pandas/hf_hub + o200k bpe). No-op
    # for every other backend.
    _check_mrcr(template)

    # Resolve served name + tokenizer + out dir
    served_name = args.served_name or Path(args.model).name
    tokenizer = args.tokenizer or args.model
    # Use template['name'] for the dir (not sqlite_prefix) so it matches
    # what users grep for in chain logs (e.g. "gpqa_diamond_full" not
    # "gpqa_diamond"). sqlite_prefix is still the per-template cache key.
    out_dir = Path(args.results_dir) / template["name"] / served_name
    out_dir.mkdir(parents=True, exist_ok=True)

    # Detect native quant if --quant auto
    quant = args.quant
    if quant == "auto":
        quant = detect_native_quant(args.model)
        log(f"detected native quant: {quant}")

    # Resolve GPU/parallel knobs (precedence: CLI > env > template-hint > auto).
    # These feed gpu_planner.build_plan in the backend launch below. The
    # template-hint layer is backend-specific (llama_parallel) and applied
    # inside the llama branch; here we only resolve CLI > env > auto.
    gpus_req = args.gpus if args.gpus != "auto" else os.environ.get("OMK_GPUS", "auto")
    replicas_req = (args.replicas if args.replicas != "auto"
                    else os.environ.get("OMK_REPLICAS", "auto"))
    if args.parallel != "auto":
        requested_parallel: int | None = int(args.parallel)
    elif os.environ.get("OMK_PARALLEL"):
        requested_parallel = int(os.environ["OMK_PARALLEL"])
    else:
        requested_parallel = None  # → template llama_parallel hint, else VRAM-auto
    util_thresh = (args.gpu_util_thresh if args.gpu_util_thresh is not None
                   else float(os.environ.get("OMK_GPU_UTIL_THRESH", "0.15")))
    max_parallel = (args.max_parallel if args.max_parallel is not None
                    else int(os.environ.get("OMK_MAX_PARALLEL", "8")))

    # Launch (or skip if --no-server)
    server = None
    # In-flight concurrency the runner will request = server slots it launches
    # (replicas × per-server parallel). Set per-backend below, injected into the
    # template's num_concurrent before dispatch so templates stay parallel-agnostic.
    effective_concurrency: int | None = None
    # Physical GPU the server is pinned to (single-server llama path). Threaded
    # into dispatch_mrcr as --vram-gpu so the MRCR runner records peak VRAM on
    # the right device. None when unpinned (vllm / fleet / --no-server).
    serve_gpu_id: int | None = None
    if not args.no_server:
        log_path = out_dir / "server.log"
        if args.backend == "vllm":
            ba = template.get("backend_args", {}) or {}
            gen = template.get("generation", {}) or {}
            # Same planner as the llama path: select free GPU(s), size parallelism,
            # auto-bump ctx. For vLLM the auto-bump is single-request (max-model-len
            # >= max_gen_toks + headroom, NOT ×concurrency) and replicas map to
            # --data-parallel-size. requested_ctx floors at the CLI --max-model-len.
            # Per-replica concurrency hint: CLI/env --parallel, else the template
            # num_concurrent (vLLM's analogue of llama_parallel). The planner
            # clamps it to free VRAM and replicates across GPUs via data-parallel.
            vllm_par_hint = (requested_parallel if requested_parallel is not None
                             else int(ba.get("num_concurrent", 2)))
            # ctx ceiling = the model's own max_position_embeddings (vLLM rejects
            # max-model-len beyond it), capped further by an explicit template
            # cap. The old hard 262144 default silently clamped a 524288-capable
            # model down to 256k. Serving KV is bf16 for vLLM (model served
            # --dtype bfloat16; nvfp4a16 keeps bf16 KV) → the planner sizes KV +
            # the capacity-TP trigger in bf16, not the q8_0 default that
            # underestimated KV ~45% and hid the 512k single-GPU OOM.
            _model_max_pos = _read_max_position_embeddings(args.model)
            _tmpl_cap = ba.get("vllm_max_model_len_cap")
            _ctx_cap = (_model_max_pos if _tmpl_cap is None
                        else min(int(_tmpl_cap), _model_max_pos))
            vllm_plan = gpu_planner.build_plan(
                model_dir=args.model, backend="vllm", quant=quant,
                requested_gpus=gpus_req, requested_parallel=vllm_par_hint,
                requested_replicas=replicas_req, util_thresh=util_thresh,
                max_parallel=max_parallel,
                thinking_budget=int(gen.get("thinking_token_budget", 0) or 0),
                max_gen_toks=int(gen.get("max_gen_toks", 0) or 0),
                content_headroom=int(ba.get("vllm_content_headroom", 4096)),
                ctx_max=_ctx_cap, kv_dtype="bf16",
                requested_ctx=args.max_model_len, log=log)
            _enforce_gpu_plan(vllm_plan, "vllm")
            effective_concurrency = vllm_plan.effective_concurrency
            log(f"GPU plan [vllm]: source={vllm_plan.source} gpu_ids={vllm_plan.gpu_ids} "
                f"dp={vllm_plan.replicas} tp={vllm_plan.tensor_parallel} "
                f"need={vllm_plan.need_mib}MiB max_model_len={vllm_plan.ctx} "
                f"parallel={vllm_plan.parallel} eff_concurrency={effective_concurrency} "
                f"gpu_mem_util_auto={vllm_plan.gpu_mem_util}")
            server = launch_vllm(
                args.model, args.port, quant, log_path,
                served_name, max_model_len=vllm_plan.ctx,
                # gpu_memory_utilization precedence: CLI > template > planner
                # free-fraction. Template values are deliberate HARD reservations
                # (e.g. 0.55 for 26B MoE, 0.65 for dense 31B — see the memory
                # note), so they win over the auto fraction.
                gpu_mem_util=(args.gpu_mem_util if args.gpu_mem_util is not None
                              else float(ba["vllm_gpu_memory_utilization"])
                              if "vllm_gpu_memory_utilization" in ba
                              else vllm_plan.gpu_mem_util),
                # Per-template override (e.g. for a bench that needs eager
                # to dodge a graph-capture crash). Default is False = CUDA
                # graphs ON, which the 90.91% LCB-55 result proved safe.
                enforce_eager=bool(ba.get("vllm_enforce_eager", False)),
                max_num_batched_tokens=int(ba.get("vllm_max_num_batched_tokens", 4096)),
                # Reasoning parser: pass via template (e.g. "gemma4") to enable
                # vLLM's `<|channel>...<channel|>` splitting + thinking budget
                # enforcement. See EVAL_PROTOCOL.md §3.
                reasoning_parser=ba.get("vllm_reasoning_parser"),
                # Default chat-template kwargs (e.g. {"enable_thinking": true})
                # to activate channel-format reasoning without per-request kwargs.
                # vLLM applies these on every chat-completions call unless the
                # request overrides them. Verified end-to-end on 2026-05-12.
                default_chat_template_kwargs=ba.get("vllm_default_chat_template_kwargs"),
                # Planner-chosen GPUs + replica/split sizes. gpu_ids pins
                # CUDA_VISIBLE_DEVICES; data_parallel_size = one full copy per
                # free GPU (the vLLM analogue of the llama fleet); tensor_parallel
                # only when a copy can't fit one GPU. All default to single-GPU /
                # DP1 / TP1 when the planner falls back.
                gpu_ids=(vllm_plan.gpu_ids or None),
                data_parallel_size=vllm_plan.replicas,
                tensor_parallel_size=vllm_plan.tensor_parallel,
                # max_num_seqs precedence: CLI > template > vLLM default (~256).
                # Folded into `extra` (no dedicated launch_vllm kwarg). Capping
                # to e.g. 4 trims the cudagraph capture set proportionally,
                # saving ~4-5 GiB. Required to fit full 128e 26B-A4B NVFP4A16
                # + 32k KV cache on 24 GiB GPUs.
                extra=(
                    (["--max-num-seqs", str(args.max_num_seqs)] if args.max_num_seqs is not None
                     else ["--max-num-seqs", str(ba["vllm_max_num_seqs"])]
                     if "vllm_max_num_seqs" in ba else [])
                    + (ba.get("vllm_extra") or [])
                ) or None,
            )
        else:
            # Compose llama extras: bench-typed defaults + template override.
            # The first-tier llamafile backend uses deepseek think-then-answer
            # for code benches too (see llamafile_bench_defaults); plain llama
            # keeps --reasoning off for code.
            _is_llamafile = (args.backend == "llamafile")
            llama_extra = (llamafile_bench_defaults(template.get("task", ""))
                           if _is_llamafile
                           else llama_bench_defaults(template.get("task", "")))
            # Sync reasoning budget with the template's thinking_token_budget: the
            # bench-typed defaults emit only a PLACEHOLDER value (8192), and the server
            # flag beats any per-request field, so without this line the template's
            # budget would have no consumer at all on this path. That failure is silent
            # and asymmetric -- it truncates only the variants that think longest (a
            # GPQA template asking for 24576 would quietly run at 8192, cutting
            # ~20-30% of reasoning chains on Gemma 4).
            tb = ((template.get("generation") or {}).get("thinking_token_budget"))
            if tb is not None and "--reasoning-budget" in llama_extra:
                idx = llama_extra.index("--reasoning-budget")
                llama_extra[idx + 1] = str(int(tb))
            ba = template.get("backend_args", {})
            if ba.get("llama_extra_replace", False):
                llama_extra = [str(x) for x in (ba.get("llama_extra") or [])]
                log("llama_extra_replace=true → bench defaults dropped")
            else:
                for x in ba.get("llama_extra", []) or []:
                    llama_extra.append(str(x))
            # Per-model sampler (eval/models/<family>.yaml): min_p / repeat_penalty
            # are server-LAUNCH flags for llama-server. Inject them from the
            # (overlaid) generation block unless the template already carries the
            # flag. Covers the lm-eval + multipl_e llama paths uniformly; the LCB
            # shim additionally sends them per-request. No-op when no profile set.
            _sgen = template.get("generation", {}) or {}
            for _sk, _flag in (("min_p", "--min-p"),
                               ("repeat_penalty", "--repeat-penalty"),
                               ("repeat_last_n", "--repeat-last-n"),
                               ("presence_penalty", "--presence-penalty"),
                               ("seed", "--seed")):
                if _sk in _sgen and _flag not in llama_extra:
                    llama_extra += [_flag, str(_sgen[_sk])]
            # Env override wins (LLAMA_EXTRA="--flag1 value1 --flag2 value2").
            env_extra = os.environ.get("LLAMA_EXTRA", "").strip()
            if env_extra:
                llama_extra = shlex.split(env_extra)
            # llamafile MTP: append lossless draft-assistant speculative flags.
            # CLI --mtp-head wins; template backend_args.mtp_head is the fallback
            # (spec_n likewise). Orthogonal to the reasoning flags, so appended
            # even after an LLAMA_EXTRA override.
            if _is_llamafile:
                _mtp = args.mtp_head or ba.get("mtp_head", "")
                if _mtp and "--mtp-head" not in llama_extra:
                    _spn = (args.spec_n if args.mtp_head
                            else int(ba.get("spec_n", args.spec_n)))
                    llama_extra += llamafile_mtp_extra(_mtp, _spn)
            requested_ctx = int(ba.get("llama_ctx", 32768))
            # OMK_LLAMA_CTX overrides the template's llama_ctx floor for a GPU that cannot hold it
            # (2026-12-12: lcb_v6_77q pins -c 262144 = 8 x 32k; on a 16 GB RTX 5080 the KV does not
            # fit next to the model). Pair it with OMK_PARALLEL so ctx // parallel keeps the
            # template's per-slot budget; the planner still bumps ctx UP if a slot would be short.
            if os.environ.get("OMK_LLAMA_CTX"):
                log(f"OMK_LLAMA_CTX={os.environ['OMK_LLAMA_CTX']} overrides template llama_ctx={requested_ctx}")
                requested_ctx = int(os.environ["OMK_LLAMA_CTX"])
            # Per-slot ctx safety (ctx // parallel >= thinking_budget +
            # content_headroom) and GPU selection both live in
            # gpu_planner.build_plan so the llama and vLLM paths share identical
            # auto-bump + free-GPU policy. `llama_parallel` is the template HINT
            # (throughput); CLI --parallel / OMK_PARALLEL override it; ctx is
            # bumped UP to fit; parallel is clamped down only as a last resort.
            # See feedback_auto_bump_ctx_not_clamp_parallel + the dual-server
            # memory.
            gen = template.get("generation", {}) or {}
            thinking_budget = int(gen.get("thinking_token_budget", 0) or 0)
            content_headroom = int(ba.get("llama_content_headroom", 4096))
            ctx_max = int(ba.get("llama_ctx_max", 262144))
            # Parallel request precedence: CLI/env (requested_parallel) > template
            # FORCE > planner VRAM-auto (None). The template FORCE is read from
            # `llama_parallel`, falling back to `num_concurrent` as the universal
            # alias — so a bench that forces num_concurrent (e.g. ruler 512k
            # single-flight) also drives the llama plan instead of being ignored
            # here and then clobbered at the injection step below. A
            # parallel-agnostic template carries neither key and the planner
            # decides purely from host VRAM + thinking_budget.
            par_hint = (requested_parallel if requested_parallel is not None
                        else ba.get("llama_parallel", ba.get("num_concurrent")))
            plan = gpu_planner.build_plan(
                model_dir=args.model, backend="llama", quant=quant,
                requested_gpus=gpus_req,
                requested_parallel=(int(par_hint) if par_hint is not None else None),
                requested_replicas=replicas_req, util_thresh=util_thresh,
                max_parallel=max_parallel, thinking_budget=thinking_budget,
                content_headroom=content_headroom, ctx_max=ctx_max,
                requested_ctx=requested_ctx, log=log)
            _enforce_gpu_plan(plan, "llama")
            parallel, ctx = plan.parallel, plan.ctx
            effective_concurrency = plan.effective_concurrency
            # Pin a single GPU only when one full copy fits it (tensor_parallel==1).
            # If the model must span GPUs (tp>1) or the planner fell back, leave
            # the env unpinned → -ngl 99 layer-splits across visible GPUs (today's
            # behavior). The replica fleet (gpu_ids[1:]) lands in P4.
            gpu_id = (plan.gpu_ids[0]
                      if (plan.gpu_ids and plan.tensor_parallel == 1) else None)
            log(f"GPU plan [llama]: source={plan.source} gpu_ids={plan.gpu_ids} "
                f"pin={gpu_id} replicas={plan.replicas} tp={plan.tensor_parallel} "
                f"need={plan.need_mib}MiB parallel={parallel} ctx={ctx} "
                f"per_slot_ctx={ctx // parallel}")
            log(f"llama extras: {llama_extra} parallel={parallel} "
                f"(thinking_budget={thinking_budget}, "
                f"content_headroom={content_headroom}, ctx_max={ctx_max}) ctx={ctx} "
                f"per_slot_ctx={ctx // parallel}")
            if (plan.gpu_ids and plan.replicas > 1 and plan.tensor_parallel == 1
                    and not _is_llamafile):
                # Multi-GPU: one full-model server per GPU behind a round-robin
                # proxy on --port (backends on --port+1..+N). num_concurrent must
                # be replicas×parallel to feed every slot — wired in P5.
                # (llamafile is forced single-server: the fleet launcher can't
                # carry server_bin, and MTP self-speculation is single-server.)
                rt = int((template.get("backend_args", {}) or {})
                         .get("llama_request_timeout", 1800))
                server = launch_llama_fleet(
                    args.model, args.port, plan.gpu_ids, log_path,
                    ctx=ctx, parallel=parallel, extra=llama_extra,
                    served_name=served_name, request_timeout=rt)
            else:
                # DCA-serve / custom-binary passthrough (T87.pD): a template can
                # serve the opencoti DCA llamafile (server_bin + ["--server"]
                # prefix) with the validated --dca recipe carried verbatim in
                # llama_extra (llama_raw_serve=true → omk injects no opinionated
                # serve defaults). Standard GGUF templates set none of these and
                # behave exactly as before.
                server = launch_llama(
                    args.model, args.port, log_path,
                    ctx=ctx, parallel=parallel,
                    extra=llama_extra, gpu_id=gpu_id,
                    server_bin=(ba.get("server_bin")
                                or (args.llamafile_bin if _is_llamafile else None)),
                    server_prefix=(ba.get("server_prefix_args")
                                   or (["--server"] if _is_llamafile else None)),
                    raw_args=bool(ba.get("llama_raw_serve", False)))
                serve_gpu_id = gpu_id
        try:
            wait_ready(server, served_name=served_name)
        except SystemExit:
            server.kill()
            raise
    elif args.backend == "llama":
        # --no-server: a chain script launched the server, so gpu_planner.plan_ctx
        # never ran and NOTHING has checked that a slot can hold this template's
        # budget. Both the 2026-05 T172.4 IFEval sweep and the 2026-07-25 AN
        # aime/ifeval matrix were silently truncated exactly here. Verify the real
        # serving geometry via /props and refuse rather than produce fake numbers.
        assert_external_slots_fit(args.port, template, log)
    base_url = f"http://localhost:{args.port}/v1"

    # Parallel-agnostic templates: set in-flight concurrency to the slots the
    # runner actually launched (replicas × per-server parallel), overriding any
    # leftover template num_concurrent so every slot — single server, llama
    # fleet, or vLLM data-parallel — is fed. Skipped under --no-server (external
    # server: honor the template as-is). Every dispatcher reads
    # backend_args.num_concurrent.
    #
    # Exception — explicit per-bench FORCE: a template that deliberately carries
    # num_concurrent / llama_parallel (e.g. ruler 512k single-flight under KV
    # pressure) means "cap total in-flight at exactly this number." Honor it as a
    # hard ceiling so the planner's replica fan-out cannot exceed it. CLI/env
    # --parallel still wins: when requested_parallel is set it already drove the
    # plan, so we do NOT re-cap here. Absent any force key, the planner decides
    # freely (the common, parallel-agnostic case).
    if effective_concurrency is not None:
        ba_inj = template.setdefault("backend_args", {})
        capped = False
        if requested_parallel is None:
            force = ba_inj.get("num_concurrent", ba_inj.get("llama_parallel"))
            if force is not None and int(force) < effective_concurrency:
                effective_concurrency = int(force)
                capped = True
        ba_inj["num_concurrent"] = effective_concurrency
        log(f"effective num_concurrent = {effective_concurrency}"
            + (" (template force ceiling)" if capped
               else " (replicas × per-server parallel)"))

    # Dispatch eval
    rc = 0
    try:
        if template["backend"] == "lm-eval":
            # Full-mode default: cap lm-eval to template["n"] so e.g. gsm8k_100
            # runs 100 questions, not the full 1314 split. The template's
            # `selection.indices` (stride-5 etc.) is NOT honored by lm-eval
            # itself; --limit takes the first-N. Accept first-N as the
            # operational sample when running unattended chains.
            full_limit = template.get("n") if template.get("n", 0) > 0 else None
            rc = dispatch_lm_eval(template, served_name, base_url, out_dir, tokenizer,
                                  limit=args.limit if args.limit > 0 else full_limit)
        elif template["backend"] == "lcb_custom":
            rc = dispatch_lcb(template, served_name, base_url, out_dir)
        elif template["backend"] == "multipl_e":
            rc = dispatch_multipl(template, served_name, base_url, out_dir)
        elif template["backend"] == "nolima":
            rc = dispatch_nolima(template, served_name, base_url, out_dir, tokenizer)
        elif template["backend"] == "ruler_native":
            rc = dispatch_ruler_native(template, served_name, base_url, out_dir, tokenizer)
        elif template["backend"] == "agentic":
            rc = dispatch_agentic(template, served_name, base_url, out_dir, tokenizer)
        elif template["backend"] == "mrcr":
            rc = dispatch_mrcr(template, served_name, base_url, out_dir, tokenizer,
                               vram_gpu=serve_gpu_id)
        else:
            fatal(10, f"unknown template backend: {template['backend']}")
    finally:
        if server is not None:
            server.kill()

    # Post-run token stats + sanity
    samples_candidates = list(out_dir.glob("**/samples_*.jsonl")) + \
                         list(out_dir.glob("**/lcb_result.samples.jsonl")) + \
                         list(out_dir.glob("**/mpe_result.samples.jsonl")) + \
                         list(out_dir.glob("**/nolima_result.samples.jsonl")) + \
                         list(out_dir.glob("**/ruler_result.samples.jsonl"))
    # Pick the most recently modified samples file. Multiple may co-exist
    # under the same out_dir (re-runs, shadow-task re-tasking, smoke vs full)
    # and the stale ones can have radically different row counts than the
    # current run — that's how today's spurious "sample count 5 != expected
    # 1172" sanity_warning showed up on the fresh ARC run.
    samples_candidates.sort(key=lambda p: p.stat().st_mtime)
    samples = samples_candidates[-1] if samples_candidates else out_dir / "samples.jsonl"
    stats = compute_token_stats(samples, tokenizer_id=(args.tokenizer or args.model))
    # When --limit was used, sanity gates against the requested sample count,
    # not the full template["n"]. Per-template sanity overrides live under the
    # optional `sanity:` block (e.g. relaxed min_p10_chars for MCQ/IFEval).
    effective_n = args.limit if args.limit and args.limit > 0 else template["n"]
    warns = sanity_check(stats, effective_n, template.get("sanity"))

    # Extract canonical score so chain summary tables don't need to parse
    # samples files. score_dict: {metric_name: value} for all reported metrics.
    score, score_dict = extract_canonical_score(template, out_dir)

    # Record WHICH metric/filter produced the headline score so summary.json is
    # self-documenting and downstream roll-ups never have to guess. Reverse-look
    # the score in score_dict, preferring canonical filters. Origin: 2026-05-23 —
    # a roll-up that re-derived the metric picked strict-match (GPQA 1.52%) and
    # exact_match,none (math500 41%) when the real flexible-extract/math_verify
    # values were 72.73% / 94%.
    chosen_metric, chosen_filter = None, None
    if score is not None and score_dict:
        _PREF = ["flexible-extract", "math_verify", "extract_chat", "create_test",
                 "remove_whitespace", "none", "strict-match"]
        _cands = [k for k, v in score_dict.items()
                  if isinstance(v, (int, float)) and v == score]
        if _cands:
            _ck = min(_cands, key=lambda k: (
                _PREF.index(k.split(",", 1)[1]) if ("," in k and k.split(",", 1)[1] in _PREF)
                else len(_PREF)))
            if "," in _ck:
                chosen_metric, chosen_filter = _ck.split(",", 1)
            else:
                chosen_metric = _ck  # e.g. "pass_at_1" (LCB)

    # Smoke-mode score floor: a smoke run should be REJECTED, not just WARNed,
    # if the canonical metric is at/below the floor. Default floor=0.0 for
    # generate_until tasks (model must produce SOMETHING that scores >0);
    # MCQ benches can override via `smoke:floor:` in the template.
    is_smoke = (args.limit and args.limit > 0 and args.limit <= 10)
    smoke_cfg = (template.get("smoke") or {}) if isinstance(template.get("smoke"), dict) else {}
    smoke_floor = float(smoke_cfg.get("floor", 0.0))
    if is_smoke and score is not None and score <= smoke_floor:
        warns.append(f"SMOKE FLOOR FAIL: score={score:.4f} <= floor={smoke_floor:.4f} "
                     f"({score_dict})")
        # Smoke-fail rc=50 distinguishes from generic warn (rc=40) — the
        # chain treats rc=50 as a halt-the-suite signal.
        smoke_failed = True
    else:
        smoke_failed = False

    # Generation-cap audit (2026-07-28). Runs on every cell, after scoring so capped rows
    # can be correlated with whether they scored. A cap is a HARD warning, not a note: it
    # taxes the long-thinking variant only, so it is indistinguishable from a quality
    # regression in any table that does not surface it.
    caps = cap_report(samples, template, (args.tokenizer or args.model), chosen_metric, log)
    if caps.get("verdict") == "CAPPED":
        warns.append(
            f"GENERATION CAP ({caps['ceiling_hit']}, regime={caps['reasoning_regime']}): "
            f"{caps['capped_total']}/{caps['n']} completions ({caps['capped_pct']}%) stopped "
            f"at the same length ({caps['max_completion_tokens']} tok, "
            f"ties_at_max={caps['ties_at_max']}); max_gen_toks={caps['max_gen_toks']}, "
            f"thinking_token_budget={caps['thinking_token_budget']}, "
            f"answer_allowance={caps['answer_allowance']}. Of the capped rows, "
            f"{caps['capped_correct']}/{caps['capped_scored']} scored. This score is "
            f"truncation-taxed and is NOT comparable to a cell run at a different budget. "
            f"Raising n_ctx does NOT fix it — raise max_gen_toks or lower the thinking budget.")
    elif caps.get("status") in ("unverified", "not_applicable"):
        warns.append(f"generation-cap audit {caps['status']}: {caps.get('reason')}")

    _sg = template.get("generation", {}) or {}
    summary = {
        "template": template["name"],
        "model": served_name,
        "quant": quant,
        "backend": args.backend,
        # Resolved sampler (per-model profile overlay). "template_default" means
        # no profile was applied → the template's frozen generation block (greedy
        # anchor unless the template itself declares otherwise).
        "code_eval_timeout": _code_eval_timeout(template),
        "sampler": {
            **(template.get("_sampler_meta") or {
                "profile": None, "name": "template_default", "source": "template_default"}),
            "resolved": {
                "temperature": _sg.get("temperature", 0.0),
                "top_p": _sg.get("top_p", 1.0),
                "top_k": _sg.get("top_k", 0),
                "min_p": _sg.get("min_p"),
                "repeat_penalty": _sg.get("repeat_penalty"),
                "repeat_last_n": _sg.get("repeat_last_n"),
                "presence_penalty": _sg.get("presence_penalty"),
                "seed": _sg.get("seed"),
                "do_sample": _sg.get("do_sample", False),
            },
        },
        "rc": rc,
        "samples_file": str(samples),
        "score": score,
        "metric": chosen_metric,
        "filter": chosen_filter,
        "scores": score_dict,
        "token_stats": stats,
        # Generation-cap audit. Present on EVERY cell so "was this score truncation-taxed?"
        # is answered by reading summary.json, never by re-tokenizing samples later.
        "generation_caps": caps,
        "sanity_warnings": warns,
        # Wall-clock duration of this template's run (server spin-up + eval +
        # scoring). Persisted so future dual-GPU splits can be balanced on real
        # per-bench runtime instead of a completion-token proxy. Origin 2026-05-24.
        "duration_s": round(time.time() - _t_start, 1),
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(_t_start)),
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    log(f"summary → {out_dir / 'summary.json'}")
    # Machine-parseable FINISH marker pairing with OMK_BENCH_START above.
    log(f"<<< OMK_BENCH_FINISH template={template['name']} rc={rc} score={score} "
        f"dur_s={summary['duration_s']}")
    if score is not None:
        log(f"score: {score:.4f}  (all: {score_dict})")
    log(f"warnings: {warns or 'none'}")
    if smoke_failed:
        sys.exit(50)
    # Exit-code semantics:
    #   0   — score exists and run produced data; warnings (if any) are
    #         informational only (e.g. subset templates trip "sample count
    #         N != expected M" because process_docs filters to a v4-failure
    #         subset; the score IS valid for that subset).
    #   40  — no score AND warnings present (real failure: scorer crashed,
    #         too many empties, p10 too short, etc.).
    #   rc  — lm-eval itself returned nonzero (run aborted).
    # The wrapper bash `... && DONE || FAIL` then correctly labels real
    # failures FAIL and successful subset runs DONE. Documented in
    # memory/feedback_reeval24k_subset_warns.md.
    if rc != 0:
        sys.exit(rc)
    if score is None and warns:
        sys.exit(40)
    sys.exit(0)


if __name__ == "__main__":
    # Defensive: don't kill the orchestrator if a child catches SIGTERM
    signal.signal(signal.SIGCHLD, signal.SIG_DFL)
    main()
