"""Dynamic GPU selection + parallelism planning for omk_eval.

ONE canonical eval launcher must serve every host (single 24 GB 3090; the
2× 97 GB Blackwell box; cloud pods) without per-host edits or clones. This
module is the runtime brain: it probes the GPUs, picks the FREE one(s),
estimates how many request slots fit in their free VRAM, and computes the
context length — so templates can stay agnostic to parallelism and the runner
decides at launch.

Design rules:
  * stdlib-only (no torch / pynvml / aiohttp). It shells out to `nvidia-smi`.
    omk_eval is invoked with bare `python3` by the eval-suite shells and the
    pod bootstrap, so a third-party import here would break those callers.
  * SOFT-FAIL. Every probe/estimate degrades to a safe default. If
    `nvidia-smi` is missing, `probe_gpus()` returns [] and the caller falls
    back to exactly today's single-GPU / template-default behavior. The
    planner must never turn a working eval into a crash.
  * pure functions. No import of omk_eval (one-way dependency); callers pass
    their own `log` callable so messages land in the bench log.

Free-GPU policy is THRESHOLD (not zero-foreign-process): a GPU is usable when
it has enough free VRAM AND utilization is below a threshold. The operator
generally knows the box's state before launching, so a conservative
"refuse if any foreign process" policy would only make evals fail needlessly.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path


def _noop(_msg: str) -> None:
    pass


def _env_truthy(name: str) -> bool:
    """True when an env var is set to a truthy literal (1/true/yes/on)."""
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def _env_float(name: str, default: float) -> float:
    """Parse a float env var, falling back to `default` on unset/garbage."""
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


# ── GPU discovery ──────────────────────────────────────────────────────────


@dataclass
class GpuInfo:
    index: int
    mem_total_mib: int
    mem_free_mib: int
    util_pct: int
    n_compute_procs: int  # foreign compute processes currently on this GPU


def probe_gpus(log=_noop) -> list[GpuInfo]:
    """Return per-GPU state via nvidia-smi, or [] if it can't be queried.

    [] is the regression anchor: the caller treats it as "no planner info —
    use the single-GPU / template-default path", i.e. today's behavior.
    """
    if shutil.which("nvidia-smi") is None:
        return []
    try:
        out = subprocess.run(
            ["nvidia-smi",
             "--query-gpu=index,memory.total,memory.free,utilization.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5, check=False)
        if out.returncode != 0 or not out.stdout.strip():
            return []
    except Exception as e:  # FileNotFoundError, TimeoutExpired, …
        log(f"gpu_planner: nvidia-smi query failed ({e}); falling back")
        return []

    gpus: dict[int, GpuInfo] = {}
    for line in out.stdout.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4:
            continue
        try:
            idx, tot, free, util = (int(parts[0]), int(parts[1]),
                                    int(parts[2]), int(float(parts[3])))
        except ValueError:
            continue
        gpus[idx] = GpuInfo(index=idx, mem_total_mib=tot, mem_free_mib=free,
                            util_pct=util, n_compute_procs=0)

    # Count foreign compute processes per GPU. compute-apps reports a GPU
    # *uuid*, not an index, so join through a second index→uuid query.
    try:
        uo = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,uuid",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5, check=False)
        uuid2idx: dict[str, int] = {}
        for line in uo.stdout.strip().splitlines():
            p = [x.strip() for x in line.split(",")]
            if len(p) >= 2:
                uuid2idx[p[1]] = int(p[0])
        co = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5, check=False)
        for line in co.stdout.strip().splitlines():
            p = [x.strip() for x in line.split(",")]
            if not p or not p[0]:
                continue
            idx = uuid2idx.get(p[0])
            if idx is not None and idx in gpus:
                gpus[idx].n_compute_procs += 1
    except Exception:
        pass  # proc counts are advisory; threshold policy uses util+free

    return [gpus[i] for i in sorted(gpus)]


# ── Size estimation ────────────────────────────────────────────────────────

_MIB = 1024 * 1024
_CUDA_CTX_OVERHEAD_MIB = 700      # CUDA context + cublas workspaces per process
_VLLM_ACT_OVERHEAD_MIB = 4096     # vLLM activation + cudagraph capture headroom


def estimate_model_mib(model: str, backend: str, quant: str = "auto",
                       log=_noop) -> int:
    """Conservative estimate of weight VRAM for one full copy of the model.

    llama: GGUF on-disk size ≈ resident weights at -ngl 99.
    vLLM:  safetensors index total_size if present (exact), else
           params × dtype-bytes from config.json.
    Always rounds up and adds a fixed CUDA-context overhead. On any failure
    returns a large sentinel so the planner under-provisions parallelism
    rather than OOMing.
    """
    p = Path(model)
    try:
        if backend == "llama" or quant == "gguf" or p.suffix == ".gguf":
            gguf = p
            if p.is_dir():
                cands = sorted(p.glob("*.gguf"),
                               key=lambda f: f.stat().st_size, reverse=True)
                if not cands:
                    raise FileNotFoundError("no .gguf in model dir")
                gguf = cands[0]
            sz = gguf.stat().st_size
            return int(sz / _MIB) + _CUDA_CTX_OVERHEAD_MIB

        # vLLM / HF dir
        if p.is_dir():
            idx = p / "model.safetensors.index.json"
            if idx.is_file():
                meta = json.loads(idx.read_text()).get("metadata", {})
                tot = int(meta.get("total_size", 0))
                if tot > 0:
                    return (int(tot / _MIB) + _CUDA_CTX_OVERHEAD_MIB
                            + _VLLM_ACT_OVERHEAD_MIB)
            single = p / "model.safetensors"
            if single.is_file():
                return (int(single.stat().st_size / _MIB)
                        + _CUDA_CTX_OVERHEAD_MIB + _VLLM_ACT_OVERHEAD_MIB)
            cfg = p / "config.json"
            if cfg.is_file():
                d = json.loads(cfg.read_text())
                params = _approx_param_count(d)
                if params > 0:
                    dbytes = _dtype_bytes(quant, d)
                    return (int(params * dbytes / _MIB)
                            + _CUDA_CTX_OVERHEAD_MIB + _VLLM_ACT_OVERHEAD_MIB)
    except Exception as e:
        log(f"gpu_planner: model size estimate failed ({e}); using sentinel")
    # Unknown: assume it needs a big GPU (forces conservative parallel).
    return 48 * 1024


def _dtype_bytes(quant: str, cfg: dict) -> float:
    q = (quant or "auto").lower()
    if q in ("nvfp4a16", "fp4"):
        return 0.55
    if q in ("awq", "gptq", "int4", "q4"):
        return 0.55
    if q in ("int8", "q8"):
        return 1.05
    qc = (cfg.get("quantization_config") or {}).get("quant_method", "")
    if qc == "modelopt":
        return 0.55
    if qc in ("awq", "gptq", "gptqmodel"):
        return 0.55
    return 2.0  # bf16 / fp16


def _approx_param_count(cfg: dict) -> int:
    if cfg.get("num_parameters"):
        return int(cfg["num_parameters"])
    try:
        L = int(cfg.get("num_hidden_layers", 0))
        h = int(cfg.get("hidden_size", 0))
        inter = int(cfg.get("intermediate_size", h * 4))
        vocab = int(cfg.get("vocab_size", 0))
        if not (L and h):
            return 0
        # attn (~4 h^2) + mlp (~3 h*inter) per layer + embeddings (×2 tied-ish)
        per_layer = 4 * h * h + 3 * h * inter
        return L * per_layer + 2 * vocab * h
    except Exception:
        return 0


def estimate_kv_mib_per_slot(model_dir: str, ctx_tokens: int,
                             kv_dtype: str = "q8_0", log=_noop) -> int:
    """KV-cache MiB for ONE request slot at `ctx_tokens`.

    Reads config.json for layer/head geometry. Applies the Gemma-4
    sliding-window correction: sliding-attention layers cap their KV at the
    sliding window, only full-attention layers pay the whole ctx — without
    this a naive layers×ctx estimate over-counts Gemma 4 by ~5×. Falls back
    to a deliberately high constant when geometry is unknown (under-provision
    parallel rather than OOM).
    """
    bytes_per = 1.1 if kv_dtype.startswith("q8") else (
        0.6 if kv_dtype.startswith("q4") else 2.0)
    fallback = int(0.6 * (ctx_tokens / 1024.0)) + 1  # MiB; conservative-high
    try:
        cfg_path = Path(model_dir) / "config.json"
        if not cfg_path.is_file():
            return fallback
        d = json.loads(cfg_path.read_text())
        L = int(d.get("num_hidden_layers", 0))
        hkv = int(d.get("num_key_value_heads",
                        d.get("num_attention_heads", 0)))
        head_dim = int(d.get("head_dim", 0)) or (
            int(d.get("hidden_size", 0)) //
            max(1, int(d.get("num_attention_heads", 1))))
        if not (L and hkv and head_dim):
            return fallback
        sw = int(d.get("sliding_window", 0) or 0)
        pattern = int(d.get("sliding_window_pattern", 0) or 0)
        if sw and pattern:
            n_full = max(1, L // pattern)
            n_slide = L - n_full
            eff_tokens = n_full * ctx_tokens + n_slide * min(ctx_tokens, sw)
        else:
            eff_tokens = L * ctx_tokens
        # K and V, both, per layer-token: hkv * head_dim elements each.
        bts = eff_tokens * hkv * head_dim * 2 * bytes_per
        return max(1, int(math.ceil(bts / _MIB)))
    except Exception as e:
        log(f"gpu_planner: kv estimate failed ({e}); using fallback")
        return fallback


# ── llama.cpp memory geometry from the GGUF header (2026-12-12) ─────────────
# The config.json estimator above cannot see a GGUF: the llama path passes the
# .gguf itself, there is no config.json, and the fallback constant (0.6 MiB per
# 1k tokens) under-counts a Qwen3.8-27B q8_0 KV ~50x. On a 16 GB RTX 5080 that
# planned aime_30 at -c 212992 x 4 (compute-buffer OOM) and let lcb_v6_77q's
# pinned -c 262144 x 8 through (create_context failure). The llama plan now
# reads the real per-token KV, per-slot recurrent state and a compute reserve.

_LLAMA_COMPUTE_RESERVE_MIB = 1280   # compute buffers (opencoti ledger: ~974 MiB at
                                    # n_ubatch 1024 on a 27B) + fit-plan slack
_LLAMA_MTP_RESERVE_MIB = 768        # NextN/MTP self-draft context (ledger: 583 MiB)
_LLAMA_SAFETY_FRAC = 0.03           # of total VRAM, for fragmentation / drift
_KV_BYTES = {"q8_0": 34 / 32, "q4_0": 18 / 32, "q4_1": 20 / 32, "q5_0": 22 / 32,
             "q5_1": 24 / 32, "f16": 2.0, "bf16": 2.0, "f32": 4.0}


def read_gguf_kv(path: str, wanted_prefixes: tuple[str, ...] = ()) -> dict:
    """Header metadata of a GGUF (scalars, strings, arrays of scalars), streamed:
    tensor data is never read and the tokenizer arrays are skipped by seeking."""
    import struct
    out: dict = {}
    fixed = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f",
             7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise ValueError("not a GGUF")
        struct.unpack("<I", f.read(4))
        _nt, nkv = struct.unpack("<QQ", f.read(16))

        def rstr() -> str:
            n = struct.unpack("<Q", f.read(8))[0]
            return f.read(n).decode("utf-8", "replace")

        def rval(t: int, keep: bool):
            if t in fixed:
                fmt = fixed[t]
                return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]
            if t == 8:
                n = struct.unpack("<Q", f.read(8))[0]
                if keep:
                    return f.read(n).decode("utf-8", "replace")
                f.seek(n, 1)
                return None
            if t == 9:
                et, n = struct.unpack("<IQ", f.read(12))
                if et in fixed:
                    sz = struct.calcsize(fixed[et])
                    if keep and n <= 4096:
                        return [struct.unpack(fixed[et], f.read(sz))[0] for _ in range(n)]
                    f.seek(sz * n, 1)
                    return None
                return [rval(et, keep and n <= 4096) for _ in range(n)]
            raise ValueError(f"bad GGUF kv type {t}")

        for _ in range(nkv):
            k = rstr()
            t = struct.unpack("<I", f.read(4))[0]
            keep = not wanted_prefixes or k.startswith(wanted_prefixes)
            v = rval(t, keep and not k.startswith("tokenizer.ggml."))
            if keep and v is not None:
                out[k] = v
    return out


def _gguf_file(model: str) -> Path | None:
    p = Path(model)
    if p.is_file() and p.suffix == ".gguf":
        return p
    if p.is_dir():
        c = sorted((f for f in p.glob("*.gguf") if not f.name.startswith("mmproj")),
                   key=lambda f: f.stat().st_size, reverse=True)
        return c[0] if c else None
    return None


@dataclass
class LlamaGeometry:
    kv_bytes_per_token_full: float  # KV bytes per token over full-attention layers
    kv_bytes_per_token_swa: float   # same over sliding-window layers
    swa_window: int                 # tokens a SWA layer keeps per sequence (0 = none)
    rs_bytes_per_slot: float        # recurrent (SSM / linear-attention) state per sequence
    n_attn: int
    n_swa: int
    n_recurrent: int
    nextn: int
    source: str

    def slot_mib(self, slot_tokens: int) -> float:
        swa_tok = min(slot_tokens, self.swa_window) if self.swa_window else slot_tokens
        b = (slot_tokens * self.kv_bytes_per_token_full
             + swa_tok * self.kv_bytes_per_token_swa + self.rs_bytes_per_slot)
        return b / _MIB


def llama_geometry(model: str, kv_dtype: str = "q8_0", rs_bytes: float = 2.0,
                   log=_noop) -> LlamaGeometry | None:
    """Memory geometry of a GGUF for llama.cpp / opencoti. None if unreadable."""
    g = _gguf_file(model)
    if g is None:
        return None
    try:
        md = read_gguf_kv(str(g))
        arch = md.get("general.architecture", "")
        a = lambda k, d=None: md.get(f"{arch}.{k}", d)  # noqa: E731
        n_block = int(a("block_count", 0))
        nextn = int(a("nextn_predict_layers", 0) or 0)
        n_main = n_block - nextn
        if n_main <= 0:
            return None
        hkv = a("attention.head_count_kv", a("attention.head_count", 0))
        hkv_l = list(hkv) if isinstance(hkv, list) else [int(hkv)] * n_block
        kl, vl = int(a("attention.key_length", 0) or 0), int(a("attention.value_length", 0) or 0)
        if not kl:
            kl = vl = int(a("embedding_length", 0)) // max(1, int(a("attention.head_count", 1)))
        kl_swa = int(a("attention.key_length_swa", kl) or kl)
        vl_swa = int(a("attention.value_length_swa", vl) or vl)
        interval = int(a("full_attention_interval", 0) or 0)
        swa_win = int(a("attention.sliding_window", 0) or 0)
        swa_pat = a("attention.sliding_window_pattern")
        kvb = _KV_BYTES.get(kv_dtype, 2.0)
        full = swa = 0.0
        n_attn = n_swa = n_rec = 0
        for i in range(n_block):
            is_nextn = i >= n_main
            h = int(hkv_l[i]) if i < len(hkv_l) else int(hkv_l[-1])
            if interval and not is_nextn and (i + 1) % interval != 0:
                n_rec += 1          # recurrent layer: no KV, state per sequence
                continue
            if h == 0:
                n_rec += 1
                continue
            is_swa = bool(swa_win) and isinstance(swa_pat, list) and i < len(swa_pat) and bool(swa_pat[i])
            if is_swa:
                swa += h * (kl_swa + vl_swa) * kvb
                n_swa += 1
            else:
                full += h * (kl + vl) * kvb
                n_attn += 1
        rs = 0.0
        if n_rec:
            d_state = int(a("ssm.state_size", 0) or 0)
            d_inner = int(a("ssm.inner_size", 0) or 0)
            n_group = int(a("ssm.group_count", 0) or 0)
            d_conv = int(a("ssm.conv_kernel", 0) or 0)
            if d_state and d_inner:
                conv = max(0, d_conv - 1) * (d_inner + 2 * n_group * d_state) * rs_bytes
                ssm = d_state * d_inner * rs_bytes
                rs = n_rec * (conv + ssm)
            else:
                rs = n_rec * 4 * _MIB   # unknown recurrent layout: conservative
        geo = LlamaGeometry(full, swa, swa_win, rs, n_attn, n_swa, n_rec, nextn, f"gguf:{g.name}")
        log(f"gpu_planner: llama geometry {g.name} [{arch}]: attn {n_attn} + swa {n_swa} "
            f"(window {swa_win}) + recurrent {n_rec} + nextn {nextn}; KV {full / 1024:.1f} KiB/token "
            f"full, {swa / 1024:.1f} KiB/token swa ({kv_dtype}); state {rs / _MIB:.0f} MiB/slot")
        return geo
    except Exception as e:
        log(f"gpu_planner: GGUF geometry read failed ({e}); legacy estimate")
        return None


def plan_llama_slots(*, free_mib: int, total_mib: int, model_mib: int,
                     geo: LlamaGeometry, per_slot_tokens: int,
                     requested_parallel: int | None, max_parallel: int,
                     ctx_max: int, log=_noop) -> tuple[int, int]:
    """(parallel, ctx) that FIT: every slot keeps per_slot_tokens, and
    weights + KV arena + recurrent state + compute reserve <= free VRAM."""
    reserve = (_LLAMA_COMPUTE_RESERVE_MIB + (_LLAMA_MTP_RESERVE_MIB if geo.nextn else 0)
               + int(_LLAMA_SAFETY_FRAC * total_mib))
    budget = free_mib - model_mib - reserve
    slot = max(1.0, geo.slot_mib(per_slot_tokens))
    fits = int(budget // slot) if budget > 0 else 0
    by_ctx = max(1, ctx_max // max(1, per_slot_tokens))
    if fits < 1:
        log(f"gpu_planner: WARNING one slot of {per_slot_tokens} tokens needs {slot:.0f} MiB but only "
            f"{budget} MiB is left after weights {model_mib} + reserve {reserve}; launching 1 slot "
            "anyway (may OOM) — use a bigger GPU or a smaller per-slot budget")
        return 1, per_slot_tokens
    want = requested_parallel if requested_parallel and requested_parallel > 0 else fits
    par = max(1, min(want, fits, max_parallel, by_ctx))
    if requested_parallel and par < requested_parallel:
        log(f"gpu_planner: parallel {requested_parallel} requested but only {par} slot(s) of "
            f"{per_slot_tokens} tokens fit ({slot:.0f} MiB each, budget {budget} MiB) — clamped")
    ctx = par * per_slot_tokens
    log(f"gpu_planner: llama slots: {par} x {per_slot_tokens} tokens = ctx {ctx}; "
        f"{slot:.0f} MiB/slot, weights {model_mib} + reserve {reserve} + slots {par * slot:.0f} "
        f"= {model_mib + reserve + par * slot:.0f} of {free_mib} MiB free (fits {fits})")
    return par, ctx


# ── Selection + parallel/ctx planning ──────────────────────────────────────


def _parse_visible(env_val: str | None) -> set[int] | None:
    if not env_val:
        return None
    ids: set[int] = set()
    for tok in env_val.split(","):
        tok = tok.strip()
        if tok.isdigit():
            ids.add(int(tok))
    return ids or None


def select_gpus(gpus: list[GpuInfo], policy: str, need_mib: int,
                util_thresh: float = 0.15, log=_noop) -> list[int]:
    """THRESHOLD selection. A GPU is usable when free VRAM >= need_mib AND
    util < util_thresh*100. Honors an explicit id list as a filter and any
    preset CUDA_VISIBLE_DEVICES (never widens the caller's pin).
    """
    if not gpus:
        return []
    visible = _parse_visible(os.environ.get("CUDA_VISIBLE_DEVICES"))
    pol = (policy or "auto").strip().lower()
    explicit: set[int] | None = None
    if pol not in ("auto", "free"):
        explicit = {int(t) for t in pol.split(",") if t.strip().isdigit()}

    util_pct = util_thresh * 100.0
    usable: list[int] = []
    for g in gpus:
        if visible is not None and g.index not in visible:
            continue
        if explicit is not None and g.index not in explicit:
            continue
        if g.mem_free_mib < need_mib:
            log(f"gpu_planner: skip GPU{g.index} — free {g.mem_free_mib} MiB "
                f"< need {need_mib} MiB")
            continue
        if g.util_pct >= util_pct:
            log(f"gpu_planner: skip GPU{g.index} — util {g.util_pct}% "
                f">= thresh {util_pct:.0f}% (procs={g.n_compute_procs})")
            continue
        usable.append(g.index)

    if explicit is not None:
        dropped = explicit - set(usable)
        if dropped:
            log(f"gpu_planner: requested GPUs {sorted(dropped)} unusable "
                f"(busy/insufficient) — proceeding with {usable}")
    return usable


def plan_parallel(free_after_model_mib: int, kv_mib_per_slot: int,
                  requested: int | None, max_parallel: int = 8) -> int:
    """Slots that fit: clamp(requested or free//kv, 1, max_parallel)."""
    fits = max(1, free_after_model_mib // max(1, kv_mib_per_slot))
    want = requested if (requested and requested > 0) else fits
    return max(1, min(want, fits, max_parallel))


def plan_ctx(parallel: int, thinking_budget: int, content_headroom: int,
             ctx_max: int, requested_ctx: int, log=_noop) -> tuple[int, int]:
    """Per-slot ctx safety: guarantee (ctx // parallel) >= thinking_budget +
    content_headroom by bumping ctx UP. Only clamp parallel down as a last
    resort when even ctx_max can't fit the requested parallel.

    Extracted verbatim from the original omk_eval llama auto-bump so BOTH
    backends share identical math (the vLLM path had no auto-bump before).
    Returns (parallel, ctx); emits the same WARNING/AUTO-BUMP log lines.
    """
    ctx = requested_ctx
    if thinking_budget > 0:
        required_per_slot = thinking_budget + content_headroom
        required_ctx = parallel * required_per_slot
        if required_ctx > ctx_max:
            safe_parallel = max(1, ctx_max // required_per_slot)
            log(f"WARNING: llama_parallel={parallel} requires ctx "
                f"{required_ctx} > ctx_max {ctx_max}; clamping parallel "
                f"to {safe_parallel} (per-slot {ctx_max // safe_parallel} "
                f">= thinking_budget {thinking_budget} + headroom "
                f"{content_headroom})")
            parallel = safe_parallel
            required_ctx = parallel * required_per_slot
        if required_ctx > ctx:
            log(f"AUTO-BUMP llama_ctx: template={ctx} → required={required_ctx} "
                f"(parallel={parallel} × (thinking_budget={thinking_budget} "
                f"+ headroom={content_headroom}))")
            ctx = required_ctx
    return parallel, ctx


# ── Plan assembly ──────────────────────────────────────────────────────────


@dataclass
class GpuPlan:
    """The launch decision produced once per eval and consumed by both backends.

    `source` is the regression tell: "fallback" means the planner had no usable
    GPU info (no nvidia-smi, or no GPU met the THRESHOLD) and the caller must
    reproduce today's behavior exactly — no pin, template-default parallel.
    """
    gpu_ids: list[int]       # chosen physical nvidia-smi indices ([] = fallback)
    replicas: int            # model copies to launch (fleet lands in P4; 1 here)
    parallel: int            # per-replica request slots (after VRAM clamp)
    ctx: int                 # context length after plan_ctx auto-bump
    tensor_parallel: int     # >1 only when one copy must span GPUs
    gpu_mem_util: float      # vLLM --gpu-memory-utilization (consumed in P3)
    need_mib: int            # estimated per-copy weight VRAM (logging)
    source: str              # "planner" | "fallback"

    @property
    def effective_concurrency(self) -> int:
        """Total in-flight request slots across the fleet (replicas × parallel).

        P5 feeds this to the lm-eval/dispatcher num_concurrent so every server
        slot is kept busy. In P2/P3 (single server) replicas is 1.
        """
        return max(1, self.replicas) * max(1, self.parallel)

    def cuda_visible(self) -> str | None:
        """CUDA_VISIBLE_DEVICES value for the whole fleet, or None in fallback."""
        return ",".join(str(i) for i in self.gpu_ids) if self.gpu_ids else None


def build_plan(*, model_dir: str, backend: str, quant: str = "auto",
               requested_gpus: str = "auto", requested_parallel: int | None = None,
               requested_replicas: str = "auto", util_thresh: float = 0.15,
               max_parallel: int = 8, thinking_budget: int = 0,
               max_gen_toks: int = 0, content_headroom: int = 4096,
               ctx_max: int = 262144, requested_ctx: int = 32768,
               default_parallel: int = 2, kv_dtype: str = "q8_0",
               default_gpu_mem_util: float = 0.92, log=_noop) -> GpuPlan:
    """Probe → select → size → plan parallel + ctx. Soft-fails to today's path.

    The single source of truth for GPU selection and parallelism. Both the
    llama and vLLM launch paths call this once and consume the returned plan, so
    the free-GPU policy and auto-bump are shared. The auto-bump is BACKEND-AWARE
    because the two engines treat context differently:

      * llama.cpp `-c` is ONE KV arena shared across `--parallel` slots, so
        per-slot ctx = ctx // parallel must hold the reasoning budget → ctx is
        bumped parallel-multiplied (plan_ctx). This is the SAT_COLLAPSE fix.
      * vLLM `--max-model-len` is PER-REQUEST (PagedAttention); concurrency
        comes from data-parallel replicas + --max-num-seqs, NOT from dividing
        max-model-len. So vLLM is bumped only to fit the largest SINGLE request
        (prompt + full generation incl. thinking) — never ×concurrency — which
        is what prevents vLLM's HTTP-400-on-long-reasoning failure.
    """
    def _par_ctx(parallel_req: int | None,
                 free_after: int | None = None,
                 kv: int | None = None) -> tuple[int, int]:
        if free_after is not None and kv is not None:
            par = plan_parallel(free_after, kv, parallel_req, max_parallel)
        else:
            par = parallel_req if parallel_req else default_parallel
        if backend == "vllm":
            base = max_gen_toks or thinking_budget
            ctx = requested_ctx
            if base > 0:
                ctx = min(max(requested_ctx, base + content_headroom), ctx_max)
            return par, ctx
        return plan_ctx(par, thinking_budget, content_headroom, ctx_max,
                        requested_ctx, log=log)

    def _terminal(need: int, source: str) -> GpuPlan:
        par, ctx = _par_ctx(requested_parallel)
        return GpuPlan(gpu_ids=[], replicas=1, parallel=par, ctx=ctx,
                       tensor_parallel=1, gpu_mem_util=default_gpu_mem_util,
                       need_mib=need, source=source)

    def _fallback(need: int) -> GpuPlan:
        return _terminal(need, "fallback")

    gpus = probe_gpus(log)
    if not gpus:
        # No nvidia-smi / unreadable → exactly today's single-GPU path. This is
        # a CAPABILITY gap (we can't see GPUs), not contention, so we keep the
        # legacy unpinned launch rather than refusing — refusing here would break
        # CPU-only / non-nvidia hosts that work fine today.
        return _fallback(0)

    need = estimate_model_mib(model_dir, backend, quant, log=log)
    chosen = select_gpus(gpus, requested_gpus, need, util_thresh, log=log)
    if not chosen:
        # GPUs exist but none meets the THRESHOLD policy (free VRAM + util) right
        # now — the box is under CONTENTION. Silently launching UNPINNED here
        # inherits whatever GPUs are visible and reliably OOMs/crashes the moment
        # a co-tenant (another eval, an ollama model, a quant sweep) is resident.
        # That is exactly the T87 mk1_256k crash (2026-06-08): a 14.5 GB ollama
        # model on GPU0 → unpinned TP=2 vLLM serve → exit=20. So: optionally WAIT
        # for a GPU to free, then REFUSE loudly (source="contended") unless the
        # operator explicitly opts into the legacy unpinned fallback.
        wait_s = _env_float("OMK_GPU_WAIT_S", 0.0)
        allow_unpinned = _env_truthy("OMK_ALLOW_UNPINNED")
        if wait_s > 0:
            poll = min(10.0, max(2.0, wait_s / 10.0))
            log(f"gpu_planner: no GPU meets THRESHOLD (need≈{need}MiB free, "
                f"util<{util_thresh}) — waiting up to {wait_s:.0f}s for one to "
                f"free (poll {poll:.0f}s; set OMK_GPU_WAIT_S to tune)")
            deadline = time.monotonic() + wait_s
            while time.monotonic() < deadline:
                time.sleep(poll)
                gpus = probe_gpus(log)
                if not gpus:
                    break
                chosen = select_gpus(gpus, requested_gpus, need, util_thresh, log=log)
                if chosen:
                    log(f"gpu_planner: GPU(s) {sorted(chosen)} freed after waiting "
                        "— proceeding with a pinned launch")
                    break
        if not chosen:
            if allow_unpinned:
                log("gpu_planner: no free GPU, but OMK_ALLOW_UNPINNED=1 — falling "
                    "back to UNPINNED launch (today's path; may OOM/crash under "
                    "contention)")
                return _fallback(need)
            log("gpu_planner: REFUSING to launch — no GPU meets THRESHOLD "
                f"(need≈{need}MiB free + util<{util_thresh}) after waiting "
                f"{wait_s:.0f}s. An unpinned launch under contention crashes "
                "(T87 mk1_256k, exit=20). Free a GPU, raise OMK_GPU_WAIT_S to "
                "wait longer, or set OMK_ALLOW_UNPINNED=1 to force the legacy "
                "unpinned fallback.")
            return _terminal(need, "contended")

    chosen_gpus = [g for g in gpus if g.index in chosen]
    n_gpu = len(chosen)
    min_free = min(g.mem_free_mib for g in chosen_gpus)
    tightest = min(chosen_gpus, key=lambda g: g.mem_free_mib)

    # gpu_mem_util from the tightest chosen GPU's free fraction (vLLM, P3).
    gpu_mem_util = round(
        min(0.95, max(0.30, tightest.mem_free_mib / max(1, tightest.mem_total_mib))), 2)

    # replicas: one model copy per usable GPU unless the operator caps it.
    rr = str(requested_replicas).strip().lower()
    if rr in ("auto", ""):
        replicas = n_gpu
    else:
        try:
            replicas = max(1, min(int(rr), n_gpu))
        except ValueError:
            replicas = n_gpu

    # KV for ONE request slot at the requested ctx, in the SERVING KV dtype (the
    # caller passes the right one per backend: bf16 for a vLLM bf16/nvfp4a16 serve,
    # q8_0/q4 for a llama.cpp quantized KV arena).
    kv = estimate_kv_mib_per_slot(model_dir, requested_ctx, kv_dtype, log=log)

    # Tensor-parallel split when ONE serving copy can't fit a single GPU. A copy
    # overflows one card two ways:
    #   (1) the WEIGHTS alone exceed free VRAM, OR
    #   (2) weights + the KV for a single request at the requested ctx exceed the
    #       gpu_mem_util budget vLLM is given — the long-context case the old
    #       weights-only trigger was BLIND to. A 26B (~52GB) model fits one 96GB
    #       GPU, but its 512k KV (~42GB bf16) does not: 52+42 > 0.92×96 → vLLM
    #       OOMs at KV-block alloc on a single card. Splitting across GPUs (TP)
    #       pools the VRAM so the one copy + KV fit. This is the 512k-serve fix.
    usable_one = int(tightest.mem_total_mib * gpu_mem_util)
    one_copy_mib = need + kv
    tensor_parallel = 1
    if n_gpu > 1 and (need > min_free or one_copy_mib > usable_one):
        tensor_parallel = n_gpu
        replicas = 1  # the whole fleet is one split copy
        log(f"gpu_planner: TP={n_gpu} — one copy {one_copy_mib}MiB (weights "
            f"{need} + kv@{requested_ctx}tok {kv}) exceeds one-GPU budget "
            f"{usable_one}MiB (util {gpu_mem_util}); splitting across {n_gpu} GPUs")

    # Per-replica parallel from the COMBINED VRAM after weights (TP pools VRAM
    # across the fleet; min_free × tensor_parallel is the shared pool).
    free_after = max(0, min_free * tensor_parallel - need)
    geo = llama_geometry(model_dir, kv_dtype, log=log) if backend == "llama" else None
    if geo is not None:
        # Per-slot need: the thinking budget + headroom, and never less than what the
        # template's llama_ctx gives each of the slots it was written for (the hint, or
        # max_parallel): lcb_v6_77q's -c 262144 means 8 x 32768, not one 256k arena.
        ref_par = requested_parallel or max_parallel
        per_slot = max(thinking_budget + content_headroom if thinking_budget else 0,
                       requested_ctx // max(1, ref_par))
        parallel, ctx = plan_llama_slots(
            free_mib=min_free * tensor_parallel, total_mib=tightest.mem_total_mib * tensor_parallel,
            model_mib=need, geo=geo, per_slot_tokens=per_slot,
            requested_parallel=requested_parallel, max_parallel=max_parallel,
            ctx_max=ctx_max, log=log)
    else:
        parallel, ctx = _par_ctx(requested_parallel, free_after, kv)

    return GpuPlan(gpu_ids=chosen, replicas=replicas, parallel=parallel, ctx=ctx,
                   tensor_parallel=tensor_parallel, gpu_mem_util=gpu_mem_util,
                   need_mib=need, source="planner")
