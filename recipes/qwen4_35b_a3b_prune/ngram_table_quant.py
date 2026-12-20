#!/usr/bin/env python3
"""Quantize ONLY the n-gram (engram) table of a loaded Qwen4 model, in place, to measure what the table alone costs.

The table (160M rows x 128, 20.48B weights, 38 GiB in bf16) is a pure lookup: per token 16 rows are gathered (8 hash
heads for the bigram, 8 for the trigram), concatenated to 2,048 values and read by exactly two Linear layers of the PLE
block, ``key_proj`` and ``value_proj``. Two consequences this tool uses:

* any invertible change of basis of a head's 128 dimensions is free at run time: the table stores ``row @ A`` and the
  inverse is folded into the two projections (``had`` = a sign-flipped Hadamard, ``white`` = the metric of the two
  projections, so that a unit of rounding error costs the same in every stored dimension);
* after rounding, one 2,048 x 2,048 linear map fitted on calibration positions (``refit``) makes the rounded rows
  reproduce the original rows as well as a linear map can; it is folded into the same two projections.

The rows are replaced by their de-quantized values (fake quantization, stored in the model's bf16), so any forward
of the model measures the quantized table. Nothing is written to disk.

Used as a patch of qwen4_expert_map.py:  --patch ngram_table_quant.py::SPEC
SPEC = SCHEME[+g=N][+had][+white|+fisher=PLE_FISHER.pt[:LAMBDA[:MODE]]][+cp][+refit=SEQS.jsonl[:POSITIONS]]
  SCHEME  tern   per-row ternary {-1,0,+1} x one scale per row, the exact least-squares optimum per row
          p5     five levels {-2..2} x one scale per row          q4 / q8   symmetric 4-bit / 8-bit, one scale per row
          zero   the table removed (upper bound)                  none      only the basis change (must be loss-free)
          q2_0   llama.cpp GGML_TYPE_Q2_0 (group 64, fp16 d = the group's absmax, levels {-1,0,1,2} x d, 2.25 bpw):
                 the reference encoder, i.e. what a stock converter writes (absmax d: the +2 level is never used)
          q2_0s  the same format and decoder, d searched per group (sign included: a negative d gives the levels
                 {-2,-1,0,1} x |d|) for the least squared error -- a better encoder for the stock kernels
  iq4_nl  GGML_TYPE_IQ4_NL, encoded and decoded by libggml itself (ggml_quantize_chunk, the code llama-quantize
          runs: blocks of 32, fp16 d, the 16 non-linear levels kvalues_iq4nl, its own 15-scale search; no imatrix --
          a get_rows table gets none in a GGUF), 4.5 bpw. The library: NGRAM_GGML_LIB=.../libggml-base.so (default
          $LLAMA_CPP/build/bin, then /opt/llama.cpp/build/bin); NGRAM_GGML_THREADS caps the encoder threads (default:
          the cores this process may run on)
  ktq3    KTQ3_0 "r15" (omk_qad bm-934): per 128 values (= one row of a head) one fp16 d, values d x {0, ±1, ±2,
          ±3, ±5} (two trit planes 3 t1 + 2 t2), 3.375 bpw; the encoder of record (omk_qad.ternary grid_quant table
          r15, iters 4: least-squares d from the starts absmax/5 x {1, .9, .8}, the best fit kept), ported op for op
          (bit-identical, test_ngram_table_quant.py), so the values are what a KTQ3_0 GGUF decodes to
          iq4_nl and ktq3 have a fixed block: no g=, no +cp (a restored norm would leave the format); bases (+had,
          +white, +fisher) and +refit work as for every scheme
  g=N     one scale per N consecutive values of a row instead of per row (N divides the row width; default = the row;
          q2_0* are always g=64)
  cp      norm restore (arXiv 2610.21810): each scale unit (row, or group with g= / q2_0*) rescaled so the de-quantized
          unit has the original's L2 norm (the new scale rounded to fp16 like the stored one; exact for the ±1/±2
          level schemes tern / q2_0*). Trades squared error for an unshrunk norm
  fisher  PLE_FISHER.pt[:LAMBDA[:MODE]] the basis from omk_qad.kfac_ple's per-head factors: G_h = the true Fisher of
          the gradient at the gathered vector (everything after the gather: projections, key norm, gate, conv), C_h =
          the usage-weighted covariance of the gathered rows. MODE gm (default): A Aᵀ = C⁻¹ # G (geometric mean, the
          optimum for a per-row-scale quantizer, see fisher_basis); g4 = G^(1/4); g2 = G^(1/2) (full whitening, like
          +white: measured worse). LAMBDA (default 0.01) x mean diagonal damps G and C
"""
import ctypes
import json
import math
import os
import time
from pathlib import Path

SCHEMES = {"tern": (1, math.log2(3)), "p5": (2, math.log2(5)), "q4": (7, 4.0), "q8": (127, 8.0),
           "q2_0": (0, 2.0), "q2_0s": (0, 2.0), "iq4_nl": (0, 4.0), "ktq3": (0, 3.25)}
Q2_0_GROUP = 64
FIXED_GROUP = {"q2_0": Q2_0_GROUP, "q2_0s": Q2_0_GROUP, "iq4_nl": 32, "ktq3": 128}  # values per fp16 scale

# GGML_TYPE_IQ4_NL (ggml.h enum value 20; the loaded library's own name for it is checked)
GGML_TYPE_IQ4_NL = 20
IQ4_NL_BLOCK, IQ4_NL_BYTES = 32, 18
KVALUES_IQ4NL = (-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113)
# KTQ3_0 r15 = omk_qad.ternary GRID_TABLES["r15"] / GRID_STARTS / grid_quant(iters=4)
KTQ3_G = 128
KTQ3_TABLE = (0, 1, 2, 3, 5)
KTQ3_STARTS = (1.0, 0.9, 0.8)
KTQ3_ITERS = 4
KTQ3_SUBCHUNK = 1 << 18  # rows per pass: bounds the GPU temporaries (rows are independent: same bits)


def ternary_rows(x):
    """Exact per-row optimum of min ||x - s*t||^2 over t in {-1,0,1}^n, s > 0; returns the de-quantized rows."""
    import torch

    a = x.abs()
    srt, _ = torch.sort(a, dim=1, descending=True)
    cs = torch.cumsum(srt, dim=1)
    k = torch.arange(1, x.shape[1] + 1, device=x.device, dtype=x.dtype)
    best = torch.argmax(cs * cs / k, dim=1, keepdim=True)
    scale = (torch.gather(cs, 1, best) / (best + 1).to(x.dtype)).to(torch.float16).to(x.dtype)
    thr = torch.gather(srt, 1, best)
    return torch.where(a >= thr, torch.sign(x) * scale, torch.zeros_like(x))


def uniform_rows(x, levels: int):
    """Symmetric uniform rounding to {-levels..levels} x one fp16 scale per row; the scale is searched per row."""
    import torch

    amax = x.abs().amax(dim=1, keepdim=True).clamp_min(1e-12)
    best, best_err = None, None
    for f in ([1.0] if levels >= 127 else [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.42, 0.35]):
        d = (amax * f / levels).to(torch.float16).to(x.dtype).clamp_min(1e-12)
        q = torch.clamp(torch.round(x / d), -levels, levels) * d
        err = ((q - x) ** 2).sum(dim=1, keepdim=True)
        if best is None:
            best, best_err = q, err
        else:
            take = err < best_err
            best, best_err = torch.where(take, q, best), torch.where(take, err, best_err)
    return best


def q2_0_rows(x, search: bool = False):
    """GGML_TYPE_Q2_0 of rows of exactly 64 values (de-quantized).

    Reference encoder (``quantize_row_q2_0_ref``, ggml-quants.c; identical in llama.cpp b12386): d = the fp32 absmax,
    q = clamp(roundf(x / d), -1, 2) with C ``roundf`` (half away from zero), stored d = fp16(d); value = q * fp16(d).
    The +2 level is never used. ``search``: d from a grid of ±absmax fractions (fp16 values, a negative d flips the
    levels to {-2,-1,0,1} x |d|), the least squared error per group; the decoder is the stock one.
    """
    import torch

    def roundf(v):
        return torch.trunc(v + 0.5 * torch.sign(v))

    amax = x.abs().amax(dim=1, keepdim=True)
    if not search:
        inv = torch.where(amax > 0, 1.0 / amax, torch.zeros_like(amax))
        return torch.clamp(roundf(x * inv), -1, 2) * amax.to(torch.float16).to(x.dtype)
    best = best_err = None
    for f in (1.0, 0.85, 0.75, 0.66, 0.6, 0.55, 0.5, 0.45, 0.4, -0.4, -0.45, -0.5, -0.55, -0.6, -0.66, -0.75, -1.0):
        d = (amax * f).to(torch.float16).to(x.dtype)
        inv = torch.where(d != 0, 1.0 / d, torch.zeros_like(d))
        q = torch.clamp(roundf(x * inv), -1, 2) * d
        err = ((q - x) ** 2).sum(dim=1, keepdim=True)
        if best is None:
            best, best_err = q, err
        else:
            take = err < best_err
            best, best_err = torch.where(take, q, best), torch.where(take, err, best_err)
    return best


_GGML = {}


def ggml_lib(path: str | None = None):
    """libggml-base loaded once per path (ctypes; the calls drop the GIL), checked to name type 20 iq4_nl."""
    if path is None:
        lc = os.environ.get("LLAMA_CPP")
        cands = [os.environ.get("NGRAM_GGML_LIB"), lc and os.path.join(lc, "build", "bin", "libggml-base.so"),
                 "/opt/llama.cpp/build/bin/libggml-base.so"]
        path = next((c for c in cands if c and os.path.exists(c)), None)
        if path is None:
            raise SystemExit(f"QPATCH_ABORT iq4_nl needs libggml-base.so: set NGRAM_GGML_LIB (tried {cands})")
    if path not in _GGML:
        lib = ctypes.CDLL(path)
        lib.ggml_quantize_chunk.restype = ctypes.c_size_t
        lib.ggml_quantize_chunk.argtypes = (ctypes.c_int, ctypes.POINTER(ctypes.c_float), ctypes.c_void_p,
                                            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
                                            ctypes.POINTER(ctypes.c_float))
        lib.ggml_row_size.restype = ctypes.c_size_t
        lib.ggml_row_size.argtypes = (ctypes.c_int, ctypes.c_int64)
        lib.ggml_type_name.restype = ctypes.c_char_p
        lib.ggml_type_name.argtypes = (ctypes.c_int,)
        name = lib.ggml_type_name(GGML_TYPE_IQ4_NL).decode()
        if name != "iq4_nl" or lib.ggml_row_size(GGML_TYPE_IQ4_NL, IQ4_NL_BLOCK) != IQ4_NL_BYTES:
            raise SystemExit(f"QPATCH_ABORT {path}: ggml type {GGML_TYPE_IQ4_NL} is {name!r}, not a 32/18 iq4_nl")
        lib.omk_path = os.path.realpath(path)
        _GGML[path] = lib
    return _GGML[path]


def _threads() -> int:
    n = int(os.environ.get("NGRAM_GGML_THREADS", "0"))
    return n or len(os.sched_getaffinity(0))


def iq4_nl_encode(x, lib=None):
    """float32 numpy [rows, n] (n a multiple of 32) -> the IQ4_NL bytes [rows, n / 32 * 18], by ggml_quantize_chunk
    (no importance), row chunks in parallel threads."""
    import numpy as np
    from concurrent.futures import ThreadPoolExecutor

    lib = lib or ggml_lib()
    x = np.ascontiguousarray(x, dtype=np.float32)
    rows, n = x.shape
    if n % IQ4_NL_BLOCK:
        raise SystemExit(f"QPATCH_ABORT iq4_nl rows must be a multiple of {IQ4_NL_BLOCK} wide, got {n}")
    rs = n // IQ4_NL_BLOCK * IQ4_NL_BYTES
    out = np.empty((rows, rs), dtype=np.uint8)
    fp = ctypes.POINTER(ctypes.c_float)
    th = _threads()
    step = max(1, -(-rows // (th * 4)))

    def run(r0):
        r1 = min(r0 + step, rows)
        got = lib.ggml_quantize_chunk(GGML_TYPE_IQ4_NL, x[r0:r1].ctypes.data_as(fp), out[r0:r1].ctypes.data, 0,
                                      r1 - r0, n, None)
        if got != (r1 - r0) * rs:
            raise RuntimeError(f"ggml_quantize_chunk wrote {got} bytes, expected {(r1 - r0) * rs}")

    with ThreadPoolExecutor(th) as ex:
        list(ex.map(run, range(0, rows, step)))
    return out


def iq4_nl_decode(raw, n: int):
    """IQ4_NL bytes [rows, n / 32 * 18] -> float32 [rows, n], as dequantize_row_iq4_nl: fp16 d x kvalue, one fp32
    product per value; the low nibbles are values 0..15 of a block, the high ones 16..31."""
    import numpy as np

    blk = np.ascontiguousarray(raw, dtype=np.uint8).reshape(-1, IQ4_NL_BYTES)
    d = blk[:, :2].copy().view("<f2").astype(np.float32)  # [B, 1]
    qs = blk[:, 2:]
    q = np.concatenate([qs & 0xF, qs >> 4], 1)
    kv = np.array(KVALUES_IQ4NL, dtype=np.float32)
    return (d * kv[q]).reshape(-1, n)


def iq4_nl_rows(x):
    """De-quantized IQ4_NL rows (libggml's bytes) of a float32 chunk, back on its device."""
    import torch

    xn = x.detach().to("cpu", torch.float32).contiguous().numpy()
    return torch.from_numpy(iq4_nl_decode(iq4_nl_encode(xn), x.shape[1])).to(x.device, x.dtype)


def ktq3_rows(x, iters: int = KTQ3_ITERS, return_qd: bool = False):
    """KTQ3_0 r15 of rows (width a multiple of 128): omk_qad.ternary._table_quant_torch(x, "r15", None, iters),
    op for op. Values float32 [rows, n], or with ``return_qd`` the codes q [rows, n / 128, 128] (float, in
    {0, ±1, ±2, ±3, ±5}) and the fp16-valued scales d [rows, n / 128]."""
    import torch

    rows, n = x.shape
    if n % KTQ3_G:
        raise SystemExit(f"QPATCH_ABORT ktq3 rows must be a multiple of {KTQ3_G} wide, got {n}")
    if rows > KTQ3_SUBCHUNK:
        parts = [ktq3_rows(x[s:s + KTQ3_SUBCHUNK], iters, return_qd) for s in range(0, rows, KTQ3_SUBCHUNK)]
        if return_qd:
            return torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts])
        return torch.cat(parts)
    w = x.detach().float().reshape(rows, n // KTQ3_G, KTQ3_G)
    lv = torch.tensor(KTQ3_TABLE, dtype=torch.float32, device=w.device)
    mids = (lv[1:] + lv[:-1]) / 2
    tiny = torch.finfo(torch.float32).tiny
    amax = w.abs().amax(-1)
    best_q = best_d = best_e = None
    for s0 in KTQ3_STARTS:  # no importance: omk's imp = ones, and 1 x q is exact, so it is left out
        d = (amax * s0 / lv[-1]).clamp_min(tiny)
        for _ in range(iters + 1):
            a = w / d[..., None]
            q = lv[torch.bucketize(a.abs(), mids)] * torch.sign(a)
            d = ((q * w).sum(-1) / (q * q).sum(-1).clamp_min(tiny)).clamp_min(tiny)
        d = d.half().float()
        q[(d == 0)[..., None].expand_as(q)] = 0
        e = ((q * d[..., None] - w) ** 2).sum(-1)
        if best_e is None:
            best_q, best_d, best_e = q, d, e
        else:
            k = e < best_e
            best_q = torch.where(k[..., None], q, best_q)
            best_d = torch.where(k, d, best_d)
            best_e = torch.where(k, e, best_e)
    if return_qd:
        return best_q, best_d
    return (best_q * best_d[..., None]).reshape(rows, n)


def norm_restore(x, q):
    """Rows of ``q`` rescaled to the L2 norm of the same rows of ``x``, the implied scale kept fp16-representable.

    The scale of a unit is max|q| / max|level|; fp16(r * max|q|) / max|q| as the factor keeps it an fp16 value times a
    power of two (exact for levels ±1, ±2). All-zero units stay zero.
    """
    import torch

    qn, xn = q.norm(dim=1, keepdim=True), x.norm(dim=1, keepdim=True)
    amax = q.abs().amax(dim=1, keepdim=True)
    r = torch.where(qn > 0, xn / qn.clamp_min(1e-30), torch.ones_like(qn))
    big = (r * amax).to(torch.float16).to(q.dtype)  # the new max|value|: an fp16 number
    return torch.where(amax > 0, q / amax.clamp_min(1e-30) * big, q)  # q / amax = the levels' ratios, exact


def quantize_rows(x, scheme: str):
    """De-quantized rows of one chunk (float32 in, float32 out)."""
    import torch

    if scheme == "none":
        return x
    if scheme == "zero":
        return torch.zeros_like(x)
    if scheme == "tern":
        return ternary_rows(x)
    if scheme in ("q2_0", "q2_0s"):
        if x.shape[1] != Q2_0_GROUP:
            raise SystemExit(f"QPATCH_ABORT q2_0 rows must be {Q2_0_GROUP} wide, got {x.shape[1]}")
        return q2_0_rows(x, search=scheme == "q2_0s")
    if scheme == "iq4_nl":
        return iq4_nl_rows(x)
    if scheme == "ktq3":
        return ktq3_rows(x)
    return uniform_rows(x, SCHEMES[scheme][0])


def hadamard(n: int, seed: int = 0):
    """Orthogonal n x n: normalised Sylvester Hadamard with seeded column signs."""
    import torch

    h = torch.ones(1, 1, dtype=torch.float64)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    g = torch.Generator().manual_seed(seed)
    signs = torch.randint(0, 2, (n,), generator=g, dtype=torch.float64) * 2 - 1
    return h * signs / math.sqrt(n)


def _psd_pow(m, p: float):
    """m^p of a symmetric PSD matrix (eigenvalues clamped at 0)."""
    import torch

    ev, evec = torch.linalg.eigh((m + m.T) / 2)
    return evec @ torch.diag(ev.clamp_min(0) ** p) @ evec.T


def fisher_basis(g, lam: float, c=None, mode: str = "gm"):
    """The stored basis A of one head from its Fisher G (and row covariance C), symmetric float64, unit mean diagonal.

    A per-row-scale quantizer's error in the stored basis is ~isotropic with a size set by the stored row's norm, so
    the expected loss of a basis A is ∝ tr(Aᵀ C A) · tr(A⁻¹ G A⁻ᵀ) (C = E[eᵀe] over the gathered rows, usage
    weighted). Its minimum is at A Aᵀ = C⁻¹ # G = C^-1/2 (C^1/2 G C^1/2)^1/2 C^-1/2 (matrix geometric mean; =
    G^1/2 for C = I, NOT G: whitening by G alone (``g2``) blows the rows up along the directions the loss sees and
    wins nothing). ``mode``: gm (needs C), g4 = G^(1/4) (gm with C taken isotropic), g2 = G^(1/2) (full whitening).
    Both G and C get lam x their mean diagonal added.
    """
    import torch

    def damp(m):
        m = m.double()
        return m + lam * m.diagonal().mean() * torch.eye(m.shape[0], dtype=m.dtype, device=m.device)

    g = damp(g)
    if mode == "g2":
        a = _psd_pow(g, 0.5)
    elif mode == "g4":
        a = _psd_pow(g, 0.25)
    elif mode == "gm":
        if c is None:
            raise SystemExit("QPATCH_ABORT +fisher mode gm needs the row covariance C in the factor file (or :g4)")
        c = damp(c.to(g.device))
        ch, cih = _psd_pow(c, 0.5), _psd_pow(c, -0.5)
        a = _psd_pow(cih @ _psd_pow(ch @ g @ ch, 0.5) @ cih, 0.5)
    else:
        raise SystemExit(f"QPATCH_ABORT unknown +fisher mode {mode!r} (gm, g4, g2)")
    return a / a.diagonal().mean()


def head_bases(key_w, value_w, heads: int, hd: int, groups: int, white: bool, had: bool, fisher=None,
               lam: float = 0.01, cov=None, mode: str = "gm"):
    """Per head the stored basis A (row' = row @ A) and its inverse, both float64 on the projections' device.

    ``fisher``: [heads, hd, hd] (the table's G per head; ``cov`` its row covariance C) -> A = :func:`fisher_basis`
    instead of the identity / the projections' metric (``white``).
    """
    import torch

    dev = key_w.device
    out = []
    hm = hadamard(hd).to(dev) if had else torch.eye(hd, dtype=torch.float64, device=dev)
    for h in range(heads):
        a = torch.eye(hd, dtype=torch.float64, device=dev)
        if fisher is not None:
            a = fisher_basis(fisher[h].to(dev), lam, None if cov is None else cov[h], mode)
        elif white:
            cols = slice(h * hd, (h + 1) * hd)
            kw, vw = key_w[:, cols].double(), value_w[:, cols].double()
            # the key is RMS-normalised per stream afterwards, so every stream's block and the value block get the
            # same total weight (trace 1) instead of their raw scales
            m = vw.T @ vw / (vw ** 2).sum()
            for kg in kw.chunk(groups, dim=0):
                m = m + kg.T @ kg / (kg ** 2).sum() / groups
            ev, evec = torch.linalg.eigh(m)
            ev = ev.clamp_min(ev.max() * 1e-6)
            a = evec @ torch.diag(ev.sqrt()) @ evec.T
            a = a / a.diagonal().mean()
        a = a @ hm
        out.append((a, torch.linalg.inv(a)))
    return out


def calib_ids(ple, path: str, positions: int, dev):
    """n-gram row ids [N, heads] of the first POSITIONS token positions of a seqs jsonl (the model's own hashing)."""
    import torch

    got, n = [], 0
    hook = ple.ple_embedding.ngram_embedding.register_forward_pre_hook(lambda _m, args: got.append(args[0].detach().cpu()))
    try:
        with open(path) as f, torch.no_grad():
            for ln in f:
                if n >= positions:
                    break
                r = json.loads(ln)
                ids = (r["ids"] if "ids" in r else r["prompt_ids"] + r["gen_ids"])[:65536]
                ple.ple_embedding(torch.tensor([ids], dtype=torch.long, device=dev), None)
                n += len(ids)
    finally:
        hook.remove()
    return torch.cat([g.reshape(-1, g.shape[-1]) for g in got])[:positions]


def apply(model, spec: str) -> dict:
    """Quantize the table of every PLE layer of ``model`` in place; returns a summary for the run's state."""
    import torch

    parts = spec.split("+")
    scheme, opts = parts[0], parts[1:]
    if scheme not in (*SCHEMES, "zero", "none"):
        raise SystemExit(f"QPATCH_ABORT unknown scheme {scheme!r}")
    had, white, cp = "had" in opts, "white" in opts, "cp" in opts
    refit = next((o.split("=", 1)[1] for o in opts if o.startswith("refit=")), None)
    grp = next((int(o.split("=", 1)[1]) for o in opts if o.startswith("g=")), 0)
    fis = next((o.split("=", 1)[1] for o in opts if o.startswith("fisher=")), None)
    unknown = [o for o in opts if o not in ("had", "white", "cp") and not o.startswith(("refit=", "g=", "fisher="))]
    if unknown:
        raise SystemExit(f"QPATCH_ABORT unknown options {unknown}")
    if fis and white:
        raise SystemExit("QPATCH_ABORT +fisher and +white are two different bases: pick one")
    if scheme in FIXED_GROUP:
        if grp not in (0, FIXED_GROUP[scheme]):
            raise SystemExit(f"QPATCH_ABORT {scheme} has a fixed group of {FIXED_GROUP[scheme]}")
        grp = FIXED_GROUP[scheme]
    if scheme in ("iq4_nl", "ktq3") and cp:
        raise SystemExit(f"QPATCH_ABORT +cp is not defined for {scheme} (the restored scale would leave the format)")
    ggml = ggml_lib().omk_path if scheme == "iq4_nl" else None  # fail before the table is touched
    fisher_layers, lam, fmode = None, 0.01, None
    if fis:
        fpath, *rest = fis.split(":")
        lam = float(rest[0]) if rest and rest[0] else 0.01
        fmode = rest[1] if len(rest) > 1 else "gm"
        fisher_layers = torch.load(fpath, map_location="cpu", weights_only=False)["layers"]
    ples = [(n, m) for n, m in model.named_modules() if hasattr(m, "ple_embedding") and hasattr(m, "key_proj")]
    if not ples:
        raise SystemExit("QPATCH_ABORT no PLE layer found")
    info = {"spec": spec, "layers": []}
    for name, ple in ples:
        t0 = time.time()
        emb, e = ple.ple_embedding.ngram_embedding, ple.ple_embedding
        w = emb.weight.data
        hd, heads = w.shape[1], e.ngram_heads
        dev = ple.key_proj.weight.device
        kw, vw = ple.key_proj.weight.data, ple.value_proj.weight.data
        groups = kw.shape[0] // vw.shape[0]
        fg, fl = None, {}
        if fisher_layers is not None:
            if e.layer_idx not in fisher_layers:
                raise SystemExit(f"QPATCH_ABORT {fis}: no factors for PLE layer {e.layer_idx} ({list(fisher_layers)})")
            fl = fisher_layers[e.layer_idx]
            if (fl["heads"], fl["row_dim"]) != (heads, hd) or list(fl["head_vocab_sizes"]) != list(e.head_vocab_sizes):
                raise SystemExit(f"QPATCH_ABORT {fis}: layout differs from layer {e.layer_idx}")
            fg = fl["G"]
        bases = head_bases(kw, vw, heads, hd, groups, white, had, fg, lam, None if fg is None else fl.get("C"),
                           fmode or "gm")
        ids = y = None
        if refit:
            path, _, npos = refit.partition(":")
            ids = calib_ids(ple, path, int(npos or 400000), dev)
            y = w[ids.reshape(-1)].reshape(ids.shape[0], heads * hd)         # original rows, before rounding
        num = den = 0.0
        step = 1 << 20
        for h in range(heads):
            a, _ = bases[h]
            a32 = a.float()
            lo, hi = e.head_offsets[h], e.head_offsets[h] + e.head_vocab_sizes[h]
            for s in range(lo, hi, step):
                x = w[s:min(s + step, hi)].to(dev, torch.float32) @ a32
                if grp and grp != hd:
                    if hd % grp:
                        raise SystemExit(f"QPATCH_ABORT g={grp} does not divide the row width {hd}")
                    xu = x.reshape(-1, grp)
                    qu = quantize_rows(xu, scheme)
                    q = (norm_restore(xu, qu) if cp else qu).reshape(x.shape)
                else:
                    q = quantize_rows(x, scheme)
                    if cp:
                        q = norm_restore(x, q)
                num += float(((q - x) ** 2).sum())
                den += float((x ** 2).sum())
                w[s:min(s + step, hi)] = q.to(w.dtype).cpu()
        # the map from stored rows back to what the projections expect: the inverse bases, or the fitted map
        b = torch.zeros(heads * hd, heads * hd, dtype=torch.float64, device=dev)
        for h in range(heads):
            b[h * hd:(h + 1) * hd, h * hd:(h + 1) * hd] = bases[h][1]
        fit = None
        if refit and scheme != "zero":
            xtx = torch.zeros_like(b)
            xty = torch.zeros_like(b)
            e0 = e1 = yy = 0.0
            for s in range(0, ids.shape[0], 16384):
                xs = w[ids[s:s + 16384].reshape(-1)].reshape(-1, heads * hd).to(dev, torch.float64)
                ys = y[s:s + 16384].to(dev, torch.float64)
                xtx += xs.T @ xs
                xty += xs.T @ ys
                e0 += float(((xs @ b - ys) ** 2).sum())
                yy += float((ys ** 2).sum())
            lam = 1e-6 * float(xtx.diagonal().mean())
            b_fit = torch.linalg.solve(xtx + lam * torch.eye(b.shape[0], dtype=b.dtype, device=dev), xty)
            for s in range(0, ids.shape[0], 16384):
                xs = w[ids[s:s + 16384].reshape(-1)].reshape(-1, heads * hd).to(dev, torch.float64)
                e1 += float(((xs @ b_fit - y[s:s + 16384].to(dev, torch.float64)) ** 2).sum())
            fit = {"positions": int(ids.shape[0]), "rel_err_before": e0 / yy, "rel_err_after": e1 / yy}
            b = b_fit
        ple.key_proj.weight.data = (kw.double() @ b.T).to(kw.dtype)
        ple.value_proj.weight.data = (vw.double() @ b.T).to(vw.dtype)
        rows = int(sum(e.head_vocab_sizes))
        bits = 0.0 if scheme in ("zero", "none") else SCHEMES[scheme][1] + 16 / (grp or hd)
        li = {"layer": name, "rows": rows, "row_dim": hd, "heads": heads, "rel_err_stored_basis": num / max(den, 1e-30),
              "nominal_bits_per_weight": round(bits, 3), "nominal_gib": round(rows * hd * bits / 8 / 2**30, 2),
              "refit": fit, "fisher": fis, "fisher_lambda": lam if fis else None, "fisher_mode": fmode, "cp": cp,
              "seconds": round(time.time() - t0)}
        if ggml:
            li["ggml_lib"], li["ggml_threads"] = ggml, _threads()
        info["layers"].append(li)
        print("QPATCH_NGRAM", json.dumps(li), flush=True)
        del ids, y
        torch.cuda.empty_cache()
    return info


def _check_rows(rows: int, n: int, seed: int = 0):
    """float32 [rows, n] test rows: gaussian at the table's scale, heavy tails, and the edge rows (zero, one spike,
    sub-GROUP_MAX_EPS, equal values, exact level ties)."""
    import torch

    torch.manual_seed(seed)
    x = torch.randn(rows, n) * 0.02
    t = torch.distributions.StudentT(2.0).sample((rows // 4, n)) * 0.01
    x[: rows // 4] = t
    e = rows // 4
    x[e] = 0
    x[e + 1] = 0
    x[e + 1, 5] = 0.3
    x[e + 2] = 1e-20
    x[e + 3] = 0.01
    x[e + 4] = torch.arange(n, dtype=torch.float32).remainder(11) - 5  # integer codes: r15 / level ties
    x[e + 5] = -x[e + 4]
    return x


def selfcheck(rows: int = 65536, device: str = "cpu", omk: str | None = None) -> dict:
    """The two formats against their references, for a host about to run the arms (``--selfcheck``):

    * iq4_nl: the tool's values = libggml's own decoder (to_float) of libggml's bytes, and those bytes = omk_qad.iq4's
      independent port (encode_reference); encoder throughput -> the wall time of the 20.48B-weight table;
    * ktq3: the tool's port on DEVICE = omk_qad.ternary.grid_quant(table r15) on the CPU (bit-exact on the CPU; on a
      GPU the share of equal values is reported, float sums reduce in another order there), and every value
      round-trips through omk_qad.ktq3_codec pack -> decode unchanged; codec.quantize -> decode = the CPU values.
    Raises SystemExit on a failure; returns the measurements.
    """
    import sys

    import numpy as np
    import torch

    if omk:
        sys.path.insert(0, omk)
    from omk_qad import iq4, ktq3_codec, ternary
    from omk_qad.ggml_lib import GGMLLib

    out = {"rows": rows, "device": device}
    x = _check_rows(rows, 128)
    lib = ggml_lib()
    out["ggml_lib"], out["ggml_threads"] = lib.omk_path, _threads()
    t0 = time.time()
    raw = iq4_nl_encode(x.numpy(), lib)
    dt = time.time() - t0
    out["iq4_nl_mweights_per_s"] = round(x.numel() / dt / 1e6, 1)
    out["iq4_nl_table_minutes"] = round(160003086 * 128 / (x.numel() / dt) / 60, 1)
    gl = GGMLLib(Path(lib.omk_path).parent.parent.parent)
    ref = gl.quantize(GGML_TYPE_IQ4_NL, x.numpy())
    if not np.array_equal(raw, ref):
        raise SystemExit("NGQ_SELFCHECK_FAIL iq4_nl bytes differ between two libggml calls")
    port = iq4.encode_reference("IQ4_NL", x).reshape(rows, -1).numpy()
    out["iq4_nl_port_rows_equal"] = int((port == raw).all(1).sum())
    if not np.array_equal(port, raw):
        raise SystemExit(f"NGQ_SELFCHECK_FAIL iq4_nl: omk_qad.iq4 port != libggml on {rows - out['iq4_nl_port_rows_equal']} rows")
    vals = iq4_nl_rows(x).numpy()
    if not np.array_equal(vals, gl.dequantize(GGML_TYPE_IQ4_NL, raw, 128)):
        raise SystemExit("NGQ_SELFCHECK_FAIL iq4_nl: tool decode != libggml to_float")
    out["iq4_nl_rel_err"] = float(((vals - x.numpy()) ** 2).sum() / (x.numpy() ** 2).sum())

    qc, dc = ternary.grid_quant(x, 0, None, return_qd=True, table="r15")
    vc = (qc * dc[..., None]).reshape(rows, 128)
    q, d = ktq3_rows(x, return_qd=True)
    if not (torch.equal(q, qc) and torch.equal(d, dc) and torch.equal(ktq3_rows(x), vc)):
        raise SystemExit("NGQ_SELFCHECK_FAIL ktq3: the port != omk_qad.ternary.grid_quant r15 on the CPU")
    back = ktq3_codec.decode(ktq3_codec.pack(q.reshape(rows, 128).to(torch.int8).numpy(), d.numpy()), 128)
    if not np.array_equal(back, vc.numpy()):
        raise SystemExit("NGQ_SELFCHECK_FAIL ktq3: values do not round-trip through ktq3_codec pack/decode")
    if not np.array_equal(ktq3_codec.decode(ktq3_codec.quantize(x.numpy()), 128), vc.numpy()):
        raise SystemExit("NGQ_SELFCHECK_FAIL ktq3: ktq3_codec.quantize -> decode != the tool's values")
    out["ktq3_rel_err"] = float(((vc - x) ** 2).sum() / (x ** 2).sum())
    if device != "cpu":
        xg = x.to(device)
        t0 = time.time()
        qg, dg = ktq3_rows(xg, return_qd=True)
        torch.cuda.synchronize()
        dt = time.time() - t0
        qg, dg = qg.cpu(), dg.cpu()
        vg = (qg * dg[..., None]).reshape(rows, 128)
        back = ktq3_codec.decode(ktq3_codec.pack(qg.reshape(rows, 128).to(torch.int8).numpy(), dg.numpy()), 128)
        if not np.array_equal(back, vg.numpy()):
            raise SystemExit("NGQ_SELFCHECK_FAIL ktq3: GPU values do not round-trip through ktq3_codec")
        out["ktq3_gpu_values_equal_cpu"] = float((vg == vc).float().mean())
        out["ktq3_gpu_rel_err"] = float(((vg - x) ** 2).sum() / (x ** 2).sum())
        out["ktq3_gpu_table_minutes"] = round(160003086 * 128 / (x.numel() / dt) / 60, 2)
        if out["ktq3_gpu_values_equal_cpu"] < 0.999 or out["ktq3_gpu_rel_err"] > out["ktq3_rel_err"] * 1.001:
            raise SystemExit(f"NGQ_SELFCHECK_FAIL ktq3 on {device} departs from the CPU encoder: {out}")
    print("NGQ_SELFCHECK_OK", json.dumps(out), flush=True)
    return out


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="ngram_table_quant.py self-check of the iq4_nl / ktq3 formats")
    ap.add_argument("--selfcheck", action="store_true", required=True)
    ap.add_argument("--rows", type=int, default=65536)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--omk", default=None, help="the omk-model-optimizer tree (omk_qad) to check against")
    a = ap.parse_args()
    selfcheck(a.rows, a.device, a.omk)
