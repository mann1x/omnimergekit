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
SPEC = SCHEME[+g=N][+had][+white][+refit=SEQS.jsonl[:POSITIONS]]
  SCHEME  tern   per-row ternary {-1,0,+1} x one scale per row, the exact least-squares optimum per row
          p5     five levels {-2..2} x one scale per row          q4 / q8   symmetric 4-bit / 8-bit, one scale per row
          zero   the table removed (upper bound)                  none      only the basis change (must be loss-free)
  g=N     one scale per N consecutive values of a row instead of per row (N divides the row width; default = the row)
"""
import json
import math
import time

SCHEMES = {"tern": (1, math.log2(3)), "p5": (2, math.log2(5)), "q4": (7, 4.0), "q8": (127, 8.0)}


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


def quantize_rows(x, scheme: str):
    """De-quantized rows of one chunk (float32 in, float32 out)."""
    import torch

    if scheme == "none":
        return x
    if scheme == "zero":
        return torch.zeros_like(x)
    if scheme == "tern":
        return ternary_rows(x)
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


def head_bases(key_w, value_w, heads: int, hd: int, groups: int, white: bool, had: bool):
    """Per head the stored basis A (row' = row @ A) and its inverse, both float64 on the projections' device."""
    import torch

    dev = key_w.device
    out = []
    hm = hadamard(hd).to(dev) if had else torch.eye(hd, dtype=torch.float64, device=dev)
    for h in range(heads):
        a = torch.eye(hd, dtype=torch.float64, device=dev)
        if white:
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
    had, white = "had" in opts, "white" in opts
    refit = next((o.split("=", 1)[1] for o in opts if o.startswith("refit=")), None)
    grp = next((int(o.split("=", 1)[1]) for o in opts if o.startswith("g=")), 0)
    unknown = [o for o in opts if o not in ("had", "white") and not o.startswith(("refit=", "g="))]
    if unknown:
        raise SystemExit(f"QPATCH_ABORT unknown options {unknown}")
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
        bases = head_bases(kw, vw, heads, hd, groups, white, had)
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
                    q = quantize_rows(x.reshape(-1, grp), scheme).reshape(x.shape)
                else:
                    q = quantize_rows(x, scheme)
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
              "refit": fit, "seconds": round(time.time() - t0)}
        info["layers"].append(li)
        print("QPATCH_NGRAM", json.dumps(li), flush=True)
        del ids, y
        torch.cuda.empty_cache()
    return info
