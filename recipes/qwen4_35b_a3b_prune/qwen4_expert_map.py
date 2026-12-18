#!/usr/bin/env python3
"""Expert routing map of a Qwen4 MoE model from exact token sequences (the on-policy corpus).

Input is TOKEN IDS, never text: the sequences the serving stack fed and produced (``seqs.<part>.jsonl`` from
``omk_qad.ids_corpus`` / ``omk_qad.ids_trajectory``), so the map is taken in the regime the model is served in.
Every sequence is forwarded whole (in chunks that carry the cache: n-gram context, linear-attention state,
compressed keys), a hook on each layer's ``mlp.experts`` reads the router's top-k choice per position, and the
counts are kept per (part|category, layer, token class, expert).

Token class of a position = class of the token AT that position:
  ctx       prompt / history / tool results (anything the model did not write in this request)
  image     an image placeholder in the prompt
  thinking  generated, inside <think> .. </think>
  answer    generated, outside thinking and outside a tool call
  tool      generated, <tool_call> .. </tool_call>
  end       the generated end-of-turn token

Rows:  {id, part, category, prompt_ids, gen_ids}            one request (replay parts)
       {id, part, category, ids, spans: [[start, end], ..]}  one trajectory (agentic runs), spans = generated turns

  python qwen4_expert_map.py --model DIR --part p1_train=seqs.p1_train.jsonl \
      --part pimg_train=seqs.pimg_train.jsonl=prompts.image.train.jsonl --out DIR [--shard 0/2] [--probe 12]
  python qwen4_expert_map.py --merge DIR_A DIR_B --out DIR

``--razor`` (bm-932) adds ``rz`` [key, layer, 8, class x expert]: per selected (token, expert) the scores of RAZOR
(arXiv 2609.30465) and REAP, summed and summed squared (``RAZOR`` names the 4 quantities; mean = sum / tc, RMS =
sqrt(sumsq / tc)), in units of the change of the LAYER output (see :func:`razor_quantities`).

Writes ``map.npz`` (tc, ws [key, layer, class, expert]; positions, nll per key and class) and ``map.json`` (keys,
classes, per-key sequences, failures, arguments). Resumable: ``state.json`` holds the finished ids; create
``<out>/drain`` to stop after the current sequence. A sequence that fails (e.g. out of memory) is listed, never
dropped silently; the exit code is 3 when any failed.
"""
import argparse
import hashlib
import base64
import io
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

CLASSES = ["ctx", "image", "thinking", "answer", "tool", "end"]
C = len(CLASSES)
RAZOR = ["rcs", "loo", "refill", "reap"]  # rz rows: these 4 summed, then the same 4 squared and summed


def razor_quantities(mod, h, idx, wt, out, probs, hcn):
    """RAZOR scores of every selected (token, expert) pair of one layer: a tensor [4, n, k] in ``RAZOR`` order.

    ``mod`` the experts module, ``h`` [n, D] its input, ``idx`` / ``wt`` [n, k] the router's choice and normalized
    weights, ``out`` [n, D] its output = the consensus c = sum_i w_i f_i, ``probs`` [n, E] the router's softmax
    (before the top-k renormalization), ``hcn`` [n] the hyper-connection factor.

      rcs     w_i |f_i - c|                                     weighted consensus residual
      loo     w_i |f_i - c| / (1 - w_i)                          output change when i is deleted, the other k-1 renormalized
      refill  |w_i (f_i - c) - w_r (f_r - c)| / (1 - w_i + w_r)  output change when i is deleted and the next-ranked
              expert r takes its slot (w_r = p_r / sum of the selected p; with a router mask r is a kept expert)
      reap    w_i |f_i|                                          REAP's quantity, from the same pass

    The MoE output m reaches the 4 residual streams as m x injection_weights (one scalar per stream and token), so a
    change dm of it changes the layer output by |dm| * |injection_weights|: ``hcn`` is that norm, and every quantity
    is multiplied by it. f is recomputed per expert exactly as the module computes it (the module returns the mix).
    """
    import torch
    import torch.nn.functional as F  # noqa: N812

    n, k = idx.shape
    c = out.float()
    p9, i9 = probs.scatter(1, idx, -1.0).max(dim=1)
    w9 = (p9.clamp_min(0) / probs.gather(1, idx).sum(dim=1)).float()
    slots = torch.cat([idx, i9[:, None]], dim=1)
    f = torch.zeros(n, k + 1, c.shape[-1], dtype=torch.float32, device=c.device)
    for e in torch.unique(slots).tolist():
        tok, pos = (slots == e).nonzero(as_tuple=True)
        gate, up = F.linear(h[tok], mod.gate_up_proj[e]).chunk(2, dim=-1)
        f[tok, pos] = F.linear(mod.act_fn(gate) * up, mod.down_proj[e]).float()
    w = wt.float()
    r = f[:, :k] - c[:, None]
    r9 = (w9[:, None] * (f[:, k] - c))[:, None]
    rcs = w * r.norm(dim=-1)
    loo = rcs / (1 - w).clamp_min(1e-6)
    refill = (w[..., None] * r - r9).norm(dim=-1) / (1 - w + w9[:, None]).clamp_min(1e-6)
    reap = w * f[:, :k].norm(dim=-1)
    return torch.stack([rcs, loo, refill, reap]) * hcn[None, :, None]


def classify(ids: list[int], spans: list[list[int]], a) -> list[int]:
    """Class index of every position (see the module docstring)."""
    cls = [1 if t == a.image_token else 0 for t in ids]
    for s, e in spans:
        state = 2 if s > 0 and ids[s - 1] == a.think_open else 3
        for p in range(s, e):
            t = ids[p]
            if t == a.end:
                cls[p] = 5
            elif t == a.think_open:
                state, cls[p] = 2, 2
            elif t == a.think_close:
                cls[p], state = 2, 3
            elif t == a.call_open:
                state, cls[p] = 4, 4
            elif t == a.call_close:
                cls[p], state = 4, 3
            else:
                cls[p] = state
    return cls


def row_ids(r: dict) -> tuple[list[int], list[list[int]]]:
    """(ids, generated spans) of a row in either format."""
    if "ids" in r:
        return r["ids"], r["spans"]
    p, g = r["prompt_ids"], r["gen_ids"]
    return p + g, [[len(p), len(p) + len(g)]]


def index_parts(parts: list[str]) -> list[dict]:
    """One entry per row: part, key, id, token count, file and byte offset (rows are read again when forwarded)."""
    out = []
    for spec in parts:
        name, path, *rest = spec.split("=")
        with open(path, "rb") as f:
            while True:
                off = f.tell()
                ln = f.readline()
                if not ln:
                    break
                if not ln.strip():
                    continue
                r = json.loads(ln)
                ids, _ = row_ids(r)
                out.append({"part": name, "key": f"{name}|{r.get('category') or 'all'}", "id": f"{name}/{r['id']}",
                            "rid": r["id"], "n": len(ids), "file": path, "off": off,
                            "prompts": rest[0] if rest else None})
    return out


def load_row(e: dict) -> dict:
    """The row of an index entry."""
    with open(e["file"], "rb") as f:
        f.seek(e["off"])
        return json.loads(f.readline())


class Images:
    """Images of the image parts, by prompt row id (data URIs in the prompt file), preprocessed like the server."""

    def __init__(self, model_dir: str):
        """Load the model's image processor."""
        from transformers import AutoImageProcessor

        self.proc = AutoImageProcessor.from_pretrained(model_dir)
        self.offsets: dict[str, dict] = {}

    def _index(self, prompts: str) -> dict:
        if prompts not in self.offsets:
            idx = {}
            with open(prompts, "rb") as f:
                while True:
                    off = f.tell()
                    ln = f.readline()
                    if not ln:
                        break
                    head = ln[:400].decode("utf-8", "replace")
                    k = head.find('"id"')
                    if k >= 0:
                        idx[json.loads("{" + head[k:].split(",")[0] + "}")["id"]] = off
            self.offsets[prompts] = idx
        return self.offsets[prompts]

    def get(self, prompts: str, rid) -> dict:
        """pixel_values + image_grid_thw of the images of one prompt row, in message order."""
        from PIL import Image

        with open(prompts, "rb") as f:
            f.seek(self._index(prompts)[rid])
            row = json.loads(f.readline())
        imgs = []
        for m in row["body"]["messages"]:
            if isinstance(m.get("content"), list):
                for part in m["content"]:
                    if part.get("type") == "image_url":
                        url = part["image_url"]["url"]
                        imgs.append(Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))).convert("RGB"))
        return self.proc(images=imgs, return_tensors="pt")


class Acc:
    """Per-sequence hook accumulators, on the model's device."""

    def __init__(self, n_layers: int, n_experts: int, dev, razor: bool = False):
        """Allocate the per-sequence counters (``razor``: also the RAZOR sums, fed by gate_hook and hc_hook)."""
        import torch

        self.E, self.dev = n_experts, dev
        self.tc = torch.zeros(n_layers, C * n_experts, dtype=torch.int64, device=dev)
        self.ws = torch.zeros(n_layers, C * n_experts, dtype=torch.float64, device=dev)
        self.rz = (torch.zeros(n_layers, 2 * len(RAZOR), C * n_experts, dtype=torch.float64, device=dev)
                   if razor else None)
        self.probs: dict = {}  # layer -> router softmax [n, E] of the forward in flight
        self.hcn: dict = {}  # layer -> |injection weights| [n] of the forward in flight
        self.keep = None  # a layer index: its last (idx, quantities [4, n, k]) stay in self.last (checks only)
        self.enabled = True  # False: the hooks do nothing (tiny_model_check's forwards with an edited router)
        self.last = None
        self.cls = None

    def gate_hook(self, li: int):
        """Forward hook of layer ``li``'s router: output = (logits [n, E], top-k weights, top-k ids)."""
        import torch

        def fn(_mod, _args, out):
            if self.enabled:
                self.probs[li] = torch.nn.functional.softmax(out[0], dtype=torch.float, dim=-1)

        return fn

    def hc_hook(self, li: int):
        """Forward hook of layer ``li``'s ``mlp_hyper_connection``: output[2] = injection weights [.., streams]."""
        def fn(_mod, _args, out):
            if self.enabled:
                self.hcn[li] = out[2].float().reshape(-1, out[2].shape[-1]).norm(dim=-1)

        return fn

    def hook(self, li: int):
        """Forward hook of layer ``li``'s experts module: args = (hidden [n, D], top-k ids [n, k], weights [n, k])."""
        import torch

        def fn(_mod, args, _out):
            if not self.enabled:
                return
            idx, wt = args[1], args[2]
            if idx.shape[0] != self.cls.shape[0]:
                raise RuntimeError(f"layer {li}: router rows {idx.shape[0]} != positions {self.cls.shape[0]}")
            flat = (self.cls.to(idx.device)[:, None] * self.E + idx).reshape(-1)
            n = C * self.E
            self.tc[li] += torch.bincount(flat, minlength=n).to(self.dev)
            self.ws[li] += torch.bincount(flat, weights=wt.reshape(-1).double(), minlength=n).to(self.dev)
            if self.rz is not None:
                qv = razor_quantities(_mod, args[0], idx, wt, _out, self.probs.pop(li), self.hcn.pop(li).to(idx.device))
                qd = qv.reshape(len(RAZOR), -1).double()
                self.rz[li].index_add_(1, flat.to(self.dev), torch.cat([qd, qd * qd]).to(self.dev))
                if self.keep == li:
                    self.last = (idx.clone(), qv.clone())

        return fn

    def zero(self):
        """Reset for the next sequence."""
        self.tc.zero_()
        self.ws.zero_()
        if self.rz is not None:
            self.rz.zero_()


def forward_seq(model, acc: Acc, ids: list[int], cls: list[int], img, chunk: int, a):
    """Forward one sequence in chunks; returns (nll_sum[C], nll_n[C], top1[C]) of the generated tokens (by class)."""
    import torch

    dev = acc.dev
    t_ids = torch.tensor(ids, dtype=torch.long, device=dev)
    t_cls = torch.tensor(cls, dtype=torch.long, device=dev)
    n = len(ids)
    first = chunk
    if img is not None:
        pos = (t_ids == a.image_token).nonzero()
        want = int(img["image_grid_thw"].prod(dim=1).sum()) // a.merge_area
        if len(pos) != want:
            raise RuntimeError(f"image tokens in the sequence {len(pos)} != features of the processor {want}")
        first = max(chunk, int(pos[-1]) + 1)
    nll = torch.zeros(C, dtype=torch.float64, device=dev)
    cnt = torch.zeros(C, dtype=torch.int64, device=dev)
    top = torch.zeros(C, dtype=torch.int64, device=dev)
    cache, s = None, 0
    while s < n:
        e = min(n, s + (first if s == 0 else chunk))
        acc.cls = t_cls[s:e]
        kw = {}
        if s == 0 and img is not None:
            kw = {"pixel_values": img["pixel_values"].to(dev, model.dtype),
                  "image_grid_thw": img["image_grid_thw"].to(dev),
                  "mm_token_type_ids": (t_ids[s:e] == a.image_token).int()[None]}
        out = model.model(input_ids=t_ids[s:e][None], cache=cache, use_cache=True, **kw)
        cache = out.cache
        h = out.last_hidden_state[0]
        tgt_pos = torch.arange(s + 1, min(e + 1, n), device=dev)
        sel = t_cls[tgt_pos] >= 2
        if sel.any():
            tp = tgt_pos[sel]
            for k in range(0, len(tp), 1024):
                q = tp[k:k + 1024]
                logits = model.lm_head(h[q - 1 - s].to(model.lm_head.weight.device)).float()
                tg = t_ids[q].to(logits.device)
                loss = torch.nn.functional.cross_entropy(logits, tg, reduction="none").double().to(dev)
                c = t_cls[q]
                nll.index_add_(0, c, loss)
                cnt.index_add_(0, c, torch.ones_like(c))
                top.index_add_(0, c, (logits.argmax(-1) == tg).long().to(dev))
                del logits
        del out, h
        s = e
    del cache
    return nll, cnt, top


def apply_drop_map(layers, drop: dict, n_exp: int, dev) -> list[int]:
    """Make the router unable to select the experts a drop map removes; returns the dropped count per layer.

    This is the pruned model without building it: with the dropped logits at -inf the softmax runs over the kept
    experts only, exactly as it does once their router rows and expert slices are gone (tiny_model_check.py compares
    the masked model with a physically sliced one). The MTP head is not part of this forward.
    """
    import torch
    import torch.nn.functional as F  # noqa: N812

    counts = []
    for li, layer in enumerate(layers):
        ids = sorted({int(x) for x in drop[str(li)]})
        mask = torch.zeros(n_exp, dtype=torch.bool, device=dev)
        mask[ids] = True
        gate = layer.mlp.gate

        def fwd(hidden_states, gate=gate, mask=mask):
            hidden_states = hidden_states.reshape(-1, gate.hidden_dim)
            logits = F.linear(hidden_states, gate.weight).masked_fill(mask, float("-inf"))
            probs = F.softmax(logits, dtype=torch.float, dim=-1)
            top, idx = torch.topk(probs, gate.top_k, dim=-1)
            if gate.norm_topk_prob:
                top = top / top.sum(dim=-1, keepdim=True)
            return logits, top.to(logits.dtype), idx

        gate.forward = fwd
        counts.append(len(ids))
    return counts


def load_checkpoint(out: Path, state: dict):
    """The npz of the last complete checkpoint: map.npz, or map.prev.npz when a save was cut between its renames."""
    for name in ("map.npz", "map.prev.npz"):
        f = out / name
        if f.is_file():
            z = np.load(f)
            if int(z["serial"]) == state["serial"]:
                if name != "map.npz":
                    print("QMAP_NOTE resuming from map.prev.npz (the last save was interrupted)", flush=True)
                return z
    return None


def load_model(a):
    """The model on one GPU with the n-gram table left in host RAM; returns (model, layers, device)."""
    import torch
    from transformers import AutoModelForImageTextToText

    t0 = time.time()
    # Everything on the one GPU except the n-gram table (~38 GiB in bf16), which stays in host RAM: the model's
    # forward moves the ids to the table's device and the rows back. Loaded on the CPU and moved by hand: an
    # automatic device map puts the table on the GPU when it fits (and offloads the last layers instead), and a
    # hand-written map with the table nested under a GPU entry is undone by the dispatch hook of the parent.
    model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16)
    tables = [m for n, m in model.named_modules() if n.endswith("ngram_embedding")]
    held = [m._parameters["weight"] for m in tables]
    for m in tables:
        m._parameters["weight"] = None
    model.to(torch.device(a.device))
    for m, w in zip(tables, held, strict=True):
        m._parameters["weight"] = w
    model.eval()
    where: dict[str, list] = {}
    for name, p in model.named_parameters():
        w = where.setdefault(str(p.device), [0, name])
        w[0] += p.numel() * p.element_size()
    import importlib.util

    print("QMAP_KERNELS", {k: importlib.util.find_spec(k) is not None for k in ("fla", "causal_conv1d")}, flush=True)
    print("QMAP_LOAD", f"{time.time() - t0:.0f}s",
          {k: f"{v[0] / 2**30:.1f}GiB (e.g. {v[1]})" for k, v in where.items()}, flush=True)
    off_gpu = [n for n, p in model.named_parameters()
               if p.device != torch.device(a.device) and "ngram_embedding" not in n]
    if off_gpu:
        raise SystemExit(f"QMAP_ABORT {len(off_gpu)} parameters besides the n-gram table are not on the GPU, e.g. "
                         f"{off_gpu[:3]}")
    layers = model.model.language_model.layers
    return model, layers, next(layers[0].mlp.experts.parameters()).device


def save(out: Path, keys: list[str], arrs: dict, state: dict, a, final: bool):
    """Write map.npz + state.json (+ map.json when final), each by rename.

    The previous map.npz is kept as map.prev.npz until the new state.json is in place, so a kill at any point leaves
    one npz whose serial matches state.json (see :func:`load_checkpoint`).
    """
    state["serial"] += 1
    tmp = out / "map.tmp.npz"
    np.savez_compressed(tmp, serial=np.int64(state["serial"]), **{k: v.cpu().numpy() for k, v in arrs.items()})
    if (out / "map.npz").exists():
        os.replace(out / "map.npz", out / "map.prev.npz")
    os.replace(tmp, out / "map.npz")
    (out / "state.tmp").write_text(json.dumps(state))
    os.replace(out / "state.tmp", out / "state.json")
    if final:
        meta = {"keys": keys, "classes": CLASSES, "per_key": state["per_key"], "failed": state["failed"],
                "cut": state.get("cut", {}), "drop_map": state.get("drop_map"), "patch": state.get("patch"),
                "razor": RAZOR if "rz" in arrs else None,
                "done": len(state["done"]), "args": {k: v for k, v in vars(a).items()}, "serial": state["serial"]}
        (out / "map.json").write_text(json.dumps(meta, indent=1))


def merge(a) -> int:
    """Sum shard maps (same keys order not required)."""
    metas = [json.loads((Path(d) / "map.json").read_text()) for d in a.merge]
    keys = sorted({k for m in metas for k in m["keys"]})
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tot: dict[str, np.ndarray] = {}
    per_key, failed, done, cut = {}, [], 0, {}
    for d, m in zip(a.merge, metas, strict=True):
        cut.update(m.get("cut", {}))
        z = np.load(Path(d) / "map.npz")
        ix = [keys.index(k) for k in m["keys"]]
        for name in z.files:
            if name == "serial":
                continue
            v = z[name]
            t = tot.setdefault(name, np.zeros((len(keys), *v.shape[1:]), dtype=v.dtype))
            t[ix] += v
        for k, pk in m["per_key"].items():
            cur = per_key.setdefault(k, {"seqs": 0, "tokens": 0})
            cur["seqs"] += pk["seqs"]
            cur["tokens"] += pk["tokens"]
        failed += m["failed"]
        done += m["done"]
    np.savez_compressed(out / "map.npz", serial=np.int64(0), **tot)
    (out / "map.json").write_text(json.dumps({"keys": keys, "classes": CLASSES, "per_key": per_key, "failed": failed,
                                              "cut": cut, "done": done, "merged_from": a.merge, "args": vars(a),
                                              "razor": next((m["razor"] for m in metas if m.get("razor")), None)},
                                             indent=1))
    print("QMAP_MERGED", len(keys), "keys", done, "sequences", len(failed), "failed")
    return 0


def main(argv=None) -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model")
    ap.add_argument("--part", action="append", default=[], metavar="NAME=SEQS[=PROMPTS]")
    ap.add_argument("--out", required=True)
    ap.add_argument("--merge", nargs="+")
    ap.add_argument("--chunk", type=int, default=4096)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-seq-tokens", type=int, default=0, help="0 = no cap; longer sequences are listed as failed")
    ap.add_argument("--probe", type=int, default=0, help="forward N sequences spread over the lengths, write nothing")
    ap.add_argument("--probe-full-max", type=int, default=6000)
    ap.add_argument("--probe-tag", default="a", help="names the routing counts a probe saves (to diff two setups)")
    ap.add_argument("--checkpoint-every", type=int, default=50)
    ap.add_argument("--device", default="cuda:0", help="cuda:0 (default) or cpu (the tiny CPU tests)")
    ap.add_argument("--drain-after", type=int, default=0, help=argparse.SUPPRESS)  # tests: drain after N this run
    ap.add_argument("--image-token", type=int, default=248056)
    ap.add_argument("--merge-area", type=int, default=4)
    ap.add_argument("--think-open", type=int, default=248068)
    ap.add_argument("--think-close", type=int, default=248069)
    ap.add_argument("--call-open", type=int, default=248058)
    ap.add_argument("--call-close", type=int, default=248059)
    ap.add_argument("--end", type=int, default=248046)
    ap.add_argument("--drop-map", help="evaluate a PRUNED model: mask the experts this drop map removes (routing, "
                                       "NLL and top-1 are then those of the pruned model)")
    ap.add_argument("--razor", action="store_true", help="also accumulate the RAZOR / REAP scores per selected "
                    "(token, expert) (rz in map.npz; the experts are computed a second time, one more per token)")
    ap.add_argument("--cuts", help="JSON {sequence id: generated tokens to keep} for turns that end in a degenerate "
                                   "loop (replay rows only); the loop itself is not forwarded")
    ap.add_argument("--patch", metavar="FILE.py::SPEC",
                    help="after loading (and after --drop-map), call apply(model, SPEC) of this file: a change of "
                         "the weights to measure (e.g. ngram_table_quant.py::tern+had); recorded in the run's state")
    ap.add_argument("--extra-path", action="append", default=[],
                    help="directory put first on sys.path before the model code is imported (optional kernels, "
                         "e.g. flash-linear-attention, kept outside the serving environment)")
    a = ap.parse_args(argv)
    if a.merge:
        return merge(a)
    for extra in a.extra_path:
        sys.path.insert(0, extra)
    import torch

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    idx = index_parts(a.part)
    cuts = json.loads(Path(a.cuts).read_text()) if a.cuts else {}
    unknown = sorted(set(cuts) - {e["id"] for e in idx})
    if unknown and not a.probe:
        print("QMAP_NOTE cuts for sequences not in these parts:", unknown, flush=True)
    idx.sort(key=lambda e: (-e["n"], e["id"]))
    si, sn = (int(x) for x in a.shard.split("/"))
    keys = sorted({e["key"] for e in idx})
    todo = [e for k, e in enumerate(idx) if k % sn == si]
    if a.limit:
        todo = todo[:a.limit]
    if a.probe:
        step = max(1, len(todo) // a.probe)
        todo = todo[::step][:a.probe]
    print("QMAP_START", len(idx), "sequences", sum(e["n"] for e in idx), "tokens;", "this shard", len(todo),
          sum(e["n"] for e in todo), "tokens;", len(keys), "keys", flush=True)

    model, layers, dev = load_model(a)
    cfg = model.config.text_config
    n_layers, n_exp, topk = len(layers), cfg.num_experts, cfg.num_experts_per_tok
    acc = Acc(n_layers, n_exp, dev, a.razor)
    for li, layer in enumerate(layers):
        layer.mlp.experts.register_forward_hook(acc.hook(li))
        if a.razor:  # the router's full softmax and the hyper-connection's injection weights of the same forward
            layer.mlp.gate.register_forward_hook(acc.gate_hook(li))
            layer.mlp_hyper_connection.register_forward_hook(acc.hc_hook(li))
    drop_info = None
    if a.drop_map:
        raw = Path(a.drop_map).read_bytes()
        counts = apply_drop_map(layers, json.loads(raw), n_exp, dev)
        drop_info = {"path": a.drop_map, "sha256": hashlib.sha256(raw).hexdigest(), "dropped_min": min(counts),
                     "dropped_max": max(counts)}
        print("QMAP_DROP", drop_info, flush=True)
    patch_info = None
    if a.patch:
        import importlib.util

        pfile, _, pspec = a.patch.partition("::")
        sp = importlib.util.spec_from_file_location("qmap_patch", pfile)
        mod = importlib.util.module_from_spec(sp)
        sp.loader.exec_module(mod)
        with torch.no_grad():
            patch_info = mod.apply(model, pspec)
        patch_info["file"] = pfile
        patch_info["file_sha256"] = hashlib.sha256(Path(pfile).read_bytes()).hexdigest()
        print("QMAP_PATCH", json.dumps(patch_info)[:1500], flush=True)
    images = Images(a.model) if any(e["prompts"] for e in todo) else None

    arrs = {"tc": torch.zeros(len(keys), n_layers, C * n_exp, dtype=torch.int64, device=dev),
            "ws": torch.zeros(len(keys), n_layers, C * n_exp, dtype=torch.float64, device=dev),
            "pos": torch.zeros(len(keys), C, dtype=torch.int64, device=dev),
            "nll": torch.zeros(len(keys), C, dtype=torch.float64, device=dev),
            "nll_n": torch.zeros(len(keys), C, dtype=torch.int64, device=dev),
            "top1": torch.zeros(len(keys), C, dtype=torch.int64, device=dev)}
    if a.razor:
        arrs["rz"] = torch.zeros(len(keys), n_layers, 2 * len(RAZOR), C * n_exp, dtype=torch.float64, device=dev)
    state = {"serial": 0, "done": [], "failed": [], "per_key": {}, "keys": keys}
    if not a.probe and (out / "state.json").is_file():
        state = json.loads((out / "state.json").read_text())
        z = load_checkpoint(out, state)
        if z is None or state["keys"] != keys:
            raise SystemExit("QMAP_ABORT map.npz and state.json disagree (or the parts changed): start a new --out")
        if ("rz" in z.files) != a.razor:
            raise SystemExit("QMAP_ABORT this run dir was started with" + ("out" if a.razor else "") + " --razor")
        for k in arrs:
            arrs[k] += torch.from_numpy(z[k]).to(dev)
        print("QMAP_RESUME", len(state["done"]), "done", len(state["failed"]), "failed", flush=True)
    if state["done"] and (state.get("drop_map") or {}).get("sha256") != (drop_info or {}).get("sha256"):
        raise SystemExit("QMAP_ABORT this run dir was started with a different drop map (or none)")
    state["drop_map"] = drop_info
    if state["done"] and (state.get("patch") or {}).get("spec") != (patch_info or {}).get("spec"):
        raise SystemExit("QMAP_ABORT this run dir was started with a different --patch (or none)")
    state["patch"] = patch_info
    done = set(state["done"]) | {f["id"] for f in state["failed"]}
    t_run, tok_run, since = time.time(), 0, 0
    import signal

    def _term(_sig, _frm):  # SIGTERM = drain: stop at the next sequence boundary with everything saved
        (out / "drain").touch()
        print("QMAP_SIGTERM drain requested", flush=True)

    signal.signal(signal.SIGTERM, _term)
    run_done = 0
    probe_tc: dict[str, np.ndarray] = {}
    tok_todo = sum(e["n"] for e in todo if e["id"] not in done)
    with torch.inference_mode():
        for e in todo:
            if e["id"] in done:
                continue
            if a.drain_after and run_done >= a.drain_after:
                (out / "drain").touch()
            if (out / "drain").exists():
                save(out, keys, arrs, state, a, False)
                print("QMAP_DRAINED", len(state["done"]), "done", flush=True)
                return 0
            if a.max_seq_tokens and e["n"] > a.max_seq_tokens:
                state["failed"].append({"id": e["id"], "n": e["n"], "why": "over --max-seq-tokens"})
                continue
            r = load_row(e)
            ids, spans = row_ids(r)
            if e["id"] in cuts:
                # a turn that ends in a degenerate loop: forward it only up to the loop
                keep = len(r["prompt_ids"]) + int(cuts[e["id"]])
                ids, spans = ids[:keep], [[len(r["prompt_ids"]), keep]]
                state.setdefault("cut", {})[e["id"]] = {"kept_tokens": keep, "of": e["n"]}
                e = {**e, "n": keep}
            cls = classify(ids, spans, a)
            img = images.get(e["prompts"], e["rid"]) if e["prompts"] and a.image_token in ids else None
            t0 = time.time()
            if dev.type == "cuda":
                torch.cuda.reset_peak_memory_stats(dev)
            acc.zero()
            try:
                nll, cnt, top = forward_seq(model, acc, ids, cls, img, a.chunk, a)
            except (torch.OutOfMemoryError, RuntimeError) as ex:
                state["failed"].append({"id": e["id"], "n": e["n"], "why": f"{type(ex).__name__}: {str(ex)[:300]}"})
                print("QMAP_SEQ_FAIL", e["id"], e["n"], state["failed"][-1]["why"][:200], flush=True)
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
                continue
            total = int(acc.tc.sum())
            if total != e["n"] * topk * n_layers:
                raise SystemExit(f"QMAP_ABORT {e['id']}: {total} selections != {e['n']} x {topk} x {n_layers}")
            dt = time.time() - t0
            if a.probe:
                g = int(cnt.sum())
                line = {"id": e["id"], "tokens": e["n"], "gen": g, "s": round(dt, 1), "tok_s": round(e["n"] / dt),
                        "peak_gib": round(torch.cuda.max_memory_allocated(dev) / 2**30, 1),
                        "gen_nll": round(float(nll.sum()) / max(1, g), 3), "top1": round(int(top.sum()) / max(1, g), 3)}
                ref_main = acc.tc.clone()
                if e["n"] <= a.probe_full_max:
                    # one whole forward vs small chunks: selections that moved (counts), gate weight that moved,
                    # and the generated-token NLL of each -- bf16 rounding differs with the chunking, so near-tied
                    # experts at the top-k boundary can swap; the weight share says how much routing that is
                    acc.zero()
                    n_f, c_f, _ = forward_seq(model, acc, ids, cls, img, e["n"], a)
                    ref, ref_w = acc.tc.clone(), acc.ws.clone()
                    acc.zero()
                    n_c, c_c, _ = forward_seq(model, acc, ids, cls, img, max(256, e["n"] // 5), a)
                    line["chunked_vs_full_diff"] = round(float((acc.tc - ref).abs().sum()) / (2 * total), 6)
                    line["chunked_vs_full_wdiff"] = round(float((acc.ws - ref_w).abs().sum()) / (2 * float(ref_w.sum())), 6)
                    line["nll_full"] = round(float(n_f.sum()) / max(1, int(c_f.sum())), 4)
                    line["nll_chunked"] = round(float(n_c.sum()) / max(1, int(c_c.sum())), 4)
                print("QMAP_PROBE", json.dumps(line), flush=True)
                probe_tc[e["id"]] = ref_main.cpu().numpy()
                continue
            k = keys.index(e["key"])
            arrs["tc"][k] += acc.tc
            arrs["ws"][k] += acc.ws
            if a.razor:
                arrs["rz"][k] += acc.rz
            arrs["pos"][k] += torch.bincount(torch.tensor(cls, device=dev), minlength=C)
            arrs["nll"][k] += nll
            arrs["nll_n"][k] += cnt
            arrs["top1"][k] += top
            state["done"].append(e["id"])
            run_done += 1
            pk = state["per_key"].setdefault(e["key"], {"seqs": 0, "tokens": 0})
            pk["seqs"] += 1
            pk["tokens"] += e["n"]
            tok_run += e["n"]
            since += 1
            if since >= a.checkpoint_every:
                save(out, keys, arrs, state, a, False)
                since = 0
                rate = tok_run / (time.time() - t_run)
                left = tok_todo - tok_run
                print("QMAP_PROGRESS", len(state["done"]), "/", len(todo), f"{rate:.0f} tok/s",
                      f"left {left / max(1, rate) / 3600:.2f} h", "failed", len(state["failed"]), flush=True)
    if a.probe:
        np.savez_compressed(out / f"probe_tc.{a.probe_tag}.npz", **probe_tc)
        print("QMAP_PROBE_DONE", out / f"probe_tc.{a.probe_tag}.npz", flush=True)
        return 0
    save(out, keys, arrs, state, a, True)
    print("QMAP_DONE", len(state["done"]), "sequences", tok_run, "tokens this run", len(state["failed"]), "failed",
          flush=True)
    return 3 if state["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
