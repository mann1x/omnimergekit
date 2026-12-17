#!/usr/bin/env python3
"""CPU check of qwen4_expert_map.py on a miniature random-weight Qwen4 MoE (no checkpoint needed).

Builds the real architecture at toy sizes (a few layers of both attention kinds, 8 experts, the n-gram embedding, the
sparse attention indexer with a budget small enough to act, a toy vision tower) and checks what the map relies on:
the hook sees one router row per position, every position is counted top-k times per layer, a forward in chunks that
carry the cache routes exactly like one whole forward, and an image row goes through with its placeholder count.

  python tiny_model_check.py [--config /path/to/Qwen4-35B-A3B/config.json] [--image-processor MODEL_DIR]
"""
import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).parent))
import qwen4_expert_map as q  # noqa: E402

TOY_TEXT = {"hidden_size": 64, "head_dim": 64, "num_attention_heads": 2, "num_key_value_heads": 1,
            "num_hidden_layers": 4, "layer_types": ["linear_attention", "linear_attention", "linear_attention",
                                                    "full_attention"],
            "num_experts": 8, "num_experts_per_tok": 2, "moe_intermediate_size": 32,
            "shared_expert_intermediate_size": 32, "hc_lowrank": 16, "indexer_head_dim": 16, "indexer_budget": 64,
            "linear_key_head_dim": 16, "linear_num_key_heads": 2, "linear_num_value_heads": 4,
            "linear_value_head_dim": 16, "ngram_vocab_size_base": 4096, "split_ngram_parts": 2,
            "make_ngram_vocab_size_divisible_by": 16, "heads_per_ngram": 2, "ple_embed_dim": 64, "dtype": "float32",
            "rope_parameters": {"mrope_interleaved": True, "mrope_section": [3, 3, 2], "partial_rotary_factor": 0.25,
                                "rope_theta": 10000000, "rope_type": "default"}, "partial_rotary_factor": 0.25}
TOY_VISION = {"depth": 2, "hidden_size": 32, "num_heads": 2, "intermediate_size": 64, "out_hidden_size": 64,
              "num_position_embeddings": 64}


def razor_check(model, layers, n_exp: int, topk: int, g, first) -> bool:
    """--razor on the real layer: refill and leave-one-out equal the measured change of the LAYER output, per token.

    One layer's router is made unable to select one expert (refill: the next-ranked takes the slot) or the expert is
    dropped from the selection with the rest renormalized (leave-one-out); the layer's input is the same in both
    forwards, so the difference of its output (the 4 residual streams after the hyper-connection) is the quantity.
    """
    import torch.nn.functional as F  # noqa: N812

    cpu = torch.device("cpu")
    acc = q.Acc(len(layers), n_exp, cpu, razor=True)
    handles = []
    for li, layer in enumerate(layers):
        handles += [layer.mlp.experts.register_forward_hook(acc.hook(li)),
                    layer.mlp.gate.register_forward_hook(acc.gate_hook(li)),
                    layer.mlp_hyper_connection.register_forward_hook(acc.hc_hook(li))]
    ids = torch.randint(1000, 200000, (1, 200), generator=g)
    acc.cls = first.cls = torch.zeros(200, dtype=torch.long)  # `first`: the caller's accumulator, still hooked
    worst = {"refill": 0.0, "loo": 0.0, "untouched": 0.0}
    with torch.inference_mode():
        for li in (1, len(layers) - 1):  # a linear-attention layer and the full-attention one
            cap = []
            handles.append(layers[li].register_forward_hook(lambda _m, _a, o, cap=cap: cap.append(o)))
            acc.keep = li
            model.model(input_ids=ids)
            base, (idx, qv) = cap[-1][0].float(), acc.last
            gate = layers[li].mlp.gate
            for e in torch.unique(idx).tolist():
                tok, pos = (idx == e).nonzero(as_tuple=True)

                def refill(hidden_states, gate=gate, e=e):
                    hidden_states = hidden_states.reshape(-1, gate.hidden_dim)
                    logits = F.linear(hidden_states, gate.weight)
                    probs = F.softmax(logits.masked_fill(torch.arange(n_exp) == e, float("-inf")), dtype=torch.float, dim=-1)
                    top, ix = torch.topk(probs, gate.top_k, dim=-1)
                    return logits, (top / top.sum(dim=-1, keepdim=True)).to(logits.dtype), ix

                def loo(hidden_states, gate=gate, e=e):
                    hidden_states = hidden_states.reshape(-1, gate.hidden_dim)
                    logits = F.linear(hidden_states, gate.weight)
                    top, ix = torch.topk(F.softmax(logits, dtype=torch.float, dim=-1), gate.top_k, dim=-1)
                    top = (top / top.sum(dim=-1, keepdim=True)).masked_fill(ix == e, 0)
                    # the experts module skips index num_experts
                    return logits, (top / top.sum(dim=-1, keepdim=True)).to(logits.dtype), ix.masked_fill(ix == e, n_exp)

                for name, fwd, row in (("refill", refill, 2), ("loo", loo, 1)):
                    gate.forward = fwd
                    acc.enabled = first.enabled = False  # the leave-one-out router hands the experts a skip index
                    model.model(input_ids=ids)
                    acc.enabled = first.enabled = True
                    del gate.forward
                    moved = (cap[-1][0].float() - base).norm(dim=-1)
                    want = qv[row, tok, pos]
                    worst[name] = max(worst[name], float(((moved[tok] - want).abs() / want.clamp_min(1e-9)).max()))
                    rest = torch.ones(len(moved), dtype=torch.bool)
                    rest[tok] = False
                    worst["untouched"] = max(worst["untouched"], float(moved[rest].max()) if rest.any() else 0.0)
    for h in handles:
        h.remove()
    good = worst["refill"] < 1e-3 and worst["loo"] < 1e-3 and worst["untouched"] < 1e-5
    print("TINY_CHECK razor_scores_equal_measured_layer_change top-k", topk, "max relative error",
          {k: f"{v:.1e}" for k, v in worst.items()}, "OK" if good else "FAIL")
    return good


def main(argv=None) -> int:
    """Run the checks; exit 0 when all hold."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="/mnt/sdc/ml/models/Qwen4-35B-A3B/config.json")
    ap.add_argument("--image-processor", default="/mnt/sdc/ml/models/Qwen4-35B-A3B")
    a = ap.parse_args(argv)
    from transformers import AutoConfig, AutoModelForImageTextToText

    raw = json.loads(Path(a.config).read_text())
    raw["text_config"].update(TOY_TEXT)
    raw["vision_config"].update(TOY_VISION)
    cfg = AutoConfig.for_model(raw.pop("model_type"), **raw)
    torch.manual_seed(0)
    model = AutoModelForImageTextToText.from_config(cfg).eval()
    layers = model.model.language_model.layers
    tc, n_exp, topk = cfg.text_config, cfg.text_config.num_experts, cfg.text_config.num_experts_per_tok
    print("TINY_MODEL layers", len(layers), [type(x.mlp.experts).__name__ for x in layers[:1]], "params",
          sum(p.numel() for p in model.parameters()) // 1000, "k; indexer budget", tc.indexer_budget)
    ns = SimpleNamespace(image_token=cfg.image_token_id, merge_area=4, think_open=248068, think_close=248069,
                         call_open=248058, call_close=248059, end=248046)
    acc = q.Acc(len(layers), n_exp, torch.device("cpu"))
    for li, layer in enumerate(layers):
        layer.mlp.experts.register_forward_hook(acc.hook(li))
    g = torch.Generator().manual_seed(1)
    ok = True
    with torch.inference_mode():
        for name, n, img in (("text_600", 600, False), ("text_90", 90, False), ("image_300", 300, True)):
            ids = torch.randint(1000, 200000, (n,), generator=g).tolist()
            pix = None
            if img:
                from PIL import Image
                from transformers import AutoImageProcessor

                proc = AutoImageProcessor.from_pretrained(a.image_processor)
                im = Image.fromarray(torch.randint(0, 255, (96, 160, 3), generator=g, dtype=torch.uint8).numpy())
                pix = proc(images=[im], return_tensors="pt")
                k = int(pix["image_grid_thw"].prod(dim=1).sum()) // 4
                ids = ids[:20] + [cfg.image_token_id] * k + ids[20:]
            split = len(ids) - 40
            ids[split - 1] = ns.think_open
            ids[-1] = ns.end
            cls = q.classify(ids, [[split, len(ids)]], ns)
            res = {}
            for label, chunk in (("whole", len(ids)), ("chunk_64", 64), ("chunk_37", 37)):
                acc.zero()
                nll, cnt, _ = q.forward_seq(model, acc, ids, cls, pix, chunk, ns)
                res[label] = (acc.tc.clone(), float(nll.sum()) / max(1, int(cnt.sum())))
            total = int(res["whole"][0].sum())
            want = len(ids) * topk * len(layers)
            diffs = {k2: int((v[0] - res["whole"][0]).abs().sum()) // 2 for k2, v in res.items() if k2 != "whole"}
            per_cls = res["whole"][0].view(len(layers), q.C, n_exp).sum(dim=(0, 2)).tolist()
            good = total == want and all(d == 0 for d in diffs.values())
            ok &= good
            print("TINY_CHECK", name, "tokens", len(ids), "selections", total, "expected", want,
                  "moved selections vs whole", diffs, "nll", {k2: round(v[1], 4) for k2, v in res.items()},
                  "per class", dict(zip(q.CLASSES, per_cls, strict=True)), "OK" if good else "FAIL")
    ok &= razor_check(model, layers, n_exp, topk, g, acc)
    # A drop map applied as a router mask must be the pruned model: compare with a physically sliced copy.
    drop = {str(li): sorted(torch.randperm(n_exp, generator=g)[:2].tolist()) for li in range(len(layers))}
    raw2 = json.loads(Path(a.config).read_text())
    raw2["text_config"].update({**TOY_TEXT, "num_experts": n_exp - 2})
    raw2["vision_config"].update(TOY_VISION)
    small = AutoModelForImageTextToText.from_config(AutoConfig.for_model(raw2.pop("model_type"), **raw2)).eval()
    sd = model.state_dict()
    for name, v in list(sd.items()):
        parts = name.split(".")
        if ".mlp.gate." in name or ".mlp.experts." in name:
            li = parts[parts.index("layers") + 1]
            keep = [e for e in range(n_exp) if e not in drop[li]]
            if v.shape[0] == n_exp:
                sd[name] = v[keep]
    small.load_state_dict(sd)
    q.apply_drop_map(layers, drop, n_exp, torch.device("cpu"))
    acc.zero()
    with torch.inference_mode():
        ids = torch.randint(1000, 200000, (1, 300), generator=g)
        acc.cls = torch.zeros(300, dtype=torch.long)
        h_mask = model.model(input_ids=ids).last_hidden_state
        on_dropped = sum(int(acc.tc.view(len(layers), q.C, n_exp)[li][:, drop[str(li)]].sum())
                         for li in range(len(layers)))
        h_small = small.model(input_ids=ids).last_hidden_state
    err = float((h_mask - h_small).abs().max())
    good = on_dropped == 0 and err < 1e-4
    ok &= good
    print("TINY_CHECK drop_mask_equals_sliced_model", "selections on dropped experts", on_dropped,
          "max |hidden difference|", f"{err:.2e}", "OK" if good else "FAIL")
    print("TINY_RESULT", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
