"""CPU tests of qwen4_expert_map: token classes, row formats, the part index, the shard merge."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import qwen4_expert_map as q  # noqa: E402

A = SimpleNamespace(image_token=56, think_open=68, think_close=69, call_open=58, call_close=59, end=46)


def test_classify_one_request():
    """A prompt ending on <think>: thinking, answer, a tool call, the end token; an image placeholder is its own class."""
    prompt, gen = [1, 56, 56, 2, 68], [7, 7, 69, 8, 58, 9, 59, 46]
    ids, spans = q.row_ids({"prompt_ids": prompt, "gen_ids": gen})
    cls = [q.CLASSES[c] for c in q.classify(ids, spans, A)]
    assert cls == ["ctx", "image", "image", "ctx", "ctx",
                   "thinking", "thinking", "thinking", "answer", "tool", "tool", "tool", "end"]


def test_classify_trajectory_and_empty_thinking():
    """Two generated turns in one trajectory; the second starts outside thinking; history between them is context."""
    ids = [1, 68, 69, 5, 46, 2, 3, 6, 46]
    cls = [q.CLASSES[c] for c in q.classify(ids, [[2, 5], [7, 9]], A)]
    assert cls == ["ctx", "ctx", "thinking", "answer", "end", "ctx", "ctx", "answer", "end"]


def test_index_and_merge(tmp_path):
    """The index reads both row formats; a merge sums shards whose keys differ."""
    f = tmp_path / "seqs.a.jsonl"
    f.write_text(json.dumps({"id": "r1", "category": "x", "prompt_ids": [1, 2], "gen_ids": [3]}) + "\n"
                 + json.dumps({"id": "r2", "category": "y", "ids": [1, 2, 3, 4], "spans": [[2, 4]]}) + "\n")
    idx = q.index_parts([f"a={f}"])
    assert [(e["key"], e["n"]) for e in idx] == [("a|x", 3), ("a|y", 4)]
    assert q.row_ids(q.load_row(idx[1]))[1] == [[2, 4]]
    for name, keys, val in (("s0", ["a|x"], 1), ("s1", ["a|x", "a|y"], 2)):
        d = tmp_path / name
        d.mkdir()
        np.savez(d / "map.npz", serial=np.int64(1), tc=np.full((len(keys), 2, 3), val, dtype=np.int64))
        (d / "map.json").write_text(json.dumps({"keys": keys, "per_key": {k: {"seqs": 1, "tokens": 5} for k in keys},
                                                "failed": [], "done": len(keys)}))
    a = SimpleNamespace(merge=[str(tmp_path / "s0"), str(tmp_path / "s1")], out=str(tmp_path / "m"))
    assert q.merge(a) == 0
    z = np.load(tmp_path / "m" / "map.npz")
    meta = json.loads((tmp_path / "m" / "map.json").read_text())
    assert meta["keys"] == ["a|x", "a|y"] and z["tc"][0, 0, 0] == 3 and z["tc"][1, 0, 0] == 2
    assert meta["per_key"]["a|x"] == {"seqs": 2, "tokens": 10}


def test_export_groups_and_lift(tmp_path):
    """Groups sum keys x classes; a lift divides shares; make_drop_map's input shape comes out."""
    import qwen4_map_export as x

    n_cls, n_exp = len(q.CLASSES), 4
    tc = np.zeros((2, 1, n_cls, n_exp), dtype=np.int64)
    tc[0, 0, 2] = [8, 0, 0, 0]  # key a|x, thinking: expert 0 only
    tc[1, 0, 2] = [4, 4, 4, 4]  # key b|y, thinking: uniform
    pos = np.zeros((2, n_cls), dtype=np.int64)
    pos[:, 2] = 2
    np.savez(tmp_path / "map.npz", serial=np.int64(1), tc=tc.reshape(2, 1, -1), ws=tc.reshape(2, 1, -1) * 0.5,
             pos=pos)
    (tmp_path / "map.json").write_text(json.dumps({"keys": ["a|x", "b|y"], "classes": q.CLASSES, "failed": [],
                                                   "per_key": {"a|x": {"seqs": 1}, "b|y": {"seqs": 3}}}))
    out = tmp_path / "c.json"
    assert x.main(["--map", str(tmp_path), "--group", "t=^a\\|@thinking", "--group", "all=.@thinking+answer",
                   "--lift", "t_lift=t/all", "-o", str(out)]) == 0
    c = json.loads(out.read_text())
    assert c["metadata"]["num_experts"] == 4 and c["metadata"]["groups"]["all"]["sequences"] == 4
    assert [e["tc"] for e in c["categories"]["t"]["0"]] == [8, 0, 0, 0]
    assert [e["tc"] for e in c["categories"]["all"]["0"]] == [12, 4, 4, 4]
    lift = [e["tc"] for e in c["categories"]["t_lift"]["0"]]
    assert lift[0] > 1.9 and lift[1] < 0.01


def test_image_score_found_rule():
    """Whole-word match, the 5 % numeric rule, and no match inside another word."""
    import image_score as s

    assert s.found(["Charles D. Nesbit"], "The remarks were made by **Charles D. Nesbit**, chairman.")
    assert s.found(["1.49"], "The ratio is about 1.5.") and not s.found(["1.49"], "The ratio is 2.5.")
    assert s.found(["Yes"], "Yes, the difference is greater.") and not s.found(["no"], "Nothing is known.")
    assert not s.found(["veggie"], "It says vegetables.")


def test_loop_start():
    """A trailing stretch of one or two ids is found at its first token; ordinary endings are not."""
    import loop_cuts as lc

    good = list(range(1000, 1300))
    assert lc.loop_start(good, 200) is None
    assert lc.loop_start([*good, *([7] * 250)], 200) == 300
    assert lc.loop_start([*good, *([7, 8] * 150)], 200) == 300
    assert lc.loop_start([*good, *([7] * 50)], 200) is None


def test_share_drop_map_greedy():
    from share_drop_map import greedy_layer
    # 6 experts, 2 domains: experts 0/1 carry domain A, 4/5 carry domain B, 2/3 are barely used by either
    a = [0.5, 0.4, 0.05, 0.05, 0.0, 0.0]; b = [0.0, 0.0, 0.05, 0.05, 0.5, 0.4]
    ids, lost = greedy_layer([a, b], [1.0, 1.0], 2, 2.0)
    assert ids == [2, 3] and abs(lost[0] - 0.1) < 1e-9 and abs(lost[1] - 0.1) < 1e-9
    # a heavy weight on A makes even its 5 % experts dearer than B's main experts
    assert greedy_layer([a, b], [10.0, 1.0], 3, 1.0)[0] == [2, 4, 5]
    assert greedy_layer([a, b], [1.0, 10.0], 3, 1.0)[0] == [0, 1, 2]
    # power 2: a cut costs more in a domain that has already lost share
    ids, lost = greedy_layer([[0.6, 0.2, 0.2, 0.0], [0.0, 0.3, 0.3, 0.4]], [1.0, 1.0], 2, 2.0)
    assert ids == [1, 2]


class _Experts:
    """The arithmetic of Qwen4MoeTextExperts on random weights (E experts, hidden D, width W)."""

    def __init__(self, n_exp, d, w, gen):
        import torch

        self.num_experts = n_exp
        self.gate_up_proj = torch.randn(n_exp, 2 * w, d, generator=gen) / d ** 0.5
        self.down_proj = torch.randn(n_exp, d, w, generator=gen) / w ** 0.5
        self.act_fn = torch.nn.functional.silu

    def __call__(self, h, idx, wt):
        import torch

        out = torch.zeros_like(h)
        for e in range(self.num_experts):
            tok, pos = (idx == e).nonzero(as_tuple=True)
            gate, up = torch.nn.functional.linear(h[tok], self.gate_up_proj[e]).chunk(2, dim=-1)
            out.index_add_(0, tok, torch.nn.functional.linear(self.act_fn(gate) * up, self.down_proj[e]) * wt[tok, pos, None])
        return out


def _route(logits, k):
    import torch

    probs = torch.softmax(logits, dim=-1)
    top, idx = torch.topk(probs, k, dim=-1)
    return probs, top / top.sum(dim=-1, keepdim=True), idx


def test_razor_quantities_are_the_measured_output_changes():
    """LOO and refill equal the change of the layer's MoE output when the expert really is deleted, per token."""
    import torch

    gen = torch.Generator().manual_seed(3)
    n, d, n_exp, k = 50, 16, 12, 4
    mod = _Experts(n_exp, d, 8, gen)
    h = torch.randn(n, d, generator=gen)
    logits = torch.randn(n, n_exp, generator=gen) * 2
    probs, wt, idx = _route(logits, k)
    out = mod(h, idx, wt)
    hcn = torch.rand(n, generator=gen) + 0.5
    qv = q.razor_quantities(mod, h, idx, wt, out, probs, hcn)
    assert qv.shape == (4, n, k)
    for e in range(n_exp):
        tok, pos = (idx == e).nonzero(as_tuple=True)
        assert len(tok)
        # refill: the router cannot select e any more, the next-ranked expert takes the slot
        _, wt2, idx2 = _route(logits.masked_fill(torch.arange(n_exp) == e, float("-inf")), k)
        moved = (mod(h, idx2, wt2) - out).norm(dim=-1)
        assert torch.allclose(qv[2, tok, pos], (moved * hcn)[tok], rtol=1e-4, atol=1e-6)
        untouched = torch.ones(n, dtype=torch.bool)
        untouched[tok] = False
        assert float(moved[untouched].max()) < 1e-6
        # leave-one-out: e deleted, the other k-1 renormalized, nobody refills
        w3 = wt.masked_fill(idx == e, 0)
        gone = (mod(h, idx, w3 / w3.sum(dim=-1, keepdim=True)) - out).norm(dim=-1)
        assert torch.allclose(qv[1, tok, pos], (gone * hcn)[tok], rtol=1e-4, atol=1e-6)
        # consensus residual and REAP, from the definition
        gate, up = torch.nn.functional.linear(h[tok], mod.gate_up_proj[e]).chunk(2, dim=-1)
        f = torch.nn.functional.linear(mod.act_fn(gate) * up, mod.down_proj[e])
        w = wt[tok, pos]
        assert torch.allclose(qv[0, tok, pos], w * (f - out[tok]).norm(dim=-1) * hcn[tok], rtol=1e-4, atol=1e-6)
        assert torch.allclose(qv[3, tok, pos], w * f.norm(dim=-1) * hcn[tok], rtol=1e-4, atol=1e-6)


def test_razor_accumulates_sums_and_squares_per_class_and_expert():
    """The hook adds, per (class, expert), each quantity and its square over the tokens routed to the expert."""
    import torch

    gen = torch.Generator().manual_seed(4)
    n, d, n_exp, k = 40, 16, 10, 3
    mod = _Experts(n_exp, d, 8, gen)
    h = torch.randn(n, d, generator=gen)
    logits = torch.randn(n, n_exp, generator=gen)
    probs, wt, idx = _route(logits, k)
    out = mod(h, idx, wt)
    acc = q.Acc(2, n_exp, torch.device("cpu"), razor=True)
    acc.cls = torch.randint(0, q.C, (n,), generator=gen)
    acc.keep = 1
    acc.gate_hook(1)(None, None, (logits, wt, idx))
    acc.hc_hook(1)(None, None, (None, None, torch.ones(1, n, 4)))  # 4 streams of weight 1: factor 2
    acc.hook(1)(mod, (h, idx, wt), out)
    assert not acc.probs and not acc.hcn and float(acc.rz[0].abs().sum()) == 0
    qv = q.razor_quantities(mod, h, idx, wt, out, probs, torch.full((n,), 2.0))
    assert torch.equal(acc.last[1], qv) and torch.equal(acc.last[0], idx)
    rz = acc.rz[1].view(8, q.C, n_exp)
    tc = acc.tc[1].view(q.C, n_exp)
    for c in range(q.C):
        for e in range(n_exp):
            m = (acc.cls[:, None] == c) & (idx == e)
            assert int(tc[c, e]) == int(m.sum())
            for j in range(4):
                assert abs(float(rz[j, c, e]) - float(qv[j][m].double().sum())) < 1e-9
                assert abs(float(rz[4 + j, c, e]) - float((qv[j][m].double() ** 2).sum())) < 1e-9
    acc.zero()
    assert float(acc.rz.abs().sum()) == 0


def test_export_stat_of_a_razor_map(tmp_path):
    """--stat: rms / mean / tot of a razor quantity over a group's selections, the prior, wsum, and the refusals."""
    import pytest
    import qwen4_map_export as x

    n_cls, n_exp, n_q = len(q.CLASSES), 3, len(q.RAZOR)
    tc = np.zeros((1, 1, n_cls, n_exp), dtype=np.int64)
    ws = np.zeros((1, 1, n_cls, n_exp))
    rz = np.zeros((1, 1, 2 * n_q, n_cls, n_exp))
    tc[0, 0, 2] = [4, 1, 0]  # thinking: expert 0 selected 4 times, expert 1 once, expert 2 never
    ws[0, 0, 2] = [2.0, 0.5, 0.0]
    j = q.RAZOR.index("refill")
    rz[0, 0, j, 2] = [4.0, 3.0, 0.0]  # sums: four uses of 1.0, one use of 3.0
    rz[0, 0, n_q + j, 2] = [4.0, 9.0, 0.0]
    d = tmp_path / "m"
    d.mkdir()
    np.savez(d / "map.npz", serial=np.int64(1), tc=tc.reshape(1, 1, -1), ws=ws.reshape(1, 1, -1),
             rz=rz.reshape(1, 1, 2 * n_q, -1), pos=np.full((1, n_cls), 5, dtype=np.int64))
    (d / "map.json").write_text(json.dumps({"keys": ["a|x"], "classes": q.CLASSES, "razor": q.RAZOR, "failed": [],
                                            "per_key": {"a|x": {"seqs": 1, "tokens": 5}}}))

    def run(*extra):
        out = tmp_path / "c.json"
        assert x.main(["--map", str(d), "--group", "g=.@thinking", "-o", str(out), *extra]) == 0
        return [e["tc"] for e in json.loads(out.read_text())["categories"]["g"]["0"]]

    assert run() == [4.0, 1.0, 0.0]
    assert run("--stat", "wsum") == [2.0, 0.5, 0.0]
    assert run("--stat", "refill_rms") == [1.0, 3.0, 0.0]  # per use: the rarely used expert ranks first
    assert run("--stat", "refill_mean") == [1.0, 3.0, 0.0]
    assert run("--stat", "refill_tot") == [2.0, 3.0, 0.0]
    got = run("--stat", "refill_rms", "--rms-prior", "5")  # 5 selections at the layer's mean square 13 / 5
    assert got == pytest.approx([((4 + 13) / 9) ** 0.5, ((9 + 13) / 6) ** 0.5, (13 / 5) ** 0.5])
    for bad in (["--stat", "nope_rms"], ["--stat", "refill_max"], ["--stat", "refill_rms", "--lift", "l=g/g"]):
        with pytest.raises(SystemExit):
            run(*bad)
