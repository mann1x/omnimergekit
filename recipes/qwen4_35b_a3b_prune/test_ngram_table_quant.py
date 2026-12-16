"""ngram_table_quant.py on a tiny stand-in of the PLE block: exact ternary rows, loss-free basis folds, refit gain."""
import itertools
import json

import torch
from torch import nn

import ngram_table_quant as nq


class _Emb(nn.Module):
    def __init__(self, heads=4, hd=8, size=50):
        super().__init__()
        self.ngram_heads, self.head_vocab_sizes = heads, [size + h for h in range(heads)]
        self.head_offsets = [sum(self.head_vocab_sizes[:h]) for h in range(heads)]
        self.ngram_embedding = nn.Embedding(sum(self.head_vocab_sizes) + 3, hd)

    def forward(self, input_ids, cache=None):
        ids = torch.stack([(input_ids * (7 + h)) % self.head_vocab_sizes[h] + self.head_offsets[h]
                           for h in range(self.ngram_heads)], dim=-1)
        return self.ngram_embedding(ids).flatten(-2)


class _Ple(nn.Module):
    def __init__(self):
        super().__init__()
        self.ple_embedding = _Emb()
        self.key_proj = nn.Linear(32, 24, bias=False)
        self.value_proj = nn.Linear(32, 12, bias=False)

    def forward(self, ids):
        e = self.ple_embedding(ids)
        return torch.cat([self.key_proj(e), self.value_proj(e)], -1)


def test_ternary_rows_is_the_exact_optimum():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(5, 6, generator=g, dtype=torch.float64)
    q = nq.ternary_rows(x)
    for r in range(x.shape[0]):
        best = min(float(((x[r] - (x[r] * t).sum() / (t * t).sum() * t) ** 2).sum())
                   for t in (torch.tensor(c, dtype=torch.float64) for c in itertools.product((-1, 0, 1), repeat=6))
                   if float((t * t).sum()) > 0 and float((x[r] * t).sum()) > 0)
        assert float(((x[r] - q[r]) ** 2).sum()) <= best * (1 + 2e-3)      # the scale is stored in fp16
    assert set(torch.unique(torch.sign(q)).tolist()) <= {-1.0, 0.0, 1.0}


def test_basis_fold_is_loss_free_and_quantizers_order(tmp_path):
    torch.manual_seed(1)
    ids = torch.randint(0, 1000, (1, 400))
    ref_model = _Ple().double()
    ref = ref_model(ids)
    errs = {}
    for spec in ("none+had+white", "none+had", "q8", "q4", "p5", "tern", "tern+g=4", "tern+had", "zero"):
        m = _Ple().double()
        m.load_state_dict(ref_model.state_dict())
        info = nq.apply(m, spec)
        errs[spec] = float(((m(ids) - ref) ** 2).sum() / (ref ** 2).sum())
        assert info["layers"][0]["rows"] == sum(m.ple_embedding.head_vocab_sizes)
        # rows past the last head (padding) are never touched
        assert torch.equal(m.ple_embedding.ngram_embedding.weight[-3:], ref_model.ple_embedding.ngram_embedding.weight[-3:])
    assert errs["none+had+white"] < 1e-12 and errs["none+had"] < 1e-12      # rows pass through float32
    assert errs["q8"] < errs["q4"] < errs["p5"] < errs["tern"] < errs["zero"] == 1.0
    assert errs["tern+g=4"] < errs["tern"]                                   # a scale per 4 values beats one per row


def test_refit_lowers_the_error_on_other_positions(tmp_path):
    torch.manual_seed(2)
    ref_model = _Ple().double()
    cal = tmp_path / "seqs.jsonl"
    cal.write_text("\n".join(json.dumps({"prompt_ids": torch.randint(0, 1000, (300,)).tolist(), "gen_ids": [1, 2, 3]})
                             for _ in range(8)))
    ids = torch.randint(0, 1000, (1, 500))
    ref = ref_model(ids)
    out = {}
    for name, spec in (("plain", "tern+had"), ("fit", f"tern+had+refit={cal}:2000")):
        m = _Ple().double()
        m.load_state_dict(ref_model.state_dict())
        info = nq.apply(m, spec)
        out[name] = float(((m(ids) - ref) ** 2).sum() / (ref ** 2).sum())
    assert info["layers"][0]["refit"]["rel_err_after"] < info["layers"][0]["refit"]["rel_err_before"]
    assert out["fit"] < out["plain"]
