"""ngram_table_quant.py on a tiny stand-in of the PLE block: exact ternary rows, loss-free basis folds, refit gain."""
import itertools
import json
import os
import sys

import numpy as np
import pytest

import torch
from torch import nn

import ngram_table_quant as nq


class _Emb(nn.Module):
    def __init__(self, heads=4, hd=8, size=50):
        super().__init__()
        self.layer_idx = 1
        self.ngram_heads, self.head_vocab_sizes = heads, [size + h for h in range(heads)]
        self.head_offsets = [sum(self.head_vocab_sizes[:h]) for h in range(heads)]
        self.ngram_embedding = nn.Embedding(sum(self.head_vocab_sizes) + 3, hd)

    def forward(self, input_ids, cache=None):
        ids = torch.stack([(input_ids * (7 + h)) % self.head_vocab_sizes[h] + self.head_offsets[h]
                           for h in range(self.ngram_heads)], dim=-1)
        return self.ngram_embedding(ids).flatten(-2)


class _Ple(nn.Module):
    def __init__(self, heads=4, hd=8, size=50):
        super().__init__()
        self.ple_embedding = _Emb(heads, hd, size)
        self.key_proj = nn.Linear(heads * hd, 24, bias=False)
        self.value_proj = nn.Linear(heads * hd, 12, bias=False)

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


def _proj_fisher(m, path, ids=None):
    """A factor file whose G_h is the projections' own metric (δ G δᵀ = the output error of head h exactly) and C_h
    the covariance of the rows ``ids`` gather."""
    e = m.ple_embedding
    hd = e.ngram_embedding.weight.shape[1]
    w = torch.cat([m.key_proj.weight, m.value_proj.weight]).detach().double()
    g = torch.stack([w[:, h * hd:(h + 1) * hd].T @ w[:, h * hd:(h + 1) * hd] for h in range(e.ngram_heads)])
    lay = {"G": g, "heads": e.ngram_heads, "row_dim": hd, "head_vocab_sizes": e.head_vocab_sizes}
    if ids is not None:
        with torch.no_grad():
            r = e(ids).reshape(-1, e.ngram_heads, hd).double().transpose(0, 1)
        lay["C"] = r.transpose(1, 2) @ r
    torch.save({"layers": {e.layer_idx: lay}}, path)
    return str(path)


def test_fisher_basis_is_loss_free_and_the_geometric_mean_wins(tmp_path):
    torch.manual_seed(3)
    ids = torch.randint(0, 1000, (1, 600))
    ref_model = _Ple().double()
    with torch.no_grad():  # strongly anisotropic projections and rows: the basis has something to exploit
        ref_model.key_proj.weight.mul_(torch.logspace(-2, 1, 32, dtype=torch.float64))
        ref_model.value_proj.weight.mul_(torch.logspace(1, -2, 32, dtype=torch.float64))
        ref_model.ple_embedding.ngram_embedding.weight.mul_(torch.logspace(0.5, -0.5, 8, dtype=torch.float64))
    path = _proj_fisher(ref_model, tmp_path / "ple_fisher.pt", ids)
    ref = ref_model(ids)
    errs = {}
    specs = {"none": f"none+fisher={path}", "none_had_g2": f"none+had+fisher={path}:0.1:g2", "tern": "tern",
             "gm": f"tern+fisher={path}:0.0001", "g4": f"tern+fisher={path}:0.0001:g4",
             "g2": f"tern+fisher={path}:0.0001:g2"}
    for k, spec in specs.items():
        m = _Ple().double()
        m.load_state_dict(ref_model.state_dict())
        info = nq.apply(m, spec)
        with torch.no_grad():
            errs[k] = float(((m(ids) - ref) ** 2).sum() / (ref ** 2).sum())
    assert errs["none"] < 1e-12 and errs["none_had_g2"] < 1e-12, errs
    assert errs["gm"] < errs["g4"] < errs["tern"] and errs["gm"] < 0.8 * errs["tern"], errs
    assert errs["g2"] > errs["g4"]  # full whitening by G alone is the wrong basis (measured 0.139 vs plain 0.133)
    assert info["layers"][0]["fisher_mode"] == "g2"


def test_fisher_refuses_white_and_a_foreign_layout(tmp_path):
    m = _Ple().double()
    path = _proj_fisher(m, tmp_path / "f.pt")
    for spec in (f"tern+white+fisher={path}",):
        try:
            nq.apply(_Ple().double(), spec)
        except SystemExit as ex:
            assert "pick one" in str(ex)
        else:
            raise AssertionError(spec)
    d = torch.load(path, weights_only=False)
    d["layers"][1]["head_vocab_sizes"] = [1, 2, 3, 4]
    torch.save(d, path)
    try:
        nq.apply(_Ple().double(), f"tern+fisher={path}")
    except SystemExit as ex:
        assert "layout differs" in str(ex)
    else:
        raise AssertionError("foreign layout accepted")


def test_q2_0_reference_codec_and_search():
    x = torch.zeros(3, 64, dtype=torch.float64)
    x[0, :4] = torch.tensor([1.0, -0.5, 0.5, 0.25])  # roundf: ±0.5 -> ±1 (half away from zero), 0.25 -> 0
    x[1] = torch.linspace(-1, 3, 64, dtype=torch.float64)  # asymmetric: a searched d uses the +2 level
    q = nq.q2_0_rows(x)
    assert q[0, :4].tolist() == [1.0, -1.0, 1.0, 0.0] and torch.equal(q[2], x[2])
    assert set(torch.unique(q[1] / 3.0).tolist()) <= {-1.0, 0.0, 1.0}  # absmax d: never +2
    s = nq.q2_0_rows(x, search=True)
    assert ((s - x) ** 2).sum(1)[1] < ((q - x) ** 2).sum(1)[1]


def test_norm_restore_keeps_norms_and_fp16_scales():
    torch.manual_seed(5)
    x = torch.randn(200, 64, dtype=torch.float64)
    for q in (nq.ternary_rows(x), nq.q2_0_rows(x, search=True)):
        c = nq.norm_restore(x, q)
        rel = (c.norm(dim=1) / x.norm(dim=1) - 1).abs().max()
        assert rel < 2e-3, rel                                       # fp16 scale rounding only
        d = c.abs().amax(dim=1)
        assert torch.equal(d.to(torch.float16).double(), d)           # the scale is still an fp16 value
        assert set(torch.unique(torch.round(c / d[:, None] * 2) / 2).tolist()) <= {-1.0, -0.5, 0.0, 0.5, 1.0}
    m = _Ple().double()
    info = nq.apply(m, "tern+cp")
    assert info["layers"][0]["cp"] is True


# ---------------------------------------------------------------- iq4_nl / ktq3 (owner 2026-12-20: KTQ3 vs IQ4_NL)
OMK = os.environ.get("OMK_QAD_ROOT", "/shared/dev/omk-model-optimizer")


def _omk():
    if OMK not in sys.path:
        sys.path.insert(0, OMK)
    return pytest.importorskip("omk_qad.ktq3_codec"), pytest.importorskip("omk_qad.ternary")


def _ggml():
    try:
        lib = nq.ggml_lib()
    except SystemExit as ex:
        pytest.skip(str(ex))
    _omk()
    from omk_qad.ggml_lib import GGMLLib

    return lib, GGMLLib(nq.Path(lib.omk_path).parent.parent.parent, threads=2)


def _wide():
    """The stand-in with the real row width: 2 heads x 128, so one KTQ3 block / four IQ4_NL blocks per row."""
    torch.manual_seed(7)
    m = _Ple(heads=2, hd=128, size=40).double()
    with torch.no_grad():
        m.ple_embedding.ngram_embedding.weight.mul_(0.02)
    return m


def test_iq4_nl_is_libggml_bit_for_bit():
    lib, gl = _ggml()
    from omk_qad import iq4

    x = nq._check_rows(1024, 128)
    raw = nq.iq4_nl_encode(x.numpy(), lib)
    assert raw.shape == (1024, 4 * 18)
    assert np.array_equal(raw, gl.quantize(nq.GGML_TYPE_IQ4_NL, x.numpy()))            # libggml's bytes
    assert np.array_equal(raw, iq4.encode_reference("IQ4_NL", x).reshape(1024, -1).numpy())  # = omk's own port
    v = nq.iq4_nl_rows(x).numpy()
    assert np.array_equal(v, gl.dequantize(nq.GGML_TYPE_IQ4_NL, raw, 128))              # = ggml's to_float
    blk = v.reshape(-1, 32)
    d = raw.reshape(-1, 18)[:, :2].copy().view("<f2").astype(np.float32)
    lev = np.divide(blk, d, out=np.zeros_like(blk), where=d != 0)
    assert set(np.unique(lev).tolist()) <= set(float(k) for k in nq.KVALUES_IQ4NL) | {0.0}


def test_ktq3_is_the_omk_encoder_and_round_trips_the_codec():
    codec, ternary = _omk()
    x = nq._check_rows(2048, 256)
    q, d = nq.ktq3_rows(x, return_qd=True)
    qc, dc = ternary.grid_quant(x, 0, None, return_qd=True, table="r15")
    assert torch.equal(q, qc) and torch.equal(d, dc)
    v = nq.ktq3_rows(x)
    assert set(torch.unique(q.abs()).tolist()) <= {0.0, 1.0, 2.0, 3.0, 5.0}
    assert torch.equal(d.half().float(), d)
    raw = codec.pack(q.reshape(2048, 256).to(torch.int8).numpy(), d.numpy())
    assert raw.shape == (2048, 2 * 54)
    assert np.array_equal(codec.decode(raw, 256), v.numpy())
    assert np.array_equal(codec.decode(codec.quantize(x.numpy()), 256), v.numpy())
    old = nq.KTQ3_SUBCHUNK                                                                # sub-chunks: same bits
    try:
        nq.KTQ3_SUBCHUNK = 300
        assert torch.equal(nq.ktq3_rows(x), v)
    finally:
        nq.KTQ3_SUBCHUNK = old


def test_iq4_nl_and_ktq3_arms_on_the_stand_in():
    lib, gl = _ggml()
    codec, _ = _omk()
    ids = torch.randint(0, 1000, (1, 300))
    ref_model = _wide()
    ref = ref_model(ids)
    w0 = ref_model.ple_embedding.ngram_embedding.weight.detach().float()
    n = sum(ref_model.ple_embedding.head_vocab_sizes)
    errs, infos = {}, {}
    for spec in ("iq4_nl", "ktq3", "tern", "ktq3+had"):
        m = _wide()
        m.load_state_dict(ref_model.state_dict())
        infos[spec] = nq.apply(m, spec)["layers"][0]
        with torch.no_grad():
            errs[spec] = float(((m(ids) - ref) ** 2).sum() / (ref ** 2).sum())
        w = m.ple_embedding.ngram_embedding.weight.detach().float()
        assert torch.equal(w[n:], w0[n:])                                  # the padding rows are never touched
        if spec == "iq4_nl":   # identity basis: the stored rows ARE libggml's decode of the original rows
            want = gl.dequantize(nq.GGML_TYPE_IQ4_NL, gl.quantize(nq.GGML_TYPE_IQ4_NL, w0[:n].numpy()), 128)
            assert np.array_equal(w[:n].numpy(), want)
        if spec == "ktq3":     # ... and the KTQ3_0 codec's decode of its own encoder
            assert np.array_equal(w[:n].numpy(), codec.decode(codec.quantize(w0[:n].numpy()), 128))
    assert infos["iq4_nl"]["nominal_bits_per_weight"] == 4.5 and infos["ktq3"]["nominal_bits_per_weight"] == 3.375
    assert infos["iq4_nl"]["ggml_lib"] == lib.omk_path
    assert errs["iq4_nl"] < errs["ktq3"] < errs["tern"], errs
    assert errs["ktq3+had"] < errs["tern"], errs


def test_iq4_nl_and_ktq3_refuse_what_leaves_the_format():
    for model, spec, why in ((_wide(), "ktq3+cp", "+cp"), (_wide(), "iq4_nl+g=64", "fixed group"),
                             (_wide(), "iq4_nl+cp", "+cp"), (_Ple().double(), "ktq3", "does not divide")):
        try:
            nq.apply(model, spec)
        except SystemExit as ex:
            assert why in str(ex), (spec, str(ex))
        else:
            raise AssertionError(spec)
